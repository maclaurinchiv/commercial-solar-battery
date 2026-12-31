from typing import Dict, Optional
import numpy as np
import pandas as pd
from src.battery_model import LFPBatterySystem

class InfeasibleBackupCapacityError(ValueError):
    """Raised when a candidate BESS capacity or inverter rating cannot meet the 2-hour backup autonomy requirement."""


class BatteryDispatchEngine:
    """
    Chronological battery dispatch and energy management simulator supporting City of Cape Town
    6-period ToU tariff structures, deterministic TOU-tier arbitrage aligned 1-to-1 with NREL SAM
    Manual Dispatch, and 2-hour critical-load backup autonomy during grid outages.
    """

    def __init__(
        self,
        nominal_capacity_kwh: float,
        nominal_voltage_v: float,
        initial_soc: float,
        initial_soh: float,
        initial_temp_c: float,
        r_internal_nom_ohm: float,
        thermal_capacitance_j_k: float,
        thermal_loss_coefficient_w_k: float,
        hvac_cop: float,
        eff_ac_to_dc: float = 0.96,
        eff_dc_to_ac: float = 0.96,
        backup_soc_reserve: float = 0.20,       # Fallback static reserve if no critical profile is supplied
        degradation_cost_per_kwh: float = 0.05, # Financial cost penalty for battery wear (ZAR/kWh)
        max_power_kw: Optional[float] = None,   # Maximum continuous inverter charge/discharge rating
        backup_autonomy_hours: float = 2.0,
    ):
        self.initial_soc = initial_soc
        self.initial_soh = initial_soh
        self.c_nominal = nominal_capacity_kwh
        self.eff_ac_to_dc = eff_ac_to_dc
        self.eff_dc_to_ac = eff_dc_to_ac
        self.backup_soc_reserve = backup_soc_reserve
        self.deg_cost = degradation_cost_per_kwh
        self.max_power_kw = max_power_kw if max_power_kw is not None else (nominal_capacity_kwh * 0.5)
        self.backup_autonomy_hours = backup_autonomy_hours

        self.max_soc = 0.95
        self.min_soc = 0.10  # Emergency minimum SOC (10%)

        self.battery = None

    def set_battery_system(self, battery_instance: LFPBatterySystem):
        """Allows injecting the LFPBatterySystem simulation object."""
        self.battery = battery_instance

    @staticmethod
    def _infer_dt_hours(index: pd.Index) -> float:
        """Infers simulation timestep in hours from a DatetimeIndex, defaulting to 1.0h."""
        if isinstance(index, pd.DatetimeIndex) and len(index) > 1:
            diffs = index.to_series().diff().dropna().dt.total_seconds() / 3600.0
            if not diffs.empty and diffs.median() > 0:
                return float(diffs.median())
        return 1.0

    def calculate_backup_requirements(
        self,
        critical_load_kw: pd.Series,
        critical_energy_kwh: Optional[pd.Series] = None,
        dt_hours: float = 1.0,
        current_soh: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Calculates the maximum rolling 2-hour critical energy requirement, required DC backup
        energy, and dynamic Normal_Min_SOC. Raises InfeasibleBackupCapacityError if the candidate
        battery capacity or inverter power rating cannot support the requirement.
        """
        soh = current_soh if current_soh is not None else self.initial_soh
        effective_capacity_kwh = self.c_nominal * soh

        if effective_capacity_kwh <= 0:
            raise InfeasibleBackupCapacityError("Effective battery capacity must be greater than 0 kWh.")

        # 1. Verify inverter peak power capability against maximum instantaneous critical load
        peak_critical_kw = float(critical_load_kw.max())
        if peak_critical_kw > self.max_power_kw + 1e-6:
            raise InfeasibleBackupCapacityError(
                f"Infeasible inverter power rating: peak critical load ({peak_critical_kw:.2f} kW) "
                f"exceeds inverter max_power_kw ({self.max_power_kw:.2f} kW)."
            )

        energy_series = critical_load_kw.astype(float) * dt_hours
        window_steps = max(1, int(round(self.backup_autonomy_hours / dt_hours)))
        max_rolling_critical_kwh = float(
            energy_series.rolling(window=window_steps, min_periods=1).sum().max()
        )

        internal_ecm_eff = 0.95
        required_backup_dc_kwh = max_rolling_critical_kwh / (self.eff_dc_to_ac * internal_ecm_eff)
        normal_min_soc = self.min_soc + (required_backup_dc_kwh / effective_capacity_kwh)

        if normal_min_soc > self.max_soc + 1e-9:
            raise InfeasibleBackupCapacityError(
                f"Infeasible battery capacity ({self.c_nominal:.2f} kWh): required Normal_Min_SOC "
                f"({normal_min_soc:.2%}) exceeds max_soc ({self.max_soc:.2%}) to cover "
                f"{max_rolling_critical_kwh:.2f} kWh critical load over {self.backup_autonomy_hours}h."
            )

        return {
            "max_rolling_critical_kwh": max_rolling_critical_kwh,
            "required_backup_dc_kwh": required_backup_dc_kwh,
            "normal_min_soc": float(normal_min_soc),
            "peak_critical_kw": peak_critical_kw,
        }

    def run_simulation(
        self,
        p_solar_ac: pd.Series,
        p_load_kw: pd.Series,
        tariff_import_per_kwh: pd.Series,
        tariff_export_per_kwh: pd.Series,
        t_ambient_c: Optional[pd.Series] = None,
        critical_load_kw: Optional[pd.Series] = None,
        critical_energy_kwh: Optional[pd.Series] = None,
        grid_outage: Optional[pd.Series] = None,
        dt_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        if len(p_solar_ac) != len(p_load_kw) or len(p_solar_ac) != len(tariff_import_per_kwh):
            raise ValueError("Length mismatch between power profiles and tariff vectors.")

        n_steps = len(p_solar_ac)
        time_index = p_solar_ac.index
        step_hours = dt_hours if dt_hours is not None else self._infer_dt_hours(time_index)

        # Determine dynamic Normal_Min_SOC if critical load profile is provided
        if critical_load_kw is not None:
            if len(critical_load_kw) != n_steps:
                raise ValueError("Length mismatch between critical_load_kw and p_solar_ac.")
            if critical_energy_kwh is not None and len(critical_energy_kwh) != n_steps:
                raise ValueError("Length mismatch between critical_energy_kwh and p_solar_ac.")

            backup_reqs = self.calculate_backup_requirements(
                critical_load_kw=critical_load_kw,
                critical_energy_kwh=critical_energy_kwh,
                dt_hours=step_hours,
            )
            normal_min_soc = backup_reqs["normal_min_soc"]
            arr_crit_load = critical_load_kw.to_numpy(dtype=np.float64)
            arr_crit_energy = (
                critical_energy_kwh.to_numpy(dtype=np.float64)
                if critical_energy_kwh is not None
                else arr_crit_load * step_hours
            )
        else:
            normal_min_soc = self.backup_soc_reserve
            arr_crit_load = np.zeros(n_steps, dtype=np.float64)
            arr_crit_energy = np.zeros(n_steps, dtype=np.float64)

        if grid_outage is not None:
            if len(grid_outage) != n_steps:
                raise ValueError("Length mismatch between grid_outage and p_solar_ac.")
            arr_outage = (grid_outage.to_numpy(dtype=np.float64) > 0.5).astype(np.int8)
        else:
            arr_outage = np.zeros(n_steps, dtype=np.int8)

        arr_ambient = (
            t_ambient_c.to_numpy(dtype=np.float64)
            if t_ambient_c is not None
            else np.full(n_steps, 25.0, dtype=np.float64)
        )
        arr_solar = p_solar_ac.to_numpy(dtype=np.float64)
        arr_load = p_load_kw.to_numpy(dtype=np.float64)
        arr_t_import = tariff_import_per_kwh.to_numpy(dtype=np.float64)
        arr_t_export = tariff_export_per_kwh.to_numpy(dtype=np.float64)

        # Telemetry storage
        soc_track = np.zeros(n_steps, dtype=np.float64)
        soh_track = np.zeros(n_steps, dtype=np.float64)
        temp_cell_track = np.zeros(n_steps, dtype=np.float64)
        p_batt_dc_track = np.zeros(n_steps, dtype=np.float64)
        p_batt_ac_track = np.zeros(n_steps, dtype=np.float64)
        p_hvac_track = np.zeros(n_steps, dtype=np.float64)
        losses_internal_track = np.zeros(n_steps, dtype=np.float64)

        p_grid_import_track = np.zeros(n_steps, dtype=np.float64)
        p_grid_export_track = np.zeros(n_steps, dtype=np.float64)
        curtailed_solar_track = np.zeros(n_steps, dtype=np.float64)

        # Outage & autonomy telemetry
        crit_req_kwh_track = np.zeros(n_steps, dtype=np.float64)
        crit_supp_kwh_track = np.zeros(n_steps, dtype=np.float64)
        crit_unmet_kwh_track = np.zeros(n_steps, dtype=np.float64)

        current_soc = self.battery.soc if self.battery is not None else self.initial_soc
        current_soh = self.battery.soh if self.battery is not None else self.initial_soh

        for t in range(n_steps):
            p_solar = arr_solar[t]
            is_outage = arr_outage[t] == 1
            usable_cap_kwh = self.c_nominal * current_soh

            p_demand_dc = 0.0

            if not is_outage:
                # =========================================================================
                # MODE 0: NORMAL GRID-CONNECTED OPERATION (Reserve floor = normal_min_soc)
                # Deterministic TOU-tier dispatch aligned 1-to-1 with CoCT 6-Period TOU & SAM
                # =========================================================================
                p_facility = arr_load[t]
                t_import = arr_t_import[t]
                p_net_ac = p_solar - p_facility

                # CoCT Large User LV TOU Peak rates (excl. VAT):
                # High Demand Peak = R7.4264/kWh | Low Demand Peak = R3.2552/kWh
                # Weekends only contain Standard (<= R2.0786) and Off-Peak (R1.4843),
                # restricting grid-connected discharging strictly to Weekday Peaks.
                is_tou_peak = t_import >= 3.25

                if is_tou_peak:
                    # SAM Periods 1 & 4 (Peak):
                    # Charge from surplus PV if PV > Load; otherwise discharge to offset load
                    # strictly down to normal_min_soc (preserving 2h critical load autonomy).
                    if p_net_ac > 0:
                        max_charge_dc_kw = max(0.0, (self.max_soc - current_soc) * usable_cap_kwh / step_hours)
                        avail_charge_ac = min(p_net_ac, self.max_power_kw, max_charge_dc_kw / self.eff_ac_to_dc)
                        p_demand_dc = -avail_charge_ac * self.eff_ac_to_dc
                    elif current_soc > normal_min_soc:
                        deficit_ac = abs(p_net_ac)
                        max_discharge_dc_kw = max(0.0, (current_soc - normal_min_soc) * usable_cap_kwh / step_hours)
                        avail_discharge_ac = min(
                            deficit_ac,
                            self.max_power_kw,
                            max_discharge_dc_kw * self.eff_dc_to_ac,
                        )
                        p_demand_dc = avail_discharge_ac / self.eff_dc_to_ac
                else:
                    # SAM Periods 2, 3, 5, 6 (Standard & Off-Peak — Weekdays & Weekends):
                    # Prioritize surplus PV charging; top up from grid during Off-Peak/Standard
                    # up to max_soc so BESS is full before the next Peak or potential outage.
                    if current_soc < self.max_soc:
                        max_charge_dc_kw = max(0.0, (self.max_soc - current_soc) * usable_cap_kwh / step_hours)
                        if p_net_ac >= 0:
                            avail_charge_ac = min(p_net_ac, self.max_power_kw, max_charge_dc_kw / self.eff_ac_to_dc)
                        else:
                            avail_charge_ac = min(self.max_power_kw, max_charge_dc_kw / self.eff_ac_to_dc)
                        p_demand_dc = -avail_charge_ac * self.eff_ac_to_dc

                # Execute battery step
                if self.battery is not None:
                    bess_metrics = self.battery.step(
                        p_demand_dc_kw=p_demand_dc,
                        dt_hours=step_hours,
                        t_ambient_c=arr_ambient[t],
                    )
                    p_batt_dc_achieved = bess_metrics["p_achieved_dc_kw"]
                    p_hvac_parasitic = bess_metrics["p_hvac_kw"]
                    current_soc = bess_metrics["soc_end"]
                    losses_internal = bess_metrics["losses_internal_kw"]
                    current_soh = bess_metrics["soh_end"]
                    current_temp = bess_metrics["temp_cell_c"]
                else:
                    p_batt_dc_achieved = p_demand_dc
                    p_hvac_parasitic = 0.0
                    energy_delta = -p_batt_dc_achieved * step_hours / usable_cap_kwh
                    current_soc = max(self.min_soc, min(self.max_soc, current_soc + energy_delta))
                    losses_internal, current_soh, current_temp = 0.0, current_soh, 25.0

                if p_batt_dc_achieved <= 0:
                    p_batt_ac_achieved = p_batt_dc_achieved / self.eff_ac_to_dc
                else:
                    p_batt_ac_achieved = p_batt_dc_achieved * self.eff_dc_to_ac

                net_balance_ac = p_net_ac + p_batt_ac_achieved - p_hvac_parasitic
                p_grid_import = max(0.0, -net_balance_ac)
                p_grid_export = max(0.0, net_balance_ac)
                curtailed_solar = 0.0

            else:
                # =========================================================================
                # MODE 1: GRID OUTAGE OPERATION (Emergency floor = self.min_soc = 10%)
                # =========================================================================
                p_crit_kw = arr_crit_load[t]
                crit_req_kwh = arr_crit_energy[t]
                p_solar_islanded = max(0.0, p_solar)

                # Estimate step HVAC parasitic load so BESS covers its own cooling/heating
                est_hvac_kw = 0.0
                if self.battery is not None:
                    if self.battery.temp_c > 25.0:
                        est_hvac_kw = abs(self.battery.ua_loss * 3.0 * (self.battery.temp_c - 25.0)) / self.battery.hvac_cop / 1000.0
                    elif self.battery.temp_c < 20.0:
                        est_hvac_kw = abs(self.battery.ua_loss * 3.0 * (20.0 - self.battery.temp_c)) / self.battery.hvac_cop / 1000.0

                total_island_demand_ac = p_crit_kw + est_hvac_kw
                p_net_crit_ac = p_solar_islanded - total_island_demand_ac

                if p_net_crit_ac >= 0:
                    # PV covers critical + HVAC load; charge battery with surplus PV up to max_soc
                    max_charge_dc_kw = max(0.0, (self.max_soc - current_soc) * usable_cap_kwh / step_hours)
                    avail_charge_ac = min(p_net_crit_ac, self.max_power_kw, max_charge_dc_kw / self.eff_ac_to_dc)
                    p_demand_dc = -avail_charge_ac * self.eff_ac_to_dc
                else:
                    # Discharge battery down to emergency min_soc (10%) to support critical + HVAC load
                    deficit_crit_ac = abs(p_net_crit_ac)
                    max_discharge_dc_kw = max(0.0, (current_soc - self.min_soc) * usable_cap_kwh / step_hours)
                    avail_discharge_ac = min(
                        deficit_crit_ac,
                        self.max_power_kw,
                        max_discharge_dc_kw * self.eff_dc_to_ac,
                    )
                    p_demand_dc = avail_discharge_ac / self.eff_dc_to_ac

                if self.battery is not None:
                    bess_metrics = self.battery.step(
                        p_demand_dc_kw=p_demand_dc,
                        dt_hours=step_hours,
                        t_ambient_c=arr_ambient[t],
                    )
                    p_batt_dc_achieved = bess_metrics["p_achieved_dc_kw"]
                    p_hvac_parasitic = bess_metrics["p_hvac_kw"]
                    current_soc = bess_metrics["soc_end"]
                    losses_internal = bess_metrics["losses_internal_kw"]
                    current_soh = bess_metrics["soh_end"]
                    current_temp = bess_metrics["temp_cell_c"]
                else:
                    p_batt_dc_achieved = p_demand_dc
                    p_hvac_parasitic = 0.0
                    energy_delta = -p_batt_dc_achieved * step_hours / usable_cap_kwh
                    current_soc = max(self.min_soc, min(self.max_soc, current_soc + energy_delta))
                    losses_internal, current_soh, current_temp = 0.0, current_soh, 25.0

                if p_batt_dc_achieved <= 0:
                    p_batt_ac_achieved = p_batt_dc_achieved / self.eff_ac_to_dc
                else:
                    p_batt_ac_achieved = p_batt_dc_achieved * self.eff_dc_to_ac

                # Islanded AC bus power balance (no grid import or export permitted)
                available_ac_supply = p_solar_islanded + p_batt_ac_achieved - p_hvac_parasitic
                supplied_crit_kw = max(0.0, min(p_crit_kw, available_ac_supply))
                supplied_crit_kwh = supplied_crit_kw * step_hours
                unmet_crit_kwh = max(0.0, crit_req_kwh - supplied_crit_kwh)

                p_grid_import = 0.0
                p_grid_export = 0.0
                curtailed_solar = max(0.0, available_ac_supply - supplied_crit_kw)

                crit_req_kwh_track[t] = crit_req_kwh
                crit_supp_kwh_track[t] = supplied_crit_kwh
                crit_unmet_kwh_track[t] = unmet_crit_kwh

            # Commit telemetry
            soc_track[t] = current_soc
            soh_track[t] = current_soh
            temp_cell_track[t] = current_temp
            p_batt_dc_track[t] = p_batt_dc_achieved
            p_batt_ac_track[t] = p_batt_ac_achieved
            p_hvac_track[t] = p_hvac_parasitic
            losses_internal_track[t] = losses_internal
            p_grid_import_track[t] = p_grid_import
            p_grid_export_track[t] = p_grid_export
            curtailed_solar_track[t] = curtailed_solar

        return pd.DataFrame(
            index=time_index,
            data={
                "p_solar_ac": arr_solar,
                "p_load_kw": arr_load,
                "critical_load_kw": arr_crit_load,
                "grid_outage": arr_outage,
                "normal_min_soc": normal_min_soc,
                "p_batt_dc": p_batt_dc_track,
                "p_batt_ac": p_batt_ac_track,
                "p_hvac_kw": p_hvac_track,
                "losses_internal_kw": losses_internal_track,
                "soc": soc_track,
                "soh": soh_track,
                "temp_cell_c": temp_cell_track,
                "p_grid_import_kw": p_grid_import_track,
                "p_grid_export_kw": p_grid_export_track,
                "curtailed_solar_kw": curtailed_solar_track,
                "critical_load_requested_kwh": crit_req_kwh_track,
                "critical_load_supplied_kwh": crit_supp_kwh_track,
                "unmet_critical_load_kwh": crit_unmet_kwh_track,
                "cost_import_zar": p_grid_import_track * arr_t_import * step_hours,
                "revenue_export_zar": p_grid_export_track * arr_t_export * step_hours,
            },
        )

    # def validate_autonomy(self, sim_df: pd.DataFrame, dt_hours: Optional[float] = None) -> Dict[str, object]:
    #     """
    #     Validates whether the simulated system supplied 100% of critical load across every
    #     consecutive 2-hour outage window and met instantaneous inverter power limits.
    #     """
    #     step_hours = dt_hours if dt_hours is not None else self._infer_dt_hours(sim_df.index)
    #     window_steps = max(1, int(round(self.backup_autonomy_hours / step_hours)))

    #     outage_mask = sim_df["grid_outage"] == 1
    #     peak_critical_kw = float(sim_df["critical_load_kw"].max())
    #     inverter_ok = peak_critical_kw <= self.max_power_kw + 1e-6

    #     if not outage_mask.any():
    #         return {
    #             "autonomy_passed": inverter_ok,
    #             "inverter_rating_passed": inverter_ok,
    #             "peak_critical_kw": peak_critical_kw,
    #             "total_unmet_critical_kwh": 0.0,
    #             "failed_2h_windows": 0,
    #         }

    #     # Identify contiguous outage blocks and verify the first 2 hours of each outage event
    #     outage_groups = (outage_mask != outage_mask.shift()).cumsum()
    #     failed_2h_windows = 0
    #     for _, group in sim_df[outage_mask].groupby(outage_groups):
    #         first_2h = group.iloc[:window_steps]
    #         if first_2h["unmet_critical_load_kwh"].sum() > 1e-3:
    #             failed_2h_windows += 1

    #     total_unmet = float(sim_df.loc[outage_mask, "unmet_critical_load_kwh"].sum())

    #     return {
    #         "autonomy_passed": bool(inverter_ok and failed_2h_windows == 0 and total_unmet <= 1e-3),
    #         "inverter_rating_passed": inverter_ok,
    #         "peak_critical_kw": peak_critical_kw,
    #         "total_unmet_critical_kwh": total_unmet,
    #         "failed_2h_windows": failed_2h_windows,
    #     }
    

    def validate_autonomy(self, sim_df: pd.DataFrame, dt_hours: Optional[float] = None) -> Dict[str, object]:
        """
        Validates whether the simulated system supplied 100% of critical load across the
        first 2-hour window of every contiguous outage event and met instantaneous inverter limits.
        """
        step_hours = dt_hours if dt_hours is not None else self._infer_dt_hours(sim_df.index)
        window_steps = max(1, int(round(self.backup_autonomy_hours / step_hours)))

        outage_mask = sim_df["grid_outage"] == 1
        peak_critical_kw = float(sim_df["critical_load_kw"].max())
        inverter_ok = peak_critical_kw <= self.max_power_kw + 1e-6

        if not outage_mask.any():
            return {
                "autonomy_passed": inverter_ok,
                "inverter_rating_passed": inverter_ok,
                "peak_critical_kw": peak_critical_kw,
                "unmet_first_2h_kwh": 0.0,
                "total_unmet_critical_kwh": 0.0,
                "failed_2h_windows": 0,
            }

        # Identify contiguous outage blocks and strictly evaluate the first 2 hours of each
        outage_groups = (outage_mask != outage_mask.shift()).cumsum()
        failed_2h_windows = 0
        unmet_first_2h_kwh = 0.0

        for _, group in sim_df[outage_mask].groupby(outage_groups):
            first_2h = group.iloc[:window_steps]
            window_unmet = float(first_2h["unmet_critical_load_kwh"].sum())
            unmet_first_2h_kwh += window_unmet
            if window_unmet > 1e-3:
                failed_2h_windows += 1

        total_unmet = float(sim_df.loc[outage_mask, "unmet_critical_load_kwh"].sum())

        return {
            "autonomy_passed": bool(inverter_ok and failed_2h_windows == 0 and unmet_first_2h_kwh <= 1e-3),
            "inverter_rating_passed": inverter_ok,
            "peak_critical_kw": peak_critical_kw,
            "unmet_first_2h_kwh": unmet_first_2h_kwh,
            "total_unmet_critical_kwh": total_unmet,
            "failed_2h_windows": failed_2h_windows,
        }



class PVOnlyDispatchEngine:
    """
    Chronological energy balance and dispatch simulator for a grid-connected PV-only system
    (without battery storage). Designed to produce a directly comparable telemetry schema
    to BatteryDispatchEngine for evaluating Grid-only, PV-only, and PV + BESS scenarios.
    """

    def __init__(self, backup_autonomy_hours: float = 2.0):
        self.backup_autonomy_hours = backup_autonomy_hours

    @staticmethod
    def _infer_dt_hours(index: pd.Index) -> float:
        """Infers simulation timestep in hours from a DatetimeIndex, defaulting to 1.0h."""
        if isinstance(index, pd.DatetimeIndex) and len(index) > 1:
            diffs = index.to_series().diff().dropna().dt.total_seconds() / 3600.0
            if not diffs.empty and diffs.median() > 0:
                return float(diffs.median())
        return 1.0

    def run_simulation(
        self,
        p_solar_ac: pd.Series,
        p_load_kw: pd.Series,
        tariff_import_per_kwh: pd.Series,
        tariff_export_per_kwh: pd.Series,
        critical_load_kw: Optional[pd.Series] = None,
        critical_energy_kwh: Optional[pd.Series] = None,
        grid_outage: Optional[pd.Series] = None,
        dt_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        if len(p_solar_ac) != len(p_load_kw) or len(p_solar_ac) != len(tariff_import_per_kwh):
            raise ValueError("Length mismatch between power profiles and tariff vectors.")

        n_steps = len(p_solar_ac)
        time_index = p_solar_ac.index
        step_hours = dt_hours if dt_hours is not None else self._infer_dt_hours(time_index)

        if critical_load_kw is not None:
            if len(critical_load_kw) != n_steps:
                raise ValueError("Length mismatch between critical_load_kw and p_solar_ac.")
            if critical_energy_kwh is not None and len(critical_energy_kwh) != n_steps:
                raise ValueError("Length mismatch between critical_energy_kwh and p_solar_ac.")
            arr_crit_load = critical_load_kw.to_numpy(dtype=np.float64)
            arr_crit_energy = (
                critical_energy_kwh.to_numpy(dtype=np.float64)
                if critical_energy_kwh is not None
                else arr_crit_load * step_hours
            )
        else:
            arr_crit_load = np.zeros(n_steps, dtype=np.float64)
            arr_crit_energy = np.zeros(n_steps, dtype=np.float64)

        if grid_outage is not None:
            if len(grid_outage) != n_steps:
                raise ValueError("Length mismatch between grid_outage and p_solar_ac.")
            arr_outage = (grid_outage.to_numpy(dtype=np.float64) > 0.5).astype(np.int8)
        else:
            arr_outage = np.zeros(n_steps, dtype=np.int8)

        arr_solar = p_solar_ac.to_numpy(dtype=np.float64)
        arr_load = p_load_kw.to_numpy(dtype=np.float64)
        arr_t_import = tariff_import_per_kwh.to_numpy(dtype=np.float64)
        arr_t_export = tariff_export_per_kwh.to_numpy(dtype=np.float64)

        # Telemetry arrays (matching BatteryDispatchEngine schema)
        p_grid_import_track = np.zeros(n_steps, dtype=np.float64)
        p_grid_export_track = np.zeros(n_steps, dtype=np.float64)
        curtailed_solar_track = np.zeros(n_steps, dtype=np.float64)

        crit_req_kwh_track = np.zeros(n_steps, dtype=np.float64)
        crit_supp_kwh_track = np.zeros(n_steps, dtype=np.float64)
        crit_unmet_kwh_track = np.zeros(n_steps, dtype=np.float64)

        for t in range(n_steps):
            p_solar = max(0.0, arr_solar[t])
            is_outage = arr_outage[t] == 1

            if not is_outage:
                # =========================================================================
                # MODE 0: NORMAL GRID-CONNECTED OPERATION (PV-ONLY)
                # =========================================================================
                p_facility = arr_load[t]
                p_net_ac = p_solar - p_facility

                p_grid_import = max(0.0, -p_net_ac)
                p_grid_export = max(0.0, p_net_ac)
                curtailed_solar = 0.0

            else:
                # =========================================================================
                # MODE 1: GRID OUTAGE OPERATION (ANTI-ISLANDING TRIP PER NRS 097)
                # Standard grid-tied PV inverters disconnect during grid outages without
                # a grid-forming BESS, resulting in 0% critical load coverage and 100% PV curtailment.
                # =========================================================================
                crit_req_kwh = arr_crit_energy[t]

                p_grid_import = 0.0
                p_grid_export = 0.0
                curtailed_solar = p_solar

                crit_req_kwh_track[t] = crit_req_kwh
                crit_supp_kwh_track[t] = 0.0
                crit_unmet_kwh_track[t] = crit_req_kwh

            p_grid_import_track[t] = p_grid_import
            p_grid_export_track[t] = p_grid_export
            curtailed_solar_track[t] = curtailed_solar

        zeros_track = np.zeros(n_steps, dtype=np.float64)

        return pd.DataFrame(
            index=time_index,
            data={
                "p_solar_ac": arr_solar,
                "p_load_kw": arr_load,
                "critical_load_kw": arr_crit_load,
                "grid_outage": arr_outage,
                "normal_min_soc": zeros_track,
                "p_batt_dc": zeros_track,
                "p_batt_ac": zeros_track,
                "p_hvac_kw": zeros_track,
                "losses_internal_kw": zeros_track,
                "soc": zeros_track,
                "soh": zeros_track,
                "temp_cell_c": np.full(n_steps, np.nan, dtype=np.float64),
                "p_grid_import_kw": p_grid_import_track,
                "p_grid_export_kw": p_grid_export_track,
                "curtailed_solar_kw": curtailed_solar_track,
                "critical_load_requested_kwh": crit_req_kwh_track,
                "critical_load_supplied_kwh": crit_supp_kwh_track,
                "unmet_critical_load_kwh": crit_unmet_kwh_track,
                "cost_import_zar": p_grid_import_track * arr_t_import * step_hours,
                "revenue_export_zar": p_grid_export_track * arr_t_export * step_hours,
            },
        )

    def validate_autonomy(self, sim_df: pd.DataFrame, dt_hours: Optional[float] = None) -> Dict[str, object]:
        """
        Evaluates critical load coverage during grid outages for the PV-only baseline.
        """
        step_hours = dt_hours if dt_hours is not None else self._infer_dt_hours(sim_df.index)
        window_steps = max(1, int(round(self.backup_autonomy_hours / step_hours)))

        outage_mask = sim_df["grid_outage"] == 1
        peak_critical_kw = float(sim_df["critical_load_kw"].max())

        if not outage_mask.any():
            return {
                "autonomy_passed": True,
                "inverter_rating_passed": False,
                "peak_critical_kw": peak_critical_kw,
                "total_unmet_critical_kwh": 0.0,
                "failed_2h_windows": 0,
            }

        outage_groups = (outage_mask != outage_mask.shift()).cumsum()
        failed_2h_windows = 0
        for _, group in sim_df[outage_mask].groupby(outage_groups):
            first_2h = group.iloc[:window_steps]
            if first_2h["unmet_critical_load_kwh"].sum() > 1e-4:
                failed_2h_windows += 1

        total_unmet = float(sim_df.loc[outage_mask, "unmet_critical_load_kwh"].sum())

        return {
            "autonomy_passed": bool(failed_2h_windows == 0 and total_unmet <= 1e-4),
            "inverter_rating_passed": False,
            "peak_critical_kw": peak_critical_kw,
            "total_unmet_critical_kwh": total_unmet,
            "failed_2h_windows": failed_2h_windows,
        }
    

def generate_capex_town_tou_vectors(time_index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """
    Generates chronological cost structures tracking City of Cape Town
    2026/27 Large Power User Low Voltage ToU import rates (excl. VAT) and SSEG feed-in profiles.

    Returns:
        import_tariff_per_kwh (pd.Series) in ZAR/kWh
        export_tariff_per_kwh (pd.Series) in ZAR/kWh
    """
    n_steps = len(time_index)
    import_rates = np.zeros(n_steps, dtype=np.float64)
    export_rates = np.zeros(n_steps, dtype=np.float64)

    # SSEG Non-Residential TOU Feed-in base rates + R0.25/kWh incentive allocation (excl. VAT)
    sseg_incentive = 0.25

    for idx, dt in enumerate(time_index):
        month = dt.month
        hour = dt.hour
        day_of_week = dt.dayofweek  # 0=Monday, 5=Saturday, 6=Sunday

        is_high_demand = month in [6, 7, 8]

        # Categorize Temporal Windows per CoCT 2026/27 Tariff Book (Page 25.3)
        is_peak = False
        is_standard = False

        if day_of_week < 5:  # Weekdays
            if (7 <= hour < 9) or (18 <= hour < 21):
                is_peak = True
            elif (hour == 6) or (9 <= hour < 18) or (hour == 21):
                is_standard = True
        elif day_of_week == 5:  # Saturdays
            if (7 <= hour < 12) or (18 <= hour < 20):
                is_standard = True
        elif day_of_week == 6:  # Sundays
            if 18 <= hour < 20:
                is_standard = True

        # Assign pricing structures (converted from cents to Rand, excl. VAT)
        if is_high_demand:
            if is_peak:
                import_rates[idx] = 742.64 / 100.0
                export_rates[idx] = (625.73 / 100.0) + sseg_incentive
            elif is_standard:
                import_rates[idx] = 207.86 / 100.0
                export_rates[idx] = (135.65 / 100.0) + sseg_incentive
            else:  # Off-Peak
                import_rates[idx] = 148.43 / 100.0
                export_rates[idx] = (91.18 / 100.0) + sseg_incentive
        else:  # Low Demand Season (September to May)
            if is_peak:
                import_rates[idx] = 325.52 / 100.0
                export_rates[idx] = (243.47 / 100.0) + sseg_incentive
            elif is_standard:
                import_rates[idx] = 195.96 / 100.0
                export_rates[idx] = (124.74 / 100.0) + sseg_incentive
            else:  # Off-Peak
                import_rates[idx] = 148.43 / 100.0
                export_rates[idx] = (81.18 / 100.0) + sseg_incentive

    return (
        pd.Series(import_rates, index=time_index, name="tariff_import_zar_kwh"),
        pd.Series(export_rates, index=time_index, name="tariff_export_zar_kwh"),
    )
