import math
from typing import Dict, Optional



class LFPBatterySystem:
    """
    Production-grade Equivalent Circuit Model (ECM) simulator for a Lithium Iron Phosphate (LFP)
    Battery Energy Storage System (BESS) with trapezoidal midpoint OCV integration and
    realistic pack-level internal resistance scaling.
    """

    def __init__(
        self,
        nominal_capacity_kwh: float,
        nominal_voltage_v: float,
        initial_soc: float,
        initial_soh: float,
        initial_temp_c: float,
        r_internal_nom_ohm: float = 0.025,  # Pack-level resistance (~0.39 mOhm/cell for 192S3P)
        thermal_capacitance_j_k: float = 1316571.0,
        thermal_loss_coefficient_w_k: float = 33.795,
        hvac_cop: float = 3.0,
        min_soc: float = 0.10,
        max_soc: float = 0.95,
    ):
        self.nom_capacity_kwh = float(nominal_capacity_kwh)
        self.nom_voltage_v = float(nominal_voltage_v)
        self.r_nom = float(r_internal_nom_ohm)
        self.c_th = float(thermal_capacitance_j_k)
        self.ua_loss = float(thermal_loss_coefficient_w_k)
        self.hvac_cop = float(hvac_cop)
        self.min_soc = float(min_soc)
        self.max_soc = float(max_soc)

        self.v_cell_nom = 3.2
        self.cap_cell_ah = 100.0
        self.wh_per_cell = self.v_cell_nom * self.cap_cell_ah
        self.total_cells = (self.nom_capacity_kwh * 1000.0) / self.wh_per_cell

        self.soc = float(initial_soc)
        self.soh = float(initial_soh)
        self.temp_c = float(initial_temp_c)

        self._out_dict: Dict[str, float] = {
            "p_achieved_dc_kw": 0.0,
            "p_hvac_kw": 0.0,
            "soc_end": 0.0,
            "soh_end": 0.0,
            "temp_cell_c": 0.0,
            "v_terminal_v": 0.0,
            "i_bess_a": 0.0,
            "losses_internal_kw": 0.0,
        }

    def _get_ocv_cell(self, soc: float) -> float:
        s = max(0.0, min(1.0, soc))
        return (
            3.435 * s**9 - 14.88 * s**8 + 26.35 * s**7 - 24.32 * s**6
            + 12.45 * s**5 - 3.42 * s**4 + 0.45 * s**3 - 0.015 * s**2
            + 0.185 * s + 2.85
        )

    def _get_r_internal(self, temp_c: float, soh: float) -> float:
        r_temp_factor = 1.0 + 3.5 * math.exp(-0.12 * (temp_c + 15.0))
        r_soh_factor = 1.0 + 1.5 * (1.0 - soh)
        return self.r_nom * r_temp_factor * r_soh_factor

    def step(self, p_demand_dc_kw: float, dt_hours: float, t_ambient_c: float) -> Dict[str, float]:
        """
        Executes a single chronological simulation time step at the DC terminal using
        trapezoidal midpoint OCV integration to eliminate forward-Euler energy drift.
        """
        dt_seconds = dt_hours * 3600.0

        cells_in_series = self.nom_voltage_v / self.v_cell_nom
        parallel_strings = self.total_cells / cells_in_series
        total_bank_capacity_ah = self.cap_cell_ah * parallel_strings
        current_capacity_ah = total_bank_capacity_ah * self.soh

        # 1. Predictor step for midpoint SOC & trapezoidal OCV evaluation
        v_ocv_start = self._get_ocv_cell(self.soc) * cells_in_series
        i_pred = (p_demand_dc_kw * 1000.0) / max(1.0, v_ocv_start)
        soc_pred_end = max(
            self.min_soc,
            min(self.max_soc, self.soc - (i_pred * dt_hours) / current_capacity_ah),
        )
        v_ocv_cell = 0.5 * (self._get_ocv_cell(self.soc) + self._get_ocv_cell(soc_pred_end))
        v_ocv_system = v_ocv_cell * cells_in_series

        r_int_system = self._get_r_internal(self.temp_c, self.soh)

        # 2. Current capacity boundaries (2C charge / 3C discharge)
        max_i_charge = 2.0 * total_bank_capacity_ah
        max_i_discharge = 3.0 * total_bank_capacity_ah

        # SoC Safeguard Derating
        derate_low_threshold = self.min_soc + 0.05
        if self.soc > 0.85:
            max_i_charge *= max(0.05, 1.0 - (self.soc - 0.85) / 0.10)
        elif self.soc < derate_low_threshold:
            span = max(1e-4, derate_low_threshold - self.min_soc)
            max_i_discharge *= max(0.05, (self.soc - self.min_soc) / span)

        # Temperature Safeguard Derating
        if self.temp_c <= 0.0 or self.temp_c > 55.0:
            max_i_charge, max_i_discharge = 0.0, 0.0
        elif self.temp_c > 45.0 or self.temp_c < 10.0:
            max_i_charge *= 0.3
            max_i_discharge *= 0.3

        p_target_dc_w = p_demand_dc_kw * 1000.0

        # SAM Quadratic Architecture: R*I^2 - V_ocv*I + P = 0
        discriminant = (v_ocv_system**2) - (4.0 * r_int_system * p_target_dc_w)
        if discriminant < 0 or r_int_system == 0:
            i_bess = p_target_dc_w / max(1.0, v_ocv_system)
        else:
            i_bess = (v_ocv_system - math.sqrt(discriminant)) / (2.0 * r_int_system)

        # Enforce C-rate boundary clips
        if i_bess > 0:
            i_bess = min(i_bess, max_i_discharge)
        else:
            i_bess = max(i_bess, -max_i_charge)

        # Enforce available energy boundary
        max_discharge_ah = max(0.0, (self.soc - self.min_soc) * current_capacity_ah)
        max_charge_ah = max(0.0, (self.max_soc - self.soc) * current_capacity_ah)
        if i_bess > 0:
            i_bess = min(i_bess, max_discharge_ah / dt_hours)
        else:
            i_bess = max(i_bess, -max_charge_ah / dt_hours)

        # Re-evaluate midpoint OCV with clipped current for exact energy reconciliation
        soc_actual_end = max(
            self.min_soc,
            min(self.max_soc, self.soc - (i_bess * dt_hours) / current_capacity_ah),
        )
        v_ocv_system = 0.5 * (self._get_ocv_cell(self.soc) + self._get_ocv_cell(soc_actual_end)) * cells_in_series

        # Re-derive terminal parameters
        p_achieved_dc_w = v_ocv_system * i_bess - (i_bess**2) * r_int_system
        p_achieved_dc_kw = p_achieved_dc_w / 1000.0
        v_terminal = v_ocv_system - i_bess * r_int_system
        losses_internal_w = (i_bess**2) * r_int_system

        # Thermal Equations
        p_hvac_kw = 0.0
        q_hvac_w = 0.0
        if self.temp_c > 25.0:
            q_hvac_w = -self.ua_loss * 3.0 * (self.temp_c - 25.0)
            p_hvac_kw = abs(q_hvac_w) / self.hvac_cop / 1000.0
        elif self.temp_c < 20.0:
            q_hvac_w = self.ua_loss * 3.0 * (20.0 - self.temp_c)
            p_hvac_kw = abs(q_hvac_w) / self.hvac_cop / 1000.0

        tau_denominator = 1.0 + (dt_seconds * self.ua_loss) / (2.0 * self.c_th)
        thermal_numerator = (
            self.temp_c * (1.0 - (dt_seconds * self.ua_loss) / (2.0 * self.c_th))
            + (dt_seconds / self.c_th) * (losses_internal_w + self.ua_loss * t_ambient_c + q_hvac_w)
        )
        self.temp_c = thermal_numerator / tau_denominator

        # State of Charge Integration
        self.soc = soc_actual_end

        # Degradation
        t_kelvin = self.temp_c + 273.15
        cal_temp_term = math.exp(-7230.0 * ((1.0 / t_kelvin) - (1.0 / 298.15)))
        cal_soc_term = math.exp(919.0 * (self.soc - 1.0))
        k_cal = 0.00266 * cal_temp_term * cal_soc_term

        dt_days = dt_hours / 24.0
        d_soh_calendar = 1.02 * k_cal * (0.5 / max(1e-5, math.sqrt(dt_days))) * dt_days

        equivalent_full_cycles = (abs(i_bess) * dt_hours) / (2.0 * current_capacity_ah)
        d_soh_cycle = equivalent_full_cycles * (0.20 / 4000.0)

        self.soh -= (d_soh_calendar + d_soh_cycle)
        self.soh = max(0.0, min(1.0, self.soh))

        self._out_dict["p_achieved_dc_kw"] = p_achieved_dc_kw
        self._out_dict["p_hvac_kw"] = p_hvac_kw
        self._out_dict["soc_end"] = self.soc
        self._out_dict["soh_end"] = self.soh
        self._out_dict["temp_cell_c"] = self.temp_c
        self._out_dict["v_terminal_v"] = v_terminal
        self._out_dict["i_bess_a"] = i_bess
        self._out_dict["losses_internal_kw"] = losses_internal_w / 1000.0

        return self._out_dict
