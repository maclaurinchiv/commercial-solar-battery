from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import itertools
import warnings
import numpy as np
import pandas as pd

from src.battery_model import LFPBatterySystem
from src.dispatch import (
    BatteryDispatchEngine,
    InfeasibleBackupCapacityError,
    PVOnlyDispatchEngine,
)
from src.economics import (
    FinancialAssumptions,
    TechnoEconomicModel,
    scale_battery_electrical_thermal_params,
)
from src.pv_model import PVSystemDesigner


@dataclass
class OptimizationConstraints:
    """Technical, spatial, and regulatory constraints for joint PV + BESS capacity sizing."""

    # Backup & Resilience Constraints
    backup_autonomy_hours: float = 2.0
    initial_soc: float = 0.95
    max_unmet_critical_kwh: float = 0.001        # Strict 100% critical-load coverage
    min_soc_floor: float = 0.10
    max_soc_ceiling: float = 0.95

    # Spatial & Grid Interconnection Constraints (NRS 097-2-1 / Facility Roof)
    available_roof_area_m2: float = 1100.0       # Usable roof area on 1,200 m2 warehouse
    pv_power_density_kwp_per_m2: float = 0.205   # ~400 Wp module (~1.95 m2)
    max_sseg_export_kw: float = 100.0            # Municipal export limit / NMD cap (kW)

    # Modular Sizing Grid (Discrete commercial increments for Stage 1)
    pv_candidates_kwp: List[float] = field(
        default_factory=lambda: [0.0, 60.0, 90.0, 110.0, 130.0, 150.0, 180.0, 200.0]
    )
    bess_energy_candidates_kwh: List[float] = field(
        default_factory=lambda: [0.0, 92.16, 138.24, 184.32, 230.40, 276.48, 368.64]
    )
    bess_power_candidates_kw: List[float] = field(
        default_factory=lambda: [0.0, 50.0, 75.0, 100.0, 125.0, 150.0]
    )

    # Future Expansion Stress-Test (+15% demand growth requirement)
    enforce_expansion_check: bool = True
    future_demand_growth_factor: float = 1.15


def simulate_pv_only_baseline(
    solar_ac_kw: pd.Series,
    load_kw: pd.Series,
    crit_load_kw: pd.Series,
    outage: pd.Series,
    t_imp: pd.Series,
    t_exp: pd.Series,
    dt_hours: float = 0.25,
) -> pd.DataFrame:
    """Fast vectorized chronological dispatch for PV-Only (0 kWh BESS) candidates."""
    is_outage = outage.to_numpy(dtype=np.int8) == 1
    p_solar = solar_ac_kw.to_numpy(dtype=np.float64)
    p_load = load_kw.to_numpy(dtype=np.float64)
    p_crit = crit_load_kw.to_numpy(dtype=np.float64)
    imp_rate = t_imp.to_numpy(dtype=np.float64)
    exp_rate = t_exp.to_numpy(dtype=np.float64)

    p_solar_eff = np.where(is_outage, 0.0, p_solar)
    curtailed = np.where(is_outage, p_solar, 0.0)
    net_ac = p_solar_eff - p_load

    p_import = np.where(is_outage, 0.0, np.maximum(0.0, -net_ac))
    p_export = np.where(is_outage, 0.0, np.maximum(0.0, net_ac))

    crit_req_kwh = np.where(is_outage, p_crit * dt_hours, 0.0)
    unmet_crit_kwh = crit_req_kwh.copy()

    return pd.DataFrame(
        index=solar_ac_kw.index,
        data={
            "p_solar_ac": p_solar,
            "p_load_kw": p_load,
            "critical_load_kw": p_crit,
            "grid_outage": outage.to_numpy(dtype=np.int8),
            "p_batt_dc": 0.0,
            "p_batt_ac": 0.0,
            "p_hvac_kw": 0.0,
            "losses_internal_kw": 0.0,
            "soc": 0.0,
            "soh": 0.0,
            "p_grid_import_kw": p_import,
            "p_grid_export_kw": p_export,
            "curtailed_solar_kw": curtailed,
            "critical_load_requested_kwh": crit_req_kwh,
            "critical_load_supplied_kwh": 0.0,
            "unmet_critical_load_kwh": unmet_crit_kwh,
            "cost_import_zar": p_import * imp_rate * dt_hours,
            "revenue_export_zar": p_export * exp_rate * dt_hours,
        },
    )


def evaluate_candidate_configuration(
    pv_kwp: float,
    bess_kwh: float,
    bess_kw: float,
    unit_solar_ac_per_kwp: pd.Series,
    load_kw: pd.Series,
    crit_load_kw: pd.Series,
    crit_energy_kwh: pd.Series,
    outage: pd.Series,
    ambient_c: pd.Series,
    t_imp: pd.Series,
    t_exp: pd.Series,
    grid_baseline_sim_df: pd.DataFrame,
    constraints: OptimizationConstraints,
    fin_assumptions: FinancialAssumptions,
    dt_hours: float = 0.25,
) -> Dict[str, object]:
    """Evaluates a single (pv_kwp, bess_kwh, bess_kw) decision vector across technical and financial constraints."""
    result_record = {
        "pv_kwp": pv_kwp,
        "bess_kwh": bess_kwh,
        "bess_kw": bess_kw,
        "feasible": False,
        "infeasibility_reason": "",
        "lifecycle_cost_zar": np.inf,
        "npv_zar": -np.inf,
        "irr_pct": np.nan,
        "simple_payback_yrs": np.inf,
        "total_capex_zar": np.nan,
        "year1_net_bill_zar": np.nan,
        "annual_savings_zar": np.nan,
        "pv_self_consumption_pct": np.nan,
        "energy_self_sufficiency_pct": np.nan,
        "peak_demand_reduction_pct": np.nan,
        "unmet_critical_kwh": np.nan,
        "normal_min_soc_pct": np.nan,
        "end_year1_soh_pct": np.nan,
        "expansion_ready": False,
    }

    # --- Constraint 1: Structural & Configuration Consistency ---
    if (bess_kwh == 0.0 and bess_kw > 0.0) or (bess_kwh > 0.0 and bess_kw == 0.0):
        result_record["infeasibility_reason"] = "Mismatched BESS energy and PCS power (one is zero)."
        return result_record

    # --- Constraint 2: Roof Area Spatial Limit ---
    max_roof_kwp = constraints.available_roof_area_m2 * constraints.pv_power_density_kwp_per_m2
    if pv_kwp > max_roof_kwp + 1e-6:
        result_record["infeasibility_reason"] = (
            f"PV size ({pv_kwp:.1f} kWp) exceeds roof limit ({max_roof_kwp:.1f} kWp)."
        )
        return result_record

    # --- Constraint 3: C-Rate Hardware Bounds (0.20C <= P_pcs / E_bess <= 1.50C) ---
    if bess_kwh > 0.0:
        c_rate = bess_kw / bess_kwh
        if c_rate < 0.20 or c_rate > 1.50:
            result_record["infeasibility_reason"] = f"C-rate ({c_rate:.2f}C) outside [0.20C, 1.50C]."
            return result_record

    p_solar_ac = unit_solar_ac_per_kwp * pv_kwp

    # --- Run Chronological Dispatch Simulation ---
    if bess_kwh == 0.0:
        if constraints.backup_autonomy_hours > 0.0:
            result_record["infeasibility_reason"] = (
                f"No BESS backup: cannot guarantee {constraints.backup_autonomy_hours:.1f}h "
                f"worst-case critical-load autonomy."
            )
            return result_record
        
        sim_df = simulate_pv_only_baseline(
            solar_ac_kw=p_solar_ac,
            load_kw=load_kw,
            crit_load_kw=crit_load_kw,
            outage=outage,
            t_imp=t_imp,
            t_exp=t_exp,
            dt_hours=dt_hours,
        )
        normal_min_soc = 0.0
        unmet_crit = float(sim_df["unmet_critical_load_kwh"].sum())

        if unmet_crit > constraints.max_unmet_critical_kwh + 1e-4:
            result_record["unmet_critical_kwh"] = unmet_crit
            result_record["infeasibility_reason"] = (
                f"No BESS backup: {unmet_crit:.2f} kWh critical load unmet during outages."
            )
            return result_record
    else:
        pack_params = scale_battery_electrical_thermal_params(
            bess_kwh=bess_kwh,
            initial_soc=constraints.initial_soc,
        )
        bess_model = LFPBatterySystem(**pack_params)
        engine = BatteryDispatchEngine(
            **pack_params,
            max_power_kw=bess_kw,
            backup_autonomy_hours=constraints.backup_autonomy_hours,
        )
        engine.set_battery_system(bess_model)

        try:
            reqs = engine.calculate_backup_requirements(
                critical_load_kw=crit_load_kw,
                critical_energy_kwh=crit_energy_kwh,
                dt_hours=dt_hours,
            )
            normal_min_soc = reqs["normal_min_soc"]
        except InfeasibleBackupCapacityError as exc:
            result_record["infeasibility_reason"] = str(exc)
            return result_record

        sim_df = engine.run_simulation(
            p_solar_ac=p_solar_ac,
            p_load_kw=load_kw,
            tariff_import_per_kwh=t_imp,
            tariff_export_per_kwh=t_exp,
            t_ambient_c=ambient_c,
            critical_load_kw=crit_load_kw,
            critical_energy_kwh=crit_energy_kwh,
            grid_outage=outage,
            dt_hours=dt_hours,
        )

        # --- Constraint 4: Strict Critical-Load Autonomy Validation ---
        autonomy_check = engine.validate_autonomy(sim_df, dt_hours=dt_hours)
        unmet_crit = autonomy_check["total_unmet_critical_kwh"]
        result_record["unmet_critical_kwh"] = unmet_crit
        result_record["normal_min_soc_pct"] = normal_min_soc * 100.0

        if not autonomy_check["autonomy_passed"]:
            result_record["infeasibility_reason"] = (
                f"Failed {constraints.backup_autonomy_hours:.0f}h autonomy check "
                f"(unmet={unmet_crit:.3f} kWh, failed_windows={autonomy_check['failed_2h_windows']})."
            )
            return result_record
        

    # --- Constraint 5: Grid SSEG Export Limit (NRS 097-2-1) ---
    max_export_kw = float(sim_df["p_grid_export_kw"].max())
    if max_export_kw > constraints.max_sseg_export_kw + 1e-3:
        result_record["infeasibility_reason"] = (
            f"Peak grid export ({max_export_kw:.1f} kW) exceeds SSEG limit ({constraints.max_sseg_export_kw:.1f} kW)."
        )
        return result_record

    # --- Constraint 6: +15% Future Demand Expansion Check (Power & 2h Energy) ---
    expansion_ok = True
    if bess_kwh > 0.0:
        scaled_crit_load = crit_load_kw * constraints.future_demand_growth_factor
        scaled_crit_energy = crit_energy_kwh * constraints.future_demand_growth_factor

        # 1. Check PCS peak power at +15% load
        if float(scaled_crit_load.max()) > bess_kw + 1e-6:
            expansion_ok = False
            if constraints.enforce_expansion_check:
                result_record["infeasibility_reason"] = (
                    f"PCS power ({bess_kw:.1f} kW) cannot meet +15% peak critical load "
                    f"({float(scaled_crit_load.max()):.1f} kW)."
                )
                return result_record

        # 2. Check BESS energy capacity for 2h autonomy at +15% load
        try:
            engine.calculate_backup_requirements(
                critical_load_kw=scaled_crit_load,
                critical_energy_kwh=scaled_crit_energy,
                dt_hours=dt_hours,
            )
        except InfeasibleBackupCapacityError as exc:
            expansion_ok = False
            if constraints.enforce_expansion_check:
                result_record["infeasibility_reason"] = f"Failed +15% energy autonomy check: {exc}"
                return result_record

    # --- Financial & Lifecycle Cost (NPC) Evaluation ---
    econ_model = TechnoEconomicModel(
        pv_capacity_kwp=pv_kwp,
        pv_inverter_kw=pv_kwp,
        bess_capacity_kwh=bess_kwh,
        bess_inverter_kw=bess_kw,
        assumptions=fin_assumptions,
    )

    capex_df = econ_model.compute_capex_breakdown()
    opex_yr1 = econ_model.compute_annual_opex_year1(capex_df)

    total_capex_zar = float(capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "PV + BESS (ZAR)"])
    total_opex_yr1_zar = float(opex_yr1["PV + BESS"])

    grid_bill_yr1 = econ_model.decompose_year1_electricity_bill(grid_baseline_sim_df, dt_hours)
    cand_bill_yr1 = econ_model.decompose_year1_electricity_bill(sim_df, dt_hours)

    cf_df = econ_model.build_cash_flow_schedule(
        bill_grid=grid_bill_yr1,
        bill_scenario=cand_bill_yr1,
        initial_capex_zar=total_capex_zar,
        year1_opex_zar=total_opex_yr1_zar,
        has_pv=(pv_kwp > 0.0),
        has_bess=(bess_kwh > 0.0),
    )

    fin_metrics = econ_model.summarize_financial_metrics(
        cf_df=cf_df,
        bill_grid=grid_bill_yr1,
        bill_scenario=cand_bill_yr1,
        initial_capex_zar=total_capex_zar,
        year1_opex_zar=total_opex_yr1_zar,
    )

    total_load_kwh = float((sim_df["p_load_kw"] * dt_hours).sum())
    total_solar_kwh = float((sim_df["p_solar_ac"] * dt_hours).sum())
    grid_import_kwh = float((sim_df["p_grid_import_kw"] * dt_hours).sum())
    grid_export_kwh = float((sim_df["p_grid_export_kw"] * dt_hours).sum())
    curtailed_kwh = float((sim_df["curtailed_solar_kw"] * dt_hours).sum())

    pv_sc_pct = (
        max(0.0, total_solar_kwh - grid_export_kwh - curtailed_kwh) / total_solar_kwh * 100.0
        if total_solar_kwh > 0
        else 0.0
    )
    self_suff_pct = max(0.0, (1.0 - grid_import_kwh / total_load_kwh) * 100.0)
    base_peak = float(grid_baseline_sim_df["p_grid_import_kw"].max())
    cand_peak = float(sim_df["p_grid_import_kw"].max())
    peak_red_pct = ((base_peak - cand_peak) / base_peak * 100.0) if base_peak > 0 else 0.0

    result_record.update({
        "feasible": True,
        "infeasibility_reason": "None",
        "lifecycle_cost_zar": fin_metrics["20-Year Lifecycle Cost (ZAR)"],
        "npv_zar": fin_metrics["Net Present Value - NPV (ZAR)"],
        "irr_pct": fin_metrics["Internal Rate of Return - IRR (%)"],
        "simple_payback_yrs": fin_metrics["Simple Payback Period (Years)"],
        "total_capex_zar": total_capex_zar,
        "year1_net_bill_zar": cand_bill_yr1["Net Annual Utility Bill (ZAR)"],
        "annual_savings_zar": fin_metrics["Year 1 Electricity Savings (ZAR)"],
        "pv_self_consumption_pct": pv_sc_pct,
        "energy_self_sufficiency_pct": self_suff_pct,
        "peak_demand_reduction_pct": peak_red_pct,
        "end_year1_soh_pct": float(sim_df["soh"].iloc[-1] * 100.0) if bess_kwh > 0 else np.nan,
        "expansion_ready": expansion_ok,
    })
    return result_record


def run_joint_pv_bess_optimisation(
    unit_solar_ac_per_kwp: pd.Series,
    load_kw: pd.Series,
    crit_load_kw: pd.Series,
    crit_energy_kwh: pd.Series,
    outage: pd.Series,
    ambient_c: pd.Series,
    t_imp: pd.Series,
    t_exp: pd.Series,
    constraints: Optional[OptimizationConstraints] = None,
    fin_assumptions: Optional[FinancialAssumptions] = None,
    dt_hours: float = 0.25,
    refine_around_best: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object], float]:
    """
    Two-stage joint capacity optimization minimizing 20-year Net Present Cost (NPC).

    Returns:
        Tuple[pd.DataFrame, Dict[str, object], float]:
            - results_df: Complete evaluated search table sorted by feasibility and 20-Year NPC.
            - optimal_config: Dictionary of the top-ranked feasible configuration.
            - grid_npc: Reference 20-Year NPC (ZAR) for the Grid-Only baseline.
    """
    if constraints is None:
        constraints = OptimizationConstraints()
    if fin_assumptions is None:
        fin_assumptions = FinancialAssumptions()

    # 1. Compute Grid-Only Reference Baseline (0 kWp PV, 0 kWh BESS)
    zero_solar = unit_solar_ac_per_kwp * 0.0
    grid_baseline_df = simulate_pv_only_baseline(
        solar_ac_kw=zero_solar,
        load_kw=load_kw,
        crit_load_kw=crit_load_kw,
        outage=outage,
        t_imp=t_imp,
        t_exp=t_exp,
        dt_hours=dt_hours,
    )
    base_econ = TechnoEconomicModel(0.0, 0.0, 0.0, 0.0, fin_assumptions)
    grid_bill_yr1 = base_econ.decompose_year1_electricity_bill(grid_baseline_df, dt_hours)
    grid_cf = base_econ.build_cash_flow_schedule(
        bill_grid=grid_bill_yr1,
        bill_scenario=grid_bill_yr1,
        initial_capex_zar=0.0,
        year1_opex_zar=0.0,
        has_pv=False,
        has_bess=False,
    )
    grid_npc = base_econ.summarize_financial_metrics(
        cf_df=grid_cf,
        bill_grid=grid_bill_yr1,
        bill_scenario=grid_bill_yr1,
        initial_capex_zar=0.0,
        year1_opex_zar=0.0,
    )["20-Year Lifecycle Cost (ZAR)"]
    print(f"Reference Grid-Only 20-Year Lifecycle Cost (NPC): R {grid_npc:,.2f}")

    # 2. Stage 1: Coarse Commercial Modular Grid Search
    stage1_grid = list(
        itertools.product(
            constraints.pv_candidates_kwp,
            constraints.bess_energy_candidates_kwh,
            constraints.bess_power_candidates_kw,
        )
    )
    print(f"[Stage 1] Evaluating {len(stage1_grid)} candidate (PV, BESS_kWh, PCS_kW) combinations...")

    evaluated_records: List[Dict[str, object]] = []
    visited_keys = set()

    for pv_kwp, bess_kwh, bess_kw in stage1_grid:
        key = (round(pv_kwp, 2), round(bess_kwh, 2), round(bess_kw, 2))
        if key in visited_keys:
            continue
        visited_keys.add(key)

        rec = evaluate_candidate_configuration(
            pv_kwp=pv_kwp,
            bess_kwh=bess_kwh,
            bess_kw=bess_kw,
            unit_solar_ac_per_kwp=unit_solar_ac_per_kwp,
            load_kw=load_kw,
            crit_load_kw=crit_load_kw,
            crit_energy_kwh=crit_energy_kwh,
            outage=outage,
            ambient_c=ambient_c,
            t_imp=t_imp,
            t_exp=t_exp,
            grid_baseline_sim_df=grid_baseline_df,
            constraints=constraints,
            fin_assumptions=fin_assumptions,
            dt_hours=dt_hours,
        )
        rec["stage"] = "Stage 1 (Coarse)"
        evaluated_records.append(rec)

    df_stage1 = pd.DataFrame(evaluated_records)
    feasible_s1 = df_stage1[df_stage1["feasible"]].sort_values("lifecycle_cost_zar")

    if feasible_s1.empty:
        results_df = df_stage1.sort_values(by="lifecycle_cost_zar", ascending=True).reset_index(drop=True)
        print("\n[!] No feasible configurations found:")
        print(results_df["infeasibility_reason"].value_counts().to_string())
        raise RuntimeError("No feasible PV + BESS configuration found under current constraints.")

    best_s1 = feasible_s1.iloc[0]
    print(
        f"[Stage 1 Best] PV={best_s1['pv_kwp']:.1f} kWp | "
        f"BESS={best_s1['bess_kwh']:.2f} kWh / {best_s1['bess_kw']:.1f} kW | "
        f"NPC=R {best_s1['lifecycle_cost_zar']:,.2f} | NPV=R {best_s1['npv_zar']:,.2f}"
    )

    # 3. Stage 2: Local Neighborhood Refinement around Stage 1 Optimum
    if refine_around_best and best_s1["bess_kwh"] > 0:
        pv_fine = [
            max(0.0, best_s1["pv_kwp"] + delta)
            for delta in [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
        ]
        bess_e_fine = [
            max(46.08, round(best_s1["bess_kwh"] + delta, 2))
            for delta in [-46.08, -23.04, 0.0, 23.04, 46.08]
        ]
        bess_p_fine = [
            max(25.0, best_s1["bess_kw"] + delta)
            for delta in [-15.0, -10.0, 0.0, 10.0, 15.0]
        ]

        fine_grid = list(itertools.product(pv_fine, bess_e_fine, bess_p_fine))
        print(f"[Stage 2] Refining around optimum ({len(fine_grid)} local neighbours)...")

        for pv_kwp, bess_kwh, bess_kw in fine_grid:
            key = (round(pv_kwp, 2), round(bess_kwh, 2), round(bess_kw, 2))
            if key in visited_keys:
                continue
            visited_keys.add(key)

            rec = evaluate_candidate_configuration(
                pv_kwp=pv_kwp,
                bess_kwh=bess_kwh,
                bess_kw=bess_kw,
                unit_solar_ac_per_kwp=unit_solar_ac_per_kwp,
                load_kw=load_kw,
                crit_load_kw=crit_load_kw,
                crit_energy_kwh=crit_energy_kwh,
                outage=outage,
                ambient_c=ambient_c,
                t_imp=t_imp,
                t_exp=t_exp,
                grid_baseline_sim_df=grid_baseline_df,
                constraints=constraints,
                fin_assumptions=fin_assumptions,
                dt_hours=dt_hours,
            )
            rec["stage"] = "Stage 2 (Refined)"
            evaluated_records.append(rec)

    results_df = pd.DataFrame(evaluated_records).sort_values(
        by=["feasible", "lifecycle_cost_zar"], ascending=[False, True]
    ).reset_index(drop=True)

    optimal_config = results_df[results_df["feasible"]].iloc[0].to_dict()
    return results_df, optimal_config, grid_npc


def audit_top_candidates_discrete(
    top_candidates_df: pd.DataFrame,
    base_designer: PVSystemDesigner,
    module_specs: dict,
    site_specs: dict,
    cec_inverter_specs: pd.Series,
    load_kw: pd.Series,
    crit_load_kw: pd.Series,
    crit_energy_kwh: pd.Series,
    outage: pd.Series,
    ambient_c: pd.Series,
    t_imp: pd.Series,
    t_exp: pd.Series,
    initial_soc: float = 0.95,
    backup_autonomy_hours: float = 2.0,
    dt_hours: float = 0.25,
    fin_assumptions: Optional[FinancialAssumptions] = None,
) -> pd.DataFrame:
    """
    Re-simulates top optimizer candidates using discrete PV string/inverter quantization
    (`PVSystemDesigner.size_system()`) to verify alignment with the continuous-PV optimizer.
    """
    pv_engine = PVOnlyDispatchEngine(backup_autonomy_hours=backup_autonomy_hours)
    df_grid_only = pv_engine.run_simulation(
        p_solar_ac=pd.Series(0.0, index=load_kw.index),
        p_load_kw=load_kw,
        tariff_import_per_kwh=t_imp,
        tariff_export_per_kwh=t_exp,
        critical_load_kw=crit_load_kw,
        critical_energy_kwh=crit_energy_kwh,
        grid_outage=outage,
        dt_hours=dt_hours,
    )

    audit_rows = []
    for _, row in top_candidates_df.iterrows():
        cand_pv = float(row["pv_kwp"])
        cand_bess_kwh = float(row["bess_kwh"])
        cand_bess_kw = float(row["bess_kw"])

        if cand_pv <= 0.0:
            realized_pv_cand = 0.0
            solar_cand = pd.Series(0.0, index=load_kw.index)
        else:
            designer_cand = PVSystemDesigner(
                module_stc_specs=module_specs,
                site_specs=site_specs,
                cec_inverter_specs=cec_inverter_specs,
                required_array_size_kw=cand_pv,
                surface_tilt=base_designer.surface_tilt,
                surface_azimuth=base_designer.surface_azimuth,
                target_year=base_designer.target_year,
            )
            designer_cand.weather_df = base_designer.weather_df.copy()
            designer_cand.location_obj = base_designer.location_obj
            designer_cand.dt_hours = base_designer.dt_hours
            layout_cand = designer_cand.size_system()
            realized_pv_cand = layout_cand["realized_dc_capacity_kw"]

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                _, kw_cand, _ = designer_cand.calculate_power_and_losses(0, 0, 0, 0, 0)

            kw_cand.index = kw_cand.index.tz_localize(None)
            solar_cand = kw_cand.reindex(load_kw.index)

        df_pv_only = pv_engine.run_simulation(
            p_solar_ac=solar_cand,
            p_load_kw=load_kw,
            tariff_import_per_kwh=t_imp,
            tariff_export_per_kwh=t_exp,
            critical_load_kw=crit_load_kw,
            critical_energy_kwh=crit_energy_kwh,
            grid_outage=outage,
            dt_hours=dt_hours,
        )

        bess_params_cand = scale_battery_electrical_thermal_params(
            bess_kwh=cand_bess_kwh,
            initial_soc=initial_soc,
        )
        bess_cand = LFPBatterySystem(**bess_params_cand)
        eng_cand = BatteryDispatchEngine(
            **bess_params_cand,
            max_power_kw=cand_bess_kw,
            backup_autonomy_hours=backup_autonomy_hours,
        )
        eng_cand.set_battery_system(bess_cand)
        df_sim_cand = eng_cand.run_simulation(
            p_solar_ac=solar_cand,
            p_load_kw=load_kw,
            tariff_import_per_kwh=t_imp,
            tariff_export_per_kwh=t_exp,
            t_ambient_c=ambient_c,
            critical_load_kw=crit_load_kw,
            critical_energy_kwh=crit_energy_kwh,
            grid_outage=outage,
            dt_hours=dt_hours,
        )

        econ_cand = TechnoEconomicModel(
            pv_capacity_kwp=realized_pv_cand,
            pv_inverter_kw=realized_pv_cand,
            bess_capacity_kwh=cand_bess_kwh,
            bess_inverter_kw=cand_bess_kw,
            assumptions=fin_assumptions,
        )
        _, fin_cand, _, _ = econ_cand.run_full_techno_economic_analysis(
            df_grid_only=df_grid_only,
            df_pv_only=df_pv_only,
            df_pv_bess=df_sim_cand,
            dt_hours=dt_hours,
        )

        sim_npc = float(fin_cand.loc["20-Year Lifecycle Cost (ZAR)", "PV + BESS"])
        opt_npc = float(row["lifecycle_cost_zar"])
        audit_rows.append({
            "Target_PV_kWp": cand_pv,
            "Realized_PV_kWp": round(realized_pv_cand, 2),
            "BESS_kWh": cand_bess_kwh,
            "PCS_kW": cand_bess_kw,
            "Opt_NPC_ZAR": round(opt_npc, 2),
            "Discrete_NPC_ZAR": round(sim_npc, 2),
            "NPC_Diff_Pct": round(((sim_npc - opt_npc) / opt_npc) * 100.0, 3),
            "Opt_NPV_ZAR": round(float(row["npv_zar"]), 2),
            "Discrete_NPV_ZAR": round(float(fin_cand.loc["Net Present Value - NPV (ZAR)", "PV + BESS"]), 2),
            "Unmet_Crit_kWh": round(float(df_sim_cand["unmet_critical_load_kwh"].sum()), 4),
        })

    return pd.DataFrame(audit_rows)