
from typing import Dict, Optional, Tuple
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates



def calculate_scenario_kpis(
    sim_df: pd.DataFrame,
    scenario_name: str,
    dt_hours: Optional[float] = None,
    grid_baseline_cost_zar: Optional[float] = None,
) -> Dict[str, float]:
    """
    Computes energy, resilience, and annual electricity cost KPIs from a simulation DataFrame
    (compatible with Grid-only, PV-only, and PV + BESS outputs).
    """
    if dt_hours is None:
        if isinstance(sim_df.index, pd.DatetimeIndex) and len(sim_df) > 1:
            diffs = sim_df.index.to_series().diff().dropna().dt.total_seconds() / 3600.0
            dt_hours = float(diffs.median()) if not diffs.empty and diffs.median() > 0 else 1.0
        else:
            dt_hours = 1.0

    total_load_kwh = float((sim_df["p_load_kw"] * dt_hours).sum())
    total_solar_kwh = float((sim_df["p_solar_ac"] * dt_hours).sum())
    grid_import_kwh = float((sim_df["p_grid_import_kw"] * dt_hours).sum())
    grid_export_kwh = float((sim_df["p_grid_export_kw"] * dt_hours).sum())
    curtailed_kwh = float((sim_df["curtailed_solar_kw"] * dt_hours).sum())

    # Self-consumed PV = total solar minus exported and curtailed solar
    pv_self_consumed_kwh = max(0.0, total_solar_kwh - grid_export_kwh - curtailed_kwh)
    pv_self_consumption_pct = (
        (pv_self_consumed_kwh / total_solar_kwh * 100.0)
        if total_solar_kwh > 0
        else 0.0
    )
    energy_self_sufficiency_pct = (
        max(0.0, (1.0 - (grid_import_kwh / total_load_kwh)) * 100.0)
        if total_load_kwh > 0
        else 0.0
    )

    peak_grid_demand_kw = float(sim_df["p_grid_import_kw"].max())
    unmet_crit_kwh = float(sim_df["unmet_critical_load_kwh"].sum())
    crit_req_kwh = float(sim_df["critical_load_requested_kwh"].sum())
    crit_coverage_pct = (
        ((crit_req_kwh - unmet_crit_kwh) / crit_req_kwh * 100.0)
        if crit_req_kwh > 0
        else 100.0
    )

    import_cost_zar = float(sim_df["cost_import_zar"].sum())
    export_rev_zar = float(sim_df["revenue_export_zar"].sum())
    net_annual_cost_zar = import_cost_zar - export_rev_zar

    if grid_baseline_cost_zar is not None and grid_baseline_cost_zar > 0:
        annual_savings_zar = grid_baseline_cost_zar - net_annual_cost_zar
        cost_reduction_pct = (annual_savings_zar / grid_baseline_cost_zar) * 100.0
    else:
        annual_savings_zar = 0.0
        cost_reduction_pct = 0.0

    end_soh_pct = (
        float(sim_df["soh"].iloc[-1] * 100.0)
        if "soh" in sim_df and sim_df["soh"].iloc[-1] > 0
        else np.nan
    )

    return {
        "Scenario": scenario_name,
        "Annual Facility Load (MWh)": total_load_kwh / 1000.0,
        "Annual PV Generation (MWh)": total_solar_kwh / 1000.0,
        "PV Self-Consumption (%)": pv_self_consumption_pct,
        "Energy Self-Sufficiency (%)": energy_self_sufficiency_pct,
        "Grid Import (MWh)": grid_import_kwh / 1000.0,
        "Grid Export (MWh)": grid_export_kwh / 1000.0,
        "Curtailed PV (MWh)": curtailed_kwh / 1000.0,
        "Peak Grid Demand (kW)": peak_grid_demand_kw,
        "Critical Load Coverage (%)": crit_coverage_pct,
        "Unmet Critical Load (kWh)": unmet_crit_kwh,
        "End-of-Year Battery SOH (%)": end_soh_pct,
        "Gross Import Cost (ZAR)": import_cost_zar,
        "Export Revenue (ZAR)": export_rev_zar,
        "Net Annual Cost (ZAR)": net_annual_cost_zar,
        "Annual Savings vs Grid-Only (ZAR)": annual_savings_zar,
        "Annual Cost Reduction (%)": cost_reduction_pct,
    }


def validate_bess_against_sam(
    df_dispatch: pd.DataFrame,
    sam_csv_path: str,
    dt_hours: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validates custom Python BESS and microgrid dispatch metrics against NREL SAM GUI exports
    ('sam_timeseries_results.csv'). Computes RMSE, MAE, MBE, and R^2 across five core variables:
      1. Battery State of Charge (%)
      2. Battery Cell Temperature (°C)
      3. Battery AC Power (kW) — aligned to (+ discharge / - charge)
      4. Grid Import Power (kW)
      5. Grid Export Power (kW)
      6. Unmet Critical Load (kWh)

    Parameters:
        df_dispatch (pd.DataFrame): Output from BatteryDispatchEngine.run_simulation.
        sam_csv_path (str): File path to 'sam_timeseries_results.csv'.
        dt_hours (float, optional): Simulation timestep in hours (inferred if None).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            - summary_df: Validation error metrics table (RMSE, MAE, MBE, R2).
            - aligned_df: Step-by-step Python vs. SAM comparison DataFrame for plotting.
    """
    try:
        # sep=None with engine='python' automatically handles comma- or tab-delimited SAM exports
        df_sam = pd.read_csv(sam_csv_path, sep=None, engine="python")
    except Exception as e:
        raise IOError(f"Failed to read SAM CSV file at '{sam_csv_path}'. Error: {e}")

    df_sam.columns = df_sam.columns.str.strip()

    # Infer timestep in hours if not explicitly supplied
    if dt_hours is None:
        if isinstance(df_dispatch.index, pd.DatetimeIndex) and len(df_dispatch) > 1:
            diffs = df_dispatch.index.to_series().diff().dropna().dt.total_seconds() / 3600.0
            dt_hours = float(diffs.median()) if not diffs.empty and diffs.median() > 0 else 1.0
        else:
            dt_hours = 1.0

    # Helper to locate exact SAM columns by prefix (handles 'Name | (Unit)' format)
    def _find_sam_col(prefix: str) -> str:
        matches = [c for c in df_sam.columns if c.lower().startswith(prefix.lower())]
        if not matches:
            raise KeyError(
                f"Expected SAM column starting with '{prefix}' not found. "
                f"Available columns: {list(df_sam.columns)}"
            )
        return matches[0]

    col_soc = _find_sam_col("Battery state of charge")
    col_temp = _find_sam_col("Battery temperature")
    col_batt_ac = _find_sam_col("Electricity to/from battery AC")
    col_grid_imp = _find_sam_col("Electricity from grid")
    col_grid_exp = _find_sam_col("Electricity to grid")
    col_crit_unmet = _find_sam_col("Critical load unmet in this timestep")

    # Align lengths if SAM and Python series differ slightly
    min_len = min(len(df_sam), len(df_dispatch))
    if len(df_sam) != len(df_dispatch):
        print(
            f"[!] Warning: Shape mismatch! Python has {len(df_dispatch)} steps, "
            f"SAM has {len(df_sam)} steps. Truncating to {min_len} steps."
        )

    df_sam_sub = df_sam.iloc[:min_len]
    df_py_sub = df_dispatch.iloc[:min_len]

    # Extract & normalize SAM series to match Python units and sign conventions
    sam_soc_raw = df_sam_sub[col_soc].to_numpy(dtype=np.float64)
    sam_soc_pct = sam_soc_raw if np.max(sam_soc_raw) > 1.01 else sam_soc_raw * 100.0
    py_soc_pct = df_py_sub["soc"].to_numpy(dtype=np.float64) * 100.0

    sam_temp_c = df_sam_sub[col_temp].to_numpy(dtype=np.float64)
    py_temp_c = df_py_sub["temp_cell_c"].to_numpy(dtype=np.float64)

    # Sign convention alignment:
    # SAM 'Electricity to/from battery AC' is (+ charge / - discharge)
    # Python 'p_batt_ac' is (+ discharge / - charge)
    sam_batt_ac_kw = df_sam_sub[col_batt_ac].to_numpy(dtype=np.float64)
    py_batt_ac_kw = df_py_sub["p_batt_ac"].to_numpy(dtype=np.float64)

    # Convert SAM step grid energy (kWh per 15-min step) to average power (kW) using dt_hours = 0.25
    sam_grid_imp_kw = df_sam_sub[col_grid_imp].to_numpy(dtype=np.float64) / dt_hours
    py_grid_imp_kw = df_py_sub["p_grid_import_kw"].to_numpy(dtype=np.float64)

    sam_grid_exp_kw = df_sam_sub[col_grid_exp].to_numpy(dtype=np.float64) / dt_hours
    py_grid_exp_kw = df_py_sub["p_grid_export_kw"].to_numpy(dtype=np.float64)

    # Convert SAM unmet critical power (kW) to step energy (kWh)
    sam_crit_unmet_kwh = df_sam_sub[col_crit_unmet].to_numpy(dtype=np.float64) * dt_hours
    py_crit_unmet_kwh = df_py_sub["unmet_critical_load_kwh"].to_numpy(dtype=np.float64)

    # Build aligned comparison DataFrame
    aligned_df = pd.DataFrame(
        {
            "py_soc_pct": py_soc_pct,
            "sam_soc_pct": sam_soc_pct,
            "soc_error_pct": py_soc_pct - sam_soc_pct,
            "py_temp_c": py_temp_c,
            "sam_temp_c": sam_temp_c,
            "temp_error_c": py_temp_c - sam_temp_c,
            "py_batt_ac_kw": py_batt_ac_kw,
            "sam_batt_ac_kw": sam_batt_ac_kw,
            "batt_ac_error_kw": py_batt_ac_kw - sam_batt_ac_kw,
            "py_grid_import_kw": py_grid_imp_kw,
            "sam_grid_import_kw": sam_grid_imp_kw,
            "grid_import_error_kw": py_grid_imp_kw - sam_grid_imp_kw,
            "py_grid_export_kw": py_grid_exp_kw,
            "sam_grid_export_kw": sam_grid_exp_kw,
            "grid_export_error_kw": py_grid_exp_kw - sam_grid_exp_kw,
            "py_unmet_crit_kwh": py_crit_unmet_kwh,
            "sam_unmet_crit_kwh": sam_crit_unmet_kwh,
        },
        index=df_py_sub.index,
    )

    # Metric computation helper (RMSE, MAE, MBE, R^2)
    def _compute_stats(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
        err = y_pred - y_true
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        mbe = float(np.mean(err))  # Positive = Python overpredicts vs. SAM
        max_abs = float(np.max(np.abs(err)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else (1.0 if ss_res <= 1e-12 else 0.0)
        return {
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "MBE": round(mbe, 4),
            "Max_Abs_Error": round(max_abs, 4),
            "R2": round(r2, 4),
        }

    metrics_spec = [
        ("1. Battery State of Charge", "%", py_soc_pct, sam_soc_pct),
        ("2. Battery Cell Temperature", "°C", py_temp_c, sam_temp_c),
        ("3. Battery AC Power (+Dis/-Chg)", "kW", py_batt_ac_kw, sam_batt_ac_kw),
        ("4. Grid Import Power", "kW", py_grid_imp_kw, sam_grid_imp_kw),
        ("5. Grid Export Power", "kW", py_grid_exp_kw, sam_grid_exp_kw),
        ("6. Unmet Critical Load", "kWh", py_crit_unmet_kwh, sam_crit_unmet_kwh),
    ]

    rows = []
    for name, unit, y_py, y_sam in metrics_spec:
        stats = _compute_stats(y_py, y_sam)
        rows.append({"Parameter": name, "Unit": unit, **stats})

    summary_df = pd.DataFrame(rows)

    print("=" * 74)
    print(f"       NREL SAM vs. PYTHON ECM VALIDATION REPORT ({min_len} TIMESTEPS)")
    print("=" * 74)
    print(summary_df.to_string(index=False))
    print("-" * 74)
    print(f"Total Annual Unmet Critical Load -> Python: {py_crit_unmet_kwh.sum():.3f} kWh | SAM: {sam_crit_unmet_kwh.sum():.3f} kWh")
    print("=" * 74)

    return summary_df, aligned_df


def calculate_and_plot_pv_metrics(ac_power_final_kw, realized_dc_capacity_kw, total_load_demand_kw=None, output_prefix="PV_System"):
    """
    Calculates operational and performance metrics for the PV system across any timestep
    (15-min, 30-min, or 60-min) and exports an hourly performance heatmap.
    """
    if not isinstance(ac_power_final_kw.index, pd.DatetimeIndex):
        raise TypeError("The AC power Series index must be a pandas DatetimeIndex.")

    dt_hours = float(ac_power_final_kw.index.to_series().diff().dropna().dt.total_seconds().median() / 3600.0)

    min_output_kw = float(ac_power_final_kw.min())
    max_output_kw = float(ac_power_final_kw.max())
    hours_of_operation = float((ac_power_final_kw > 0.01).sum() * dt_hours)

    rated_capacity_kw = realized_dc_capacity_kw
    mean_output_kw = float(ac_power_final_kw.mean())
    total_production_kwh_yr = float((ac_power_final_kw * dt_hours).sum())

    unique_days = len(np.unique(ac_power_final_kw.index.date))
    mean_output_kwh_d = total_production_kwh_yr / unique_days if unique_days > 0 else 0.0

    total_hours = len(ac_power_final_kw) * dt_hours
    potential_energy_kwh = rated_capacity_kw * total_hours
    capacity_factor_pct = (total_production_kwh_yr / potential_energy_kwh) * 100 if potential_energy_kwh > 0 else 0.0

    pv_penetration_pct = 0.0
    if total_load_demand_kw is not None:
        if isinstance(total_load_demand_kw, pd.Series):
            pv_penetration_pct = (max_output_kw / total_load_demand_kw.max()) * 100
        else:
            pv_penetration_pct = (max_output_kw / total_load_demand_kw) * 100

    print("==================================================")
    print("           PV PLANT OPERATIONAL METRICS           ")
    print("==================================================")
    print(f"Minimum output:         {min_output_kw:.2f} kW")
    print(f"Maximum output:         {max_output_kw:.2f} kW")
    if total_load_demand_kw is not None:
        print(f"PV penetration:         {pv_penetration_pct:.2f} %")
    else:
        print("PV penetration:         N/A (No load demand provided)")
    print(f"Hours of operation:     {hours_of_operation:.1f} hrs/yr")
    print("--------------------------------------------------")
    print(f"Rated capacity (DC):    {rated_capacity_kw:.2f} kW")
    print(f"Mean output (kW):       {mean_output_kw:.2f} kW")
    print(f"Mean output (kWh/d):    {mean_output_kwh_d:.2f} kWh/d")
    print(f"Capacity factor:        {capacity_factor_pct:.2f} %")
    print(f"Total production:       {total_production_kwh_yr:.2f} kWh/yr")
    print("==================================================")

    heatmap_df = pd.DataFrame({
        'Power_kW': ac_power_final_kw.values,
        'Hour': ac_power_final_kw.index.hour,
        'Day_of_Year': ac_power_final_kw.index.dayofyear
    })

    pivot_table = heatmap_df.pivot_table(values='Power_kW', index='Hour', columns='Day_of_Year', aggfunc='mean')

    plt.figure(figsize=(14, 7))
    sns.heatmap(
        pivot_table,
        cmap='viridis',
        cbar_kws={'label': 'Power Output (kW)'},
        rasterized=True
    )

    plt.title("Yearly PV Power Output Profile (kW Matrix)", fontsize=14, fontweight='bold')
    plt.xlabel("Timeline Day of Year (1 - 365)", fontsize=12)
    plt.ylabel("Hour of Day (0 - 23)", fontsize=12)
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_generation_heatmap.png", dpi=300)
    plt.close()

    # return {
    #     "min_output_kw": min_output_kw,
    #     "max_output_kw": max_output_kw,
    #     "hours_of_operation": hours_of_operation,
    #     "mean_output_kw": mean_output_kw,
    #     "mean_output_kwh_d": mean_output_kwh_d,
    #     "capacity_factor_pct": capacity_factor_pct,
    #     "total_production_kwh_yr": total_production_kwh_yr,
    #     "pv_penetration_pct": pv_penetration_pct if total_load_demand_kw else None
    # }

    return {
        "min_output_kw": min_output_kw,
        "max_output_kw": max_output_kw,
        "hours_of_operation": hours_of_operation,
        "mean_output_kw": mean_output_kw,
        "mean_output_kwh_d": mean_output_kwh_d,
        "capacity_factor_pct": capacity_factor_pct,
        "total_production_kwh_yr": total_production_kwh_yr,
        "pv_penetration_pct": pv_penetration_pct if total_load_demand_kw is not None else None,
}




def validate_pv_against_sam(
    ac_power_final_kw: pd.Series,
    sam_csv_path: str,
    dt_hours: Optional[float] = None,
    fig_save_path: Optional[str] = None,
    table_save_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validates simulated pvlib AC generation ('ac_power_final_kw') against NREL SAM
    ('Power produced without the battery or curtailment | (kW)') in 'sam_timeseries_results.csv'.
    Clips SAM's negative nighttime inverter tare losses (< 0 kW) to 0.0 kW to match pvlib.

    Parameters:
        ac_power_final_kw (pd.Series): Simulated net AC PV power series (kW).
        sam_csv_path (str): Path to 'sam_timeseries_results.csv'.
        dt_hours (float, optional): Timestep in hours (inferred from index if None).
        fig_save_path (str, optional): File path to save the 7-day validation plot (.png).
        table_save_path (str, optional): File path to save the validation metrics (.csv).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            - summary_df: Validation metrics table (R2, RMSE, MAE, MBE, Annual Energy Delta).
            - aligned_df: Step-by-step SAM vs. pvlib comparison DataFrame.
    """
    csv_path = Path(sam_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"SAM validation file not found at '{csv_path}'.")

    # Automatically handle comma- or tab-delimited SAM exports
    df_sam = pd.read_csv(csv_path, sep=None, engine="python")
    df_sam.columns = df_sam.columns.str.strip()

    # Locate the exact PV generation column
    target_prefix = "Power produced without the battery or curtailment"
    matches = [c for c in df_sam.columns if c.lower().startswith(target_prefix.lower())]
    if not matches:
        raise KeyError(
            f"Column starting with '{target_prefix}' not found in '{csv_path}'. "
            f"Available columns: {list(df_sam.columns)}"
        )
    sam_pv_col = matches[0]

    # Infer timestep in hours if not supplied
    if dt_hours is None:
        if isinstance(ac_power_final_kw.index, pd.DatetimeIndex) and len(ac_power_final_kw) > 1:
            diffs = ac_power_final_kw.index.to_series().diff().dropna().dt.total_seconds() / 3600.0
            dt_hours = float(diffs.median()) if not diffs.empty and diffs.median() > 0 else 0.25
        else:
            dt_hours = 0.25

    # Align series lengths
    min_len = min(len(df_sam), len(ac_power_final_kw))
    if len(df_sam) != len(ac_power_final_kw):
        print(
            f"[!] Warning: Row count mismatch (SAM: {len(df_sam)}, pvlib: {len(ac_power_final_kw)}). "
            f"Truncating to {min_len} steps."
        )

    time_index = ac_power_final_kw.index[:min_len]
    if isinstance(time_index, pd.DatetimeIndex) and time_index.tz is not None:
        time_index = time_index.tz_localize(None)

    # Clip SAM nighttime inverter tare consumption (< 0 kW) to 0.0 kW to match pvlib
    sam_vals = np.clip(df_sam[sam_pv_col].iloc[:min_len].to_numpy(dtype=np.float64), 0.0, None)
    pvlib_vals = ac_power_final_kw.iloc[:min_len].to_numpy(dtype=np.float64)

    # Compute error and energy metrics
    errors = pvlib_vals - sam_vals
    r2 = float(r2_score(sam_vals, pvlib_vals))
    rmse = float(np.sqrt(mean_squared_error(sam_vals, pvlib_vals)))
    mae = float(np.mean(np.abs(errors)))
    mbe = float(np.mean(errors))

    sam_annual_kwh = float(np.sum(sam_vals) * dt_hours)
    pvlib_annual_kwh = float(np.sum(pvlib_vals) * dt_hours)
    energy_diff_pct = ((pvlib_annual_kwh - sam_annual_kwh) / sam_annual_kwh * 100.0) if sam_annual_kwh > 0 else 0.0

    summary_df = pd.DataFrame([
        {"Metric": "Coefficient of Determination (R2)", "Value": round(r2, 4), "Unit": "-"},
        {"Metric": "Root Mean Squared Error (RMSE)", "Value": round(rmse, 4), "Unit": "kW"},
        {"Metric": "Mean Absolute Error (MAE)", "Value": round(mae, 4), "Unit": "kW"},
        {"Metric": "Mean Bias Error (MBE: pvlib - SAM)", "Value": round(mbe, 4), "Unit": "kW"},
        {"Metric": "Annual PV Yield (NREL SAM)", "Value": round(sam_annual_kwh, 2), "Unit": "kWh/yr"},
        {"Metric": "Annual PV Yield (pvlib)", "Value": round(pvlib_annual_kwh, 2), "Unit": "kWh/yr"},
        {"Metric": "Annual Yield Difference", "Value": round(energy_diff_pct, 2), "Unit": "%"},
    ])

    aligned_df = pd.DataFrame(
        {
            "sam_pv_ac_kw": sam_vals,
            "pvlib_pv_ac_kw": pvlib_vals,
            "pv_error_kw": errors,
        },
        index=time_index,
    )

    if table_save_path:
        summary_df.to_csv(table_save_path, index=False)

    # Plot first 7 days (168 hours / dt_hours = 672 steps @ 15-min)
    steps_per_week = min(min_len, int(round(168.0 / dt_hours)))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(aligned_df.index[:steps_per_week], aligned_df["sam_pv_ac_kw"].iloc[:steps_per_week], color="darkorange", lw=1.6, label="NREL SAM AC Power")
    ax.plot(aligned_df.index[:steps_per_week], aligned_df["pvlib_pv_ac_kw"].iloc[:steps_per_week], color="royalblue", ls="--", lw=1.4, label="pvlib AC Power")
    ax.set_title(f"PV AC Generation Cross-Validation (First 7 Days) | R² = {r2:.4f}, RMSE = {rmse:.2f} kW")
    ax.set_ylabel("AC Power (kW)")
    if isinstance(aligned_df.index, pd.DatetimeIndex):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    plt.tight_layout()

    if fig_save_path:
        plt.savefig(fig_save_path, dpi=300)
    plt.show()

    return summary_df, aligned_df

