from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def scale_battery_electrical_thermal_params(
    bess_kwh: float,
    initial_soc: float = 0.95,
    initial_temp_c: float = 25.0,
) -> Dict[str, float]:
    """
    Scales LFP pack internal resistance, thermal capacitance, and enclosure heat-loss
    coefficient proportionally from the 61.44 kWh reference pack module (614.4 V nominal).
    """
    ref_kwh = 61.44
    scale = max(0.25, bess_kwh / ref_kwh)
    return {
        "nominal_capacity_kwh": float(bess_kwh),
        "nominal_voltage_v": 614.4,
        "initial_soc": float(initial_soc),
        "initial_soh": 1.00,
        "initial_temp_c": float(initial_temp_c),
        "r_internal_nom_ohm": 0.002 / scale,
        "thermal_capacitance_j_k": 1316571.0 * scale,
        "thermal_loss_coefficient_w_k": 33.795 * (scale ** 0.67),
        "hvac_cop": 3.0,
    }


@dataclass
class FinancialAssumptions:
    """Consolidated South African ZAR financial and tariff assumptions for 20-year lifecycle analysis."""

    project_lifetime_years: int = 20
    discount_rate: float = 0.105               # 10.5% nominal WACC / discount rate (ZAR)
    general_inflation_rate: float = 0.055      # 5.5% CPI inflation for O&M and replacement costs
    electricity_escalation_rate: float = 0.095 # 9.5% annual NERSA / municipal tariff escalation
    export_escalation_rate: float = 0.065      # 6.5% annual SSEG feed-in escalation
    corporate_tax_rate: float = 0.27           # 27% SA corporate income tax
    include_section_12b_tax_allowance: bool = False  # Optional SA Section 12B accelerated depreciation

    # --- CAPEX Unit Cost Benchmarks (ZAR, excl. VAT) ---
    pv_module_and_bos_zar_per_kwp: float = 10500.0   # Modules, mounting structure, DC cabling, combiner boxes
    pv_inverter_zar_per_kw: float = 2800.0           # String solar inverter
    bess_pack_zar_per_kwh: float = 5800.0            # LiFePO4 battery racks, BMS, thermal enclosure
    bess_inverter_zar_per_kw: float = 3600.0         # Bidirectional grid-forming PCS & automatic transfer switch
    installation_engineering_pct: float = 0.12       # 12% EPC installation, grid-code compliance (NRS 097), commissioning
    contingency_pct: float = 0.05                    # 5% project contingency
    expansion_readiness_capex_zar: float = 35000.0   # Oversized AC busbar, switchgear & conduit for +15% future expansion

    # --- Annual OPEX & Mid-Life Replacement Assumptions ---
    pv_om_pct_of_capex: float = 0.012                # 1.2% of PV CAPEX/year
    bess_om_pct_of_capex: float = 0.015              # 1.5% of BESS CAPEX/year
    insurance_pct_of_capex: float = 0.004            # 0.4% of total CAPEX/year
    pv_inverter_replacement_year: int = 12
    pv_inverter_replacement_cost_pct: float = 0.85   # 85% of initial inverter cost (in real terms)
    bess_augmentation_year: int = 12                 # Mid-life cell augmentation / PCS refurbishment
    bess_augmentation_cost_pct: float = 0.45         # 45% of initial BESS pack cost (in real terms)

    # --- City of Cape Town Large Power User LV ToU Fixed & Demand Charges (2026/27 ZAR) ---
    monthly_service_charge_zar: float = 2450.0       # Fixed monthly network/service charge (ZAR/month)
    monthly_demand_charge_zar_per_kva: float = 115.0 # Maximum demand charge (ZAR/kVA/month)
    assumed_power_factor: float = 0.95               # Facility power factor to convert peak kW to kVA

    # --- Annual Degradation Rates for Multi-Year Cash Flow Projection ---
    annual_pv_degradation: float = 0.005             # 0.5%/year module output degradation
    annual_bess_capacity_fade: float = 0.018         # 1.8%/year effective storage yield fade prior to augmentation


class TechnoEconomicModel:
    """
    Evaluates CAPEX, OPEX, annual bill savings, lifecycle cash flows, NPV, IRR, simple/discounted
    payback, and incremental BESS financial viability across Grid-Only, PV-Only, and PV + BESS.
    """

    def __init__(
        self,
        pv_capacity_kwp: float,
        pv_inverter_kw: float,
        bess_capacity_kwh: float,
        bess_inverter_kw: float,
        assumptions: Optional[FinancialAssumptions] = None,
    ):
        self.pv_kwp = float(pv_capacity_kwp)
        self.pv_inv_kw = float(pv_inverter_kw)
        self.bess_kwh = float(bess_capacity_kwh)
        self.bess_inv_kw = float(bess_inverter_kw)
        self.cfg = assumptions if assumptions is not None else FinancialAssumptions()

    def compute_capex_breakdown(self) -> pd.DataFrame:
        """Calculates detailed CAPEX components for PV-Only, PV + BESS, and Incremental BESS."""
        pv_arrays_bos = self.pv_kwp * self.cfg.pv_module_and_bos_zar_per_kwp
        pv_inverters = self.pv_inv_kw * self.cfg.pv_inverter_zar_per_kw
        pv_subtotal = pv_arrays_bos + pv_inverters
        pv_epc = pv_subtotal * self.cfg.installation_engineering_pct
        pv_contingency = (pv_subtotal + pv_epc) * self.cfg.contingency_pct
        pv_expansion = self.cfg.expansion_readiness_capex_zar * 0.5 if self.pv_kwp > 0 else 0.0
        total_pv_only_capex = pv_subtotal + pv_epc + pv_contingency + pv_expansion

        bess_packs = self.bess_kwh * self.cfg.bess_pack_zar_per_kwh
        bess_pcs = self.bess_inv_kw * self.cfg.bess_inverter_zar_per_kw
        bess_subtotal = bess_packs + bess_pcs
        bess_epc = bess_subtotal * self.cfg.installation_engineering_pct
        bess_contingency = (bess_subtotal + bess_epc) * self.cfg.contingency_pct
        bess_expansion = self.cfg.expansion_readiness_capex_zar * 0.5 if self.bess_kwh > 0 else 0.0
        incremental_bess_capex = bess_subtotal + bess_epc + bess_contingency + bess_expansion

        total_pv_bess_capex = total_pv_only_capex + incremental_bess_capex

        records = [
            {"Cost Component": "PV Modules, Mounting & DC BOS", "PV-Only (ZAR)": pv_arrays_bos, "PV + BESS (ZAR)": pv_arrays_bos, "Incremental BESS (ZAR)": 0.0},
            {"Cost Component": "PV String Inverter(s)", "PV-Only (ZAR)": pv_inverters, "PV + BESS (ZAR)": pv_inverters, "Incremental BESS (ZAR)": 0.0},
            {"Cost Component": "LiFePO4 Battery Packs & Thermal Enclosure", "PV-Only (ZAR)": 0.0, "PV + BESS (ZAR)": bess_packs, "Incremental BESS (ZAR)": bess_packs},
            {"Cost Component": "Bidirectional Grid-Forming PCS & ATS", "PV-Only (ZAR)": 0.0, "PV + BESS (ZAR)": bess_pcs, "Incremental BESS (ZAR)": bess_pcs},
            {"Cost Component": "EPC Installation, NRS 097 & Commissioning", "PV-Only (ZAR)": pv_epc, "PV + BESS (ZAR)": pv_epc + bess_epc, "Incremental BESS (ZAR)": bess_epc},
            {"Cost Component": "Future Expansion Readiness (+15% Allowance)", "PV-Only (ZAR)": pv_expansion, "PV + BESS (ZAR)": pv_expansion + bess_expansion, "Incremental BESS (ZAR)": bess_expansion},
            {"Cost Component": "Engineering Contingency", "PV-Only (ZAR)": pv_contingency, "PV + BESS (ZAR)": pv_contingency + bess_contingency, "Incremental BESS (ZAR)": bess_contingency},
            {"Cost Component": "TOTAL INITIAL CAPEX (excl. VAT)", "PV-Only (ZAR)": total_pv_only_capex, "PV + BESS (ZAR)": total_pv_bess_capex, "Incremental BESS (ZAR)": incremental_bess_capex},
        ]
        return pd.DataFrame(records).set_index("Cost Component")

    def compute_annual_opex_year1(self, capex_df: pd.DataFrame) -> Dict[str, float]:
        """Calculates Year 1 routine O&M and insurance costs for PV-Only and PV + BESS."""
        pv_capex = capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "PV-Only (ZAR)"]
        bess_inc_capex = capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "Incremental BESS (ZAR)"]

        opex_pv_only = (pv_capex * self.cfg.pv_om_pct_of_capex) + (pv_capex * self.cfg.insurance_pct_of_capex)
        opex_bess_inc = (bess_inc_capex * self.cfg.bess_om_pct_of_capex) + (bess_inc_capex * self.cfg.insurance_pct_of_capex)
        opex_pv_bess = opex_pv_only + opex_bess_inc

        return {
            "Grid-Only": 0.0,
            "PV-Only": opex_pv_only,
            "PV + BESS": opex_pv_bess,
            "Incremental BESS": opex_bess_inc,
        }

    def decompose_year1_electricity_bill(self, sim_df: pd.DataFrame, dt_hours: float = 0.25) -> Dict[str, float]:
        """Decomposes Year 1 utility electricity charges into energy, demand, fixed, and export components."""
        energy_import_zar = float(sim_df["cost_import_zar"].sum())
        export_credit_zar = float(sim_df["revenue_export_zar"].sum())

        monthly_peak_kw = sim_df["p_grid_import_kw"].resample("ME").max()
        monthly_peak_kva = monthly_peak_kw / self.cfg.assumed_power_factor
        annual_demand_charge_zar = float((monthly_peak_kva * self.cfg.monthly_demand_charge_zar_per_kva).sum())
        annual_fixed_charge_zar = 12.0 * self.cfg.monthly_service_charge_zar

        total_annual_bill_zar = (
            energy_import_zar
            + annual_demand_charge_zar
            + annual_fixed_charge_zar
            - export_credit_zar
        )

        return {
            "Energy Import Cost (ZAR)": energy_import_zar,
            "Monthly Demand Charges (ZAR)": annual_demand_charge_zar,
            "Fixed Service Charges (ZAR)": annual_fixed_charge_zar,
            "SSEG Export Revenue (ZAR)": export_credit_zar,
            "Net Annual Utility Bill (ZAR)": total_annual_bill_zar,
            "Annual Grid Import (kWh)": float((sim_df["p_grid_import_kw"] * dt_hours).sum()),
            "Annual PV Generation (kWh)": float((sim_df["p_solar_ac"] * dt_hours).sum()),
            "Peak Annual Grid Demand (kW)": float(sim_df["p_grid_import_kw"].max()),
        }

    @staticmethod
    def _compute_irr(cash_flows: np.ndarray) -> float:
        """Computes Internal Rate of Return (IRR) via robust bisection."""
        if np.all(cash_flows >= 0) or np.all(cash_flows <= 0):
            return np.nan
        low, high = -0.90, 5.0
        t = np.arange(len(cash_flows), dtype=np.float64)

        def npv_at(rate: float) -> float:
            return float(np.sum(cash_flows / ((1.0 + rate) ** t)))

        f_low, f_high = npv_at(low), npv_at(high)
        if f_low * f_high > 0:
            return np.nan

        for _ in range(120):
            mid = 0.5 * (low + high)
            f_mid = npv_at(mid)
            if abs(f_mid) < 1e-7:
                return mid
            if f_low * f_mid < 0:
                high = mid
            else:
                low = mid
                f_low = f_mid
        return 0.5 * (low + high)

    def build_cash_flow_schedule(
        self,
        bill_grid: Dict[str, float],
        bill_scenario: Dict[str, float],
        initial_capex_zar: float,
        year1_opex_zar: float,
        has_pv: bool,
        has_bess: bool,
        baseline_capex_zar: float = 0.0,
        baseline_opex_zar: float = 0.0,
    ) -> pd.DataFrame:
        """Generates a 20-year cash flow table comparing a candidate configuration against a baseline."""
        rows = []
        net_capex_t0 = initial_capex_zar - baseline_capex_zar
        net_opex_y1 = year1_opex_zar - baseline_opex_zar

        base_import_savings = bill_grid["Energy Import Cost (ZAR)"] - bill_scenario["Energy Import Cost (ZAR)"]
        base_demand_savings = bill_grid["Monthly Demand Charges (ZAR)"] - bill_scenario["Monthly Demand Charges (ZAR)"]
        base_export_delta = bill_scenario["SSEG Export Revenue (ZAR)"] - bill_grid["SSEG Export Revenue (ZAR)"]

        cumulative_cf = -net_capex_t0
        cumulative_disc_cf = -net_capex_t0

        rows.append({
            "Year": 0,
            "Energy & Demand Savings (ZAR)": 0.0,
            "Export Revenue Delta (ZAR)": 0.0,
            "O&M & Insurance (ZAR)": 0.0,
            "Equipment Replacement (ZAR)": 0.0,
            "Tax / Sec 12B Impact (ZAR)": 0.0,
            "Net Cash Flow (ZAR)": -net_capex_t0,
            "Discounted Cash Flow (ZAR)": -net_capex_t0,
            "Cumulative Cash Flow (ZAR)": cumulative_cf,
            "Cumulative Discounted CF (ZAR)": cumulative_disc_cf,
        })

        for y in range(1, self.cfg.project_lifetime_years + 1):
            pv_deg_factor = (1.0 - self.cfg.annual_pv_degradation) ** (y - 1) if has_pv else 1.0
            bess_deg_factor = (
                (1.0 - self.cfg.annual_bess_capacity_fade) ** ((y - 1) % self.cfg.bess_augmentation_year)
                if has_bess
                else 1.0
            )
            combined_yield_factor = (
                0.5 * (pv_deg_factor + bess_deg_factor)
                if (has_pv and has_bess)
                else (pv_deg_factor if has_pv else bess_deg_factor)
            )

            elec_esc = (1.0 + self.cfg.electricity_escalation_rate) ** (y - 1)
            exp_esc = (1.0 + self.cfg.export_escalation_rate) ** (y - 1)
            cpi_esc = (1.0 + self.cfg.general_inflation_rate) ** (y - 1)

            gross_savings = (base_import_savings + base_demand_savings) * elec_esc * combined_yield_factor
            export_rev = base_export_delta * exp_esc * pv_deg_factor
            opex_cost = net_opex_y1 * cpi_esc

            replacement_cost = 0.0
            if has_pv and y == self.cfg.pv_inverter_replacement_year:
                replacement_cost += (
                    self.pv_inv_kw * self.cfg.pv_inverter_zar_per_kw * self.cfg.pv_inverter_replacement_cost_pct
                ) * cpi_esc
            if has_bess and y == self.cfg.bess_augmentation_year:
                replacement_cost += (
                    self.bess_kwh * self.cfg.bess_pack_zar_per_kwh * self.cfg.bess_augmentation_cost_pct
                ) * cpi_esc

            ebitda_cf = gross_savings + export_rev - opex_cost - replacement_cost

            tax_impact = 0.0
            if self.cfg.include_section_12b_tax_allowance and y == 1 and net_capex_t0 > 0:
                tax_impact = net_capex_t0 * self.cfg.corporate_tax_rate

            net_cf = ebitda_cf + tax_impact
            disc_factor = (1.0 + self.cfg.discount_rate) ** y
            disc_cf = net_cf / disc_factor

            cumulative_cf += net_cf
            cumulative_disc_cf += disc_cf

            rows.append({
                "Year": y,
                "Energy & Demand Savings (ZAR)": gross_savings,
                "Export Revenue Delta (ZAR)": export_rev,
                "O&M & Insurance (ZAR)": -opex_cost,
                "Equipment Replacement (ZAR)": -replacement_cost,
                "Tax / Sec 12B Impact (ZAR)": tax_impact,
                "Net Cash Flow (ZAR)": net_cf,
                "Discounted Cash Flow (ZAR)": disc_cf,
                "Cumulative Cash Flow (ZAR)": cumulative_cf,
                "Cumulative Discounted CF (ZAR)": cumulative_disc_cf,
            })

        return pd.DataFrame(rows).set_index("Year")

    @staticmethod
    def _calculate_payback(cum_series: pd.Series) -> float:
        """Interpolates fractional payback period (in years) from a cumulative cash flow series."""
        if cum_series.iloc[0] >= 0:
            return 0.0
        positive_years = cum_series[cum_series >= 0]
        if positive_years.empty:
            return np.nan
        first_pos_yr = int(positive_years.index[0])
        prev_yr = first_pos_yr - 1
        prev_val = float(cum_series.loc[prev_yr])
        curr_val = float(cum_series.loc[first_pos_yr])
        denom = curr_val - prev_val
        return prev_yr + (abs(prev_val) / denom if denom > 0 else 0.0)

    def summarize_financial_metrics(
        self,
        cf_df: pd.DataFrame,
        bill_grid: Dict[str, float],
        bill_scenario: Dict[str, float],
        initial_capex_zar: float,
        year1_opex_zar: float,
    ) -> Dict[str, float]:
        """Extracts NPV, IRR, Simple/Discounted Payback, Year-1 Bill Reduction, and Lifecycle Cost."""
        npv_zar = float(cf_df["Discounted Cash Flow (ZAR)"].sum())
        irr_pct = self._compute_irr(cf_df["Net Cash Flow (ZAR)"].to_numpy()) * 100.0
        simple_payback_yrs = self._calculate_payback(cf_df["Cumulative Cash Flow (ZAR)"])
        discounted_payback_yrs = self._calculate_payback(cf_df["Cumulative Discounted CF (ZAR)"])

        y1_bill_savings = bill_grid["Net Annual Utility Bill (ZAR)"] - bill_scenario["Net Annual Utility Bill (ZAR)"]
        y1_bill_reduction_pct = (
            (y1_bill_savings / bill_grid["Net Annual Utility Bill (ZAR)"]) * 100.0
            if bill_grid["Net Annual Utility Bill (ZAR)"] > 0
            else 0.0
        )

        pv_utility_bills = 0.0
        pv_opex_and_rep = 0.0
        for y in range(1, self.cfg.project_lifetime_years + 1):
            disc = (1.0 + self.cfg.discount_rate) ** y
            esc_bill = bill_scenario["Net Annual Utility Bill (ZAR)"] * (
                (1.0 + self.cfg.electricity_escalation_rate) ** (y - 1)
            )
            pv_utility_bills += esc_bill / disc
            pv_opex_and_rep += (
                abs(cf_df.loc[y, "O&M & Insurance (ZAR)"] + cf_df.loc[y, "Equipment Replacement (ZAR)"]) / disc
            )

        total_lifecycle_cost_zar = initial_capex_zar + pv_opex_and_rep + pv_utility_bills

        return {
            "Initial CAPEX (ZAR)": initial_capex_zar,
            "Year 1 O&M & Insurance (ZAR)": year1_opex_zar,
            "Year 1 Utility Bill (ZAR)": bill_scenario["Net Annual Utility Bill (ZAR)"],
            "Year 1 Electricity Savings (ZAR)": y1_bill_savings,
            "Year 1 Bill Reduction (%)": y1_bill_reduction_pct,
            "20-Year Lifecycle Cost (ZAR)": total_lifecycle_cost_zar,
            "Net Present Value - NPV (ZAR)": npv_zar,
            "Internal Rate of Return - IRR (%)": irr_pct,
            "Simple Payback Period (Years)": simple_payback_yrs,
            "Discounted Payback Period (Years)": discounted_payback_yrs,
        }

    def run_full_techno_economic_analysis(
        self,
        df_grid_only: pd.DataFrame,
        df_pv_only: pd.DataFrame,
        df_pv_bess: pd.DataFrame,
        dt_hours: float = 0.25,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame]:
        """Executes complete financial comparison across Grid-Only, PV-Only, PV + BESS, and Incremental BESS."""
        capex_df = self.compute_capex_breakdown()
        opex_y1 = self.compute_annual_opex_year1(capex_df)

        bill_grid = self.decompose_year1_electricity_bill(df_grid_only, dt_hours)
        bill_pv = self.decompose_year1_electricity_bill(df_pv_only, dt_hours)
        bill_bess = self.decompose_year1_electricity_bill(df_pv_bess, dt_hours)

        capex_pv = capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "PV-Only (ZAR)"]
        capex_bess_total = capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "PV + BESS (ZAR)"]
        capex_bess_inc = capex_df.loc["TOTAL INITIAL CAPEX (excl. VAT)", "Incremental BESS (ZAR)"]

        cf_pv_vs_grid = self.build_cash_flow_schedule(
            bill_grid, bill_pv, capex_pv, opex_y1["PV-Only"], has_pv=True, has_bess=False
        )
        cf_bess_vs_grid = self.build_cash_flow_schedule(
            bill_grid, bill_bess, capex_bess_total, opex_y1["PV + BESS"], has_pv=True, has_bess=True
        )
        cf_bess_incremental = self.build_cash_flow_schedule(
            bill_grid=bill_pv,
            bill_scenario=bill_bess,
            initial_capex_zar=capex_bess_total,
            year1_opex_zar=opex_y1["PV + BESS"],
            has_pv=False,
            has_bess=True,
            baseline_capex_zar=capex_pv,
            baseline_opex_zar=opex_y1["PV-Only"],
        )

        metrics_grid = {
            "Initial CAPEX (ZAR)": 0.0,
            "Year 1 O&M & Insurance (ZAR)": 0.0,
            "Year 1 Utility Bill (ZAR)": bill_grid["Net Annual Utility Bill (ZAR)"],
            "Year 1 Electricity Savings (ZAR)": 0.0,
            "Year 1 Bill Reduction (%)": 0.0,
            "20-Year Lifecycle Cost (ZAR)": self.summarize_financial_metrics(
                cf_pv_vs_grid * 0.0, bill_grid, bill_grid, 0.0, 0.0
            )["20-Year Lifecycle Cost (ZAR)"],
            "Net Present Value - NPV (ZAR)": 0.0,
            "Internal Rate of Return - IRR (%)": np.nan,
            "Simple Payback Period (Years)": np.nan,
            "Discounted Payback Period (Years)": np.nan,
        }
        metrics_pv = self.summarize_financial_metrics(cf_pv_vs_grid, bill_grid, bill_pv, capex_pv, opex_y1["PV-Only"])
        metrics_bess = self.summarize_financial_metrics(
            cf_bess_vs_grid, bill_grid, bill_bess, capex_bess_total, opex_y1["PV + BESS"]
        )
        metrics_inc = self.summarize_financial_metrics(
            cf_bess_incremental, bill_pv, bill_bess, capex_bess_inc, opex_y1["Incremental BESS"]
        )

        financial_summary_df = pd.DataFrame({
            "Grid-Only": metrics_grid,
            "PV-Only": metrics_pv,
            "PV + BESS": metrics_bess,
            "Incremental BESS (vs PV-Only)": metrics_inc,
        })

        unmet_crit_bess = float(df_pv_bess["unmet_critical_load_kwh"].sum())
        peak_red_pct = (
            (bill_grid["Peak Annual Grid Demand (kW)"] - bill_bess["Peak Annual Grid Demand (kW)"])
            / bill_grid["Peak Annual Grid Demand (kW)"]
            * 100.0
        )

        kpi_checks = pd.DataFrame([
            {
                "KPI": "Annual Electricity Cost Reduction (>= 25%)",
                "Achieved (PV + BESS)": f"{metrics_bess['Year 1 Bill Reduction (%)']:.1f}%",
                "Target": ">= 25.0%",
                "Status": "PASS" if metrics_bess["Year 1 Bill Reduction (%)"] >= 25.0 else "FAIL",
            },
            {
                "KPI": "Simple Project Payback (<= 8 Years)",
                "Achieved (PV + BESS)": f"{metrics_bess['Simple Payback Period (Years)']:.2f} yrs",
                "Target": "<= 8.00 yrs",
                "Status": "PASS" if metrics_bess["Simple Payback Period (Years)"] <= 8.0 else "FAIL",
            },
            {
                "KPI": "Net Present Value (NPV > 0)",
                "Achieved (PV + BESS)": f"R {metrics_bess['Net Present Value - NPV (ZAR)']:,.0f}",
                "Target": "> R 0",
                "Status": "PASS" if metrics_bess["Net Present Value - NPV (ZAR)"] > 0 else "FAIL",
            },
            {
                "KPI": "IRR > Discount Rate (10.5%)",
                "Achieved (PV + BESS)": f"{metrics_bess['Internal Rate of Return - IRR (%)']:.2f}%",
                "Target": f"> {self.cfg.discount_rate * 100:.1f}%",
                "Status": "PASS" if metrics_bess["Internal Rate of Return - IRR (%)"] > (self.cfg.discount_rate * 100.0) else "FAIL",
            },
            {
                "KPI": "Incremental BESS Lifecycle Return (NPV > 0)",
                "Achieved (PV + BESS)": f"R {metrics_inc['Net Present Value - NPV (ZAR)']:,.0f}",
                "Target": "> R 0",
                "Status": "PASS" if metrics_inc["Net Present Value - NPV (ZAR)"] > 0 else "FAIL",
            },
            {
                "KPI": "Peak Demand Reduction (10-20%)",
                "Achieved (PV + BESS)": f"{peak_red_pct:.1f}%",
                "Target": "10.0% - 20.0%",
                "Status": "PASS" if peak_red_pct >= 10.0 else "REVIEW",
            },
            {
                "KPI": "Critical-Load Backup Coverage (100%)",
                "Achieved (PV + BESS)": f"{unmet_crit_bess:.2f} kWh unmet",
                "Target": "0.00 kWh unmet",
                "Status": "PASS" if unmet_crit_bess <= 1e-3 else "FAIL",
            },
        ]).set_index("KPI")

        cash_flows = {
            "pv_only": cf_pv_vs_grid,
            "pv_bess": cf_bess_vs_grid,
            "incremental_bess": cf_bess_incremental,
        }

        return capex_df, financial_summary_df, cash_flows, kpi_checks