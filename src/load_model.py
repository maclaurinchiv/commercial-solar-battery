import os
import json
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format='[%(asctime)s - %(levelname)s] %(message)s')
logger = logging.getLogger("ColdChainModel")


# =====================================================================
# 1. STRUCTURAL DATA TYPE DEFINITIONS
# =====================================================================

@dataclass(frozen=True)
class ScheduleWindow:
    active_windows: List[Tuple[float, float]]
    base_duty_factor: float

    def is_active(self, hour: float) -> bool:
        for start, end in self.active_windows:
            if start <= end:
                if start <= hour < end:
                    return True
            else:
                if hour >= start or hour < end:
                    return True
        return False


@dataclass(frozen=True)
class EquipmentSpecs:
    equipment_id: str
    equipment_type: str
    reporting_category: str
    quantity: int
    unit_kw: float
    load_priority: str
    priority_basis: str
    weekday_sched: ScheduleWindow
    sat_sched: ScheduleWindow
    sun_sched: ScheduleWindow

    @property
    def total_connected_load(self) -> float:
        return self.quantity * self.unit_kw

    def get_schedule_for_timestamp(self, ts: pd.Timestamp) -> ScheduleWindow:
        day_idx = ts.dayofweek
        if day_idx < 5:
            return self.weekday_sched
        elif day_idx == 5:
            return self.sat_sched
        else:
            return self.sun_sched


# =====================================================================
# 2. METEOROLOGICAL DATA INGESTION ENGINE
# =====================================================================

class WeatherIngestionEngine:
    @staticmethod
    def load_and_align_weather(file_path: str, target_index: pd.DatetimeIndex) -> pd.Series:
        logger.info(f"Ingesting weather file structure from: {file_path}")
        if not os.path.exists(file_path):
            logger.warning(f"Weather data file '{file_path}' not found. Using fallback standard profile.")
            return pd.Series(22.0 + 8.0 * np.sin(2 * np.pi * target_index.hour / 24.0), index=target_index)

        raw_weather = pd.read_csv(file_path, skiprows=2)

        required_cols = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'Temperature']
        for col in required_cols:
            if col not in raw_weather.columns:
                raise KeyError(f"Weather structure missing mandatory column: {col}")

        raw_weather['Timestamp'] = pd.to_datetime(raw_weather[['Year', 'Month', 'Day', 'Hour', 'Minute']])
        raw_weather.set_index('Timestamp', inplace=True)

        raw_weather = raw_weather[~raw_weather.index.duplicated(keep='first')]
        raw_weather.sort_index(inplace=True)

        return raw_weather['Temperature'].reindex(target_index, method='ffill')


# =====================================================================
# 3. THERMODYNAMIC COEFFICIENT & INFILTRATION ENGINES
# =====================================================================

class RefrigerationThermodynamics:
    @staticmethod
    def evaluate_compressor_cop_modifier(ambient_temp: float) -> float:
        baseline_ambient = 20.0
        delta_t = ambient_temp - baseline_ambient
        cop_multiplier = 1.0 + (delta_t * 0.035)
        return max(0.4, min(cop_multiplier, 1.6))

    @staticmethod
    def evaluate_condenser_fan_modifier(ambient_temp: float) -> float:
        if ambient_temp > 30.0:
            return 1.15
        if ambient_temp < 15.0:
            return 0.75
        return 1.0

    @staticmethod
    def evaluate_door_infiltration_losses(ts: pd.Timestamp) -> float:
        hour = ts.hour + ts.minute / 60.0
        if ts.dayofweek < 6 and (6.0 <= hour < 22.0):
            return 1.20
        return 1.00


# =====================================================================
# 4. DISCRETE TIME SYNTHESIS PIPELINE ENGINE
# =====================================================================

class ColdChainSynthesisEngine:
    def __init__(self, start_date: str, duration_days: int, time_res_mins: int, inventory: List[EquipmentSpecs]):
        self.start_date = start_date
        self.duration_days = duration_days
        self.time_res_mins = time_res_mins
        self.inventory = inventory

        self.timestamps = pd.date_range(
            start=self.start_date,
            periods=int((duration_days * 24 * 60) / time_res_mins),
            freq=f"{time_res_mins}min"
        )
        self.stable_categories = sorted(list(set(eq.reporting_category for eq in inventory)))
        self.stable_eq_ids = [eq.equipment_id for eq in inventory]

        # Identify critical equipment IDs once during initialization
        self.critical_eq_ids = [
            eq.equipment_id for eq in self.inventory if eq.load_priority == "critical"
        ]
        if not self.critical_eq_ids:
            raise ValueError(
                "Validation Error: No equipment entries in inventory are classified with "
                "load_priority == 'critical'. Cannot compute Critical_Load_kW."
            )

    # def generate_grid_status_series(self) -> pd.Series:
    #     """
    #     Generates a time-aligned grid availability series.
    #     0 = Grid available (ON)
    #     1 = Grid unavailable (OFF)
    #     Structured as an independent method so outage schedules can be injected later.
    #     """
    #     return pd.Series(0, index=self.timestamps, dtype=int, name="Grid_Status")
    
    def generate_grid_status_series(self, outage_windows: List[Tuple[str, str]] = None) -> pd.Series:
        grid_status = pd.Series(0, index=self.timestamps, dtype=int, name="Grid_Status")
        if outage_windows:
            for start_ts, end_ts in outage_windows:
                grid_status.loc[start_ts:end_ts] = 1
        return grid_status



    def execute_simulation(
        self,
        ambient_temps: pd.Series,
        outage_windows: List[Tuple[str, str]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        steps = len(self.timestamps)
        dt_fraction = self.time_res_mins / 60.0
        eq_matrix = np.zeros((steps, len(self.inventory)))

        for t, ts in enumerate(self.timestamps):
            hour_float = ts.hour + ts.minute / 60.0
            ambient_t = ambient_temps.iloc[t]

            for idx, eq in enumerate(self.inventory):
                sched = eq.get_schedule_for_timestamp(ts)
                if not sched.is_active(hour_float):
                    continue

                equipment_power = eq.quantity * eq.unit_kw * sched.base_duty_factor

                if "Compressor" in eq.equipment_type:
                    cop_mod = RefrigerationThermodynamics.evaluate_compressor_cop_modifier(ambient_t)
                    inf_mod = RefrigerationThermodynamics.evaluate_door_infiltration_losses(ts)
                    equipment_power *= (cop_mod * inf_mod)
                elif eq.equipment_type == "Condenser Fan":
                    fan_mod = RefrigerationThermodynamics.evaluate_condenser_fan_modifier(ambient_t)
                    equipment_power *= fan_mod

                if equipment_power > eq.total_connected_load:
                    equipment_power = eq.total_connected_load

                eq_matrix[t, idx] = equipment_power

        # 1. Equipment-level demand audit DataFrame
        df_audit = pd.DataFrame(eq_matrix, columns=self.stable_eq_ids, index=self.timestamps)

        # 2. Aggregated reporting DataFrame
        df_report = pd.DataFrame(index=self.timestamps)

        for cat in self.stable_categories:
            cat_eq_ids = [eq.equipment_id for eq in self.inventory if eq.reporting_category == cat]
            df_report[cat] = df_audit[cat_eq_ids].sum(axis=1)

        df_report['Facility_Demand_kW'] = df_report[self.stable_categories].sum(axis=1)
        df_report['Energy_Consumption_kWh'] = df_report['Facility_Demand_kW'] * dt_fraction

        # 3. Critical load and critical interval energy time series
        df_report['Critical_Load_kW'] = df_audit[self.critical_eq_ids].sum(axis=1)
        df_report['Critical_Energy_kWh'] = df_report['Critical_Load_kW'] * dt_fraction

        # 4. Grid status time series (0 = Grid ON, 1 = Grid OFF)
        df_report['Grid_Status'] = self.generate_grid_status_series(outage_windows)

        # Engineering boundary verification
        total_connected_ceiling = sum(eq.total_connected_load for eq in self.inventory)
        overages = df_report[df_report['Facility_Demand_kW'] > total_connected_ceiling]
        if not overages.empty:
            logger.critical("Engineering Boundary Violation: Calculated demand exceeds hardware connection limits.")

        return df_report, df_audit

    #def execute_simulation(self, ambient_temps: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:

    # def execute_simulation(
    #     self, 
    #     ambient_temps: pd.Series, 
    #     outage_windows: List[Tuple[str, str]] = None
    # ) -> Tuple[pd.DataFrame, pd.DataFrame]:

    #     for t, ts in enumerate(self.timestamps):
    #         hour_float = ts.hour + ts.minute / 60.0
    #         ambient_t = ambient_temps.iloc[t]

    #         for idx, eq in enumerate(self.inventory):
    #             sched = eq.get_schedule_for_timestamp(ts)
    #             if not sched.is_active(hour_float):
    #                 continue

    #             equipment_power = eq.quantity * eq.unit_kw * sched.base_duty_factor

    #             if "Compressor" in eq.equipment_type:
    #                 cop_mod = RefrigerationThermodynamics.evaluate_compressor_cop_modifier(ambient_t)
    #                 inf_mod = RefrigerationThermodynamics.evaluate_door_infiltration_losses(ts)
    #                 equipment_power *= (cop_mod * inf_mod)
    #             elif eq.equipment_type == "Condenser Fan":
    #                 fan_mod = RefrigerationThermodynamics.evaluate_condenser_fan_modifier(ambient_t)
    #                 equipment_power *= fan_mod

    #             if equipment_power > eq.total_connected_load:
    #                 equipment_power = eq.total_connected_load

    #             eq_matrix[t, idx] = equipment_power

    #     # 1. Equipment-level demand audit DataFrame
    #     df_audit = pd.DataFrame(eq_matrix, columns=self.stable_eq_ids, index=self.timestamps)

    #     # 2. Aggregated reporting DataFrame (preserving existing category and facility demand logic)
    #     df_report = pd.DataFrame(index=self.timestamps)

    #     for cat in self.stable_categories:
    #         cat_eq_ids = [eq.equipment_id for eq in self.inventory if eq.reporting_category == cat]
    #         df_report[cat] = df_audit[cat_eq_ids].sum(axis=1)

    #     df_report['Facility_Demand_kW'] = df_report[self.stable_categories].sum(axis=1)
    #     df_report['Energy_Consumption_kWh'] = df_report['Facility_Demand_kW'] * dt_fraction

    #     # 3. Critical load and critical interval energy time series
    #     df_report['Critical_Load_kW'] = df_audit[self.critical_eq_ids].sum(axis=1)
    #     df_report['Critical_Energy_kWh'] = df_report['Critical_Load_kW'] * dt_fraction

    #     # 4. Grid status time series (0 = Grid ON, 1 = Grid OFF)
    #     #df_report['Grid_Status'] = self.generate_grid_status_series()
    #     df_report['Grid_Status'] = self.generate_grid_status_series(outage_windows)

    #     # Engineering boundary verification
    #     total_connected_ceiling = sum(eq.total_connected_load for eq in self.inventory)
    #     overages = df_report[df_report['Facility_Demand_kW'] > total_connected_ceiling]
    #     if not overages.empty:
    #         logger.critical("Engineering Boundary Violation: Calculated demand exceeds hardware connection limits.")

    #     return df_report, df_audit


# =====================================================================
# 5. DATA INGESTION PIPELINE PARSER
# =====================================================================

class ConfigurationLoader:
    VALID_PRIORITIES = {
        "critical", "essential", "non_critical", "flexible"
    }

    @classmethod
    def build_specs(cls, inventory_path: str, schedule_path: str) -> List[EquipmentSpecs]:

        if not os.path.exists(inventory_path):
            raise FileNotFoundError(
                f"Missing equipment inventory file: {inventory_path}"
            )

        if not os.path.exists(schedule_path):
            raise FileNotFoundError(
                f"Missing operational schedules file: {schedule_path}"
            )

        with open(inventory_path, 'r') as i_file, open(schedule_path, 'r') as s_file:
            inv_data = json.load(i_file)
            sched_data = json.load(s_file)

        # Validate inventory structure
        if not isinstance(inv_data, list):
            raise ValueError("Equipment inventory must contain a JSON list.")

        sched_map = {
            item['equipment_id']: item
            for item in sched_data['schedules']
        }

        specs_list = []

        # Process EVERY equipment entry
        for item in inv_data:

            eq_id = item['equipment_id']

            if eq_id not in sched_map:
                raise KeyError(
                    f"Schedule missing for equipment_id '{eq_id}'."
                )

            if 'load_priority' not in item:
                raise KeyError(
                    f"Missing load_priority for equipment_id '{eq_id}'."
                )

            priority = str(item['load_priority']).strip().lower()

            if priority not in cls.VALID_PRIORITIES:
                raise ValueError(
                    f"Invalid priority '{priority}' for '{eq_id}'."
                )

            s = sched_map[eq_id]

            specs_list.append(
                EquipmentSpecs(
                    equipment_id=eq_id,
                    equipment_type=item['equipment_type'],
                    reporting_category=item['reporting_category'],
                    quantity=item['quantity'],
                    unit_kw=item['unit_kw'],
                    load_priority=priority,
                    priority_basis=item.get(
                        'priority_basis', 'Not specified'
                    ),
                    weekday_sched=ScheduleWindow(
                        s['weekday']['active_windows'],
                        s['weekday']['base_duty_factor']
                    ),
                    sat_sched=ScheduleWindow(
                        s['saturday']['active_windows'],
                        s['saturday']['base_duty_factor']
                    ),
                    sun_sched=ScheduleWindow(
                        s['sunday']['active_windows'],
                        s['sunday']['base_duty_factor']
                    )
                )
            )

        # Validate AFTER processing all equipment
        if not specs_list:
            raise ValueError("Equipment inventory is empty.")

        if not any(
            spec.load_priority == "critical"
            for spec in specs_list
        ):
            raise ValueError(
                "No equipment classified as critical."
            )

        # Report successful loading
        logger.info(
            f"Successfully loaded {len(specs_list)} equipment groups."
        )

        logger.info(
            f"Critical equipment groups: "
            f"{sum(s.load_priority == 'critical' for s in specs_list)}"
        )

        logger.info(
            f"Non-critical/other equipment groups: "
            f"{sum(s.load_priority != 'critical' for s in specs_list)}"
        )

        return specs_list



class AnalyticalReportingEngine:
    @staticmethod
    def output_summary_metrics(df_report: pd.DataFrame) -> Dict:
        
        total_energy = df_report['Energy_Consumption_kWh'].sum()
        peak_demand = df_report['Facility_Demand_kW'].max()
        avg_demand = df_report['Facility_Demand_kW'].mean()
        load_factor = (avg_demand / peak_demand) if peak_demand > 0 else 0.0
        total_critical_energy = df_report['Critical_Energy_kWh'].sum()
        peak_critical = df_report['Critical_Load_kW'].max()
        avg_critical = df_report['Critical_Load_kW'].mean()
        
        logger.info("\n" + "=" * 55 + "\n          ENGINEERING SIMULATION RUN RESULTS\n" + "=" * 55)
        logger.info(f"Total Combined Energy Output   : {total_energy / 1000:.3f} MWh")
        logger.info(f"Coincident Peak Facility Load  : {peak_demand:.2f} kW")
        logger.info(f"Mean Facility Demand Load      : {avg_demand:.2f} kW")
        logger.info(f"Calculated System Load Factor  : {load_factor * 100:.2f} %")
        logger.info("-" * 55)
        logger.info(f"Total Critical Energy (Backup) : {total_critical_energy / 1000:.3f} MWh")
        logger.info(f"Peak Critical Load (Backup)    : {peak_critical:.2f} kW")
        logger.info(f"Average Critical Load (Backup) : {avg_critical:.2f} kW")
        logger.info("=" * 55)
        
        return {
        "Energy_MWh": total_energy / 1000,
        "Peak_kW": peak_demand,
        "Avg_kW": avg_demand,
        "Load_Factor": load_factor,
        "Critical_Energy_MWh": total_critical_energy / 1000,
        "Peak_Critical_kW": peak_critical,
        "Avg_Critical_kW": avg_critical
        }

