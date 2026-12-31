import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pvlib

from pvlib.location import Location
from pvlib.pvsystem import PVSystem, Array, FixedMount
from pvlib.modelchain import ModelChain
from pvlib import irradiance
from sklearn.metrics import r2_score, mean_squared_error


def get_cec_inverter_parameters(file_path, inverter_name):
    headers = pd.read_csv(file_path, nrows=0).columns.tolist()
    df = pd.read_csv(file_path, skiprows=3, names=headers, index_col=0)

    if inverter_name not in df.index:
        raise ValueError(f"Inverter '{inverter_name}' not found in the CSV file.")

    inverter_data = df.loc[inverter_name]
    inverter_data.name = inverter_name
    inverter_series = pd.to_numeric(inverter_data, errors='coerce').fillna(inverter_data)

    return inverter_series


class PVSystemDesigner:
    """
    A reusable class to design, size, simulate, and validate utility or commercial
    scale Photovoltaic (PV) plants using pvlib with dynamic parameters and automatic
    TMY multi-year / sub-hourly timestep handling.
    """
    def __init__(self, module_stc_specs: dict, site_specs: dict,
                 cec_inverter_specs: pd.Series, required_array_size_kw: float,
                 surface_tilt: float = 45.0, surface_azimuth: float = 0.0,
                 soiling_factors: dict = None, target_year: int = 2023):
        """
        Initializes the PV System Designer with all configurable inputs.
        """
        self.module_stc_specs = module_stc_specs
        self.site_specs = site_specs
        self.cec_inverter_specs = cec_inverter_specs
        self.required_array_size_kw = required_array_size_kw
        self.target_year = target_year

        # Array Geometry Properties
        self.surface_tilt = surface_tilt
        self.surface_azimuth = surface_azimuth

        # Handle Monthly Soiling Defaults safely if not passed explicitly
        if soiling_factors is None:
            self.soiling_factors = {
                1: 0.02, 2: 0.02, 3: 0.03, 4: 0.04, 5: 0.05, 6: 0.07,
                7: 0.08, 8: 0.07, 9: 0.05, 10: 0.03, 11: 0.02, 12: 0.02
            }
        else:
            self.soiling_factors = soiling_factors

        # Extracted Diode Model Parameters (CEC/SAM Solver)
        self.module_parameters = {}
        self._extract_diode_parameters()

        # Placeholders for sizing, weather, and simulation results
        self.sizing_results = {}
        self.weather_df = None
        self.location_obj = None
        self.dt_hours = None
        self.ac_power_raw_w = None
        self.ac_power_final_kw = None

    def _extract_diode_parameters(self):
        """Maps datasheet STC metrics onto the 5-parameter single-diode circuit model."""
        specs = self.module_stc_specs
        alpha_sc = specs.get('alpha_sc', 0.0005 * specs['i_mp'])
        beta_voc = specs.get('beta_voc', -0.0029 * specs['v_mp'])
        gamma_pdc = specs.get('gamma_pdc', -0.37)
        cells_in_series = specs['cells_in_series']

        I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = pvlib.ivtools.sdm.fit_cec_sam(
            celltype=specs['celltype'], v_mp=specs['v_mp'], i_mp=specs['i_mp'],
            v_oc=specs['v_oc'], i_sc=specs['i_sc'], alpha_sc=alpha_sc,
            beta_voc=beta_voc, gamma_pmp=gamma_pdc,
            cells_in_series=cells_in_series, temp_ref=25
        )

        self.module_parameters = {
            'celltype': specs['celltype'], 'pdc0': specs['pdc0'],
            'v_mp': specs['v_mp'], 'i_mp': specs['i_mp'], 'v_oc': specs['v_oc'],
            'i_sc': specs['i_sc'], 'alpha_sc': alpha_sc, 'beta_voc': beta_voc,
            'gamma_r': gamma_pdc, 'a_ref': a_ref, 'I_L_ref': I_L_ref,
            'I_o_ref': I_o_ref, 'R_s': R_s, 'R_sh_ref': R_sh_ref, 'Adjust': Adjust,
            'cells_in_series': cells_in_series, 'Technology': 'Mono-c-Si'
        }

    def size_system(self):
        """
        Executes PV string sizing, parallel arrangement limits, and structural sizing
        based on the target plant scale.
        """
        # --- 1. String Sizing (Voltage Window Analysis) ---
        T_stc = 25.0
        t_low = self.site_specs['t_low_ambient']
        voc = self.module_stc_specs['v_oc']
        coeff_voc = self.module_stc_specs['temp_coeff_voc_percent'] / 100.0
        if coeff_voc > 0:
            coeff_voc = -coeff_voc

        voc_max = voc * (1 + (t_low - T_stc) * coeff_voc)
        max_modules_per_string = math.floor(self.cec_inverter_specs['Vdcmax'] / voc_max)

        t_high = self.site_specs['t_high_ambient']
        t_add = self.site_specs['t_rack_adder']
        vmp = self.module_stc_specs['v_mp']
        coeff_vmp = self.module_stc_specs['temp_coeff_vmp_percent'] / 100.0
        if coeff_vmp > 0:
            coeff_vmp = -coeff_vmp

        t_cell_high = t_high + t_add
        vmp_min = vmp * (1 + (t_cell_high - T_stc) * coeff_vmp)
        min_modules_per_string = math.ceil(self.cec_inverter_specs['Mppt_low'] / vmp_min)

        modules_per_string = max_modules_per_string
        if not (min_modules_per_string <= modules_per_string <= max_modules_per_string):
            raise ValueError("Calculated string length violates inverter safety margins.")

        # --- 2. Parallel String Configuration & Inverter Count ---
        i_dc_max = self.cec_inverter_specs["Idcmax"]
        i_sc_mod = self.module_stc_specs["i_sc"]
        p_dc0_mod = self.module_stc_specs["pdc0"]

        max_strings_per_inverter = math.floor(i_dc_max / i_sc_mod)
        power_per_string_w = modules_per_string * p_dc0_mod

        target_dc_capacity_w = self.required_array_size_kw * 1000.0
        total_target_strings = math.ceil(target_dc_capacity_w / power_per_string_w)

        num_inverters = math.ceil(total_target_strings / max_strings_per_inverter)
        if num_inverters == 0:
            num_inverters = 1

        strings_per_inverter = math.floor(total_target_strings / num_inverters)
        if strings_per_inverter == 0:
            strings_per_inverter = 1

        realized_parallel_strings = strings_per_inverter * num_inverters
        realized_total_modules = realized_parallel_strings * modules_per_string
        realized_dc_capacity_kw = (realized_total_modules * p_dc0_mod) / 1000.0

        self.sizing_results = {
            "modules_per_string": modules_per_string,
            "strings_per_inverter": strings_per_inverter,
            "total_parallel_strings": realized_parallel_strings,
            "total_modules_required": realized_total_modules,
            "number_of_inverters": num_inverters,
            "realized_dc_capacity_kw": realized_dc_capacity_kw
        }
        return self.sizing_results

    def process_weather(self, file_path: str):
        """
        Parses site NSRDB/TMY weather datasets, normalizes spliced multi-year TMY
        months to `self.target_year` while preserving exact Month/Day/Hour/Minute,
        and transposes irradiance to Plane of Array (POA) using interval midpoints.
        """
        meta_df = pd.read_csv(file_path, nrows=1)
        lat = float(meta_df['Latitude'].iloc[0])
        lon = float(meta_df['Longitude'].iloc[0])
        alt = float(meta_df['Elevation'].iloc[0])
        tz_offset = int(meta_df['Time Zone'].iloc[0])

        tz_str = 'Africa/Johannesburg' if tz_offset == 2 else f"Etc/GMT{-tz_offset:+d}"
        self.location_obj = Location(latitude=lat, longitude=lon, tz=tz_str, altitude=alt)

        df = pd.read_csv(file_path, skiprows=2)

        # Normalize TMY spliced years to a single calendar year (e.g., 2023)
        df['Year'] = self.target_year
        df['Timestamp'] = pd.to_datetime(df[['Year', 'Month', 'Day', 'Hour', 'Minute']])
        df.set_index('Timestamp', inplace=True)
        df.index = df.index.tz_localize(tz_str)

        # Automatically detect native timestep duration (hours)
        self.dt_hours = float(df.index.to_series().diff().dropna().dt.total_seconds().median() / 3600.0)

        # Determine solar position timestamp:
        # - NSRDB 60-min files are already midpoint-stamped (:30), matching SAM directly.
        # - NSRDB 15-min and 30-min files are start-of-interval stamped (:00, :15, :30, :45);
        #   evaluating solar position at the interval midpoint (+dt/2) matches SAM's Perez/sun-angle physics.
        is_already_half_hour_offset = (self.dt_hours == 1.0) and (df.index[0].minute == 30)
        if is_already_half_hour_offset:
            solar_eval_index = df.index
        else:
            solar_eval_index = df.index + pd.Timedelta(hours=self.dt_hours / 2.0)

        sun_position = self.location_obj.get_solarposition(solar_eval_index)
        # Re-index sun_position back to df.index so pandas aligns rows 1-to-1
        sun_position.index = df.index

        poa_irradiance = irradiance.get_total_irradiance(
            surface_tilt=self.surface_tilt,
            surface_azimuth=self.surface_azimuth,
            solar_zenith=sun_position['apparent_zenith'],
            solar_azimuth=sun_position['azimuth'],
            dni=df['DNI'],
            ghi=df['GHI'],
            dhi=df['DHI']
        )

        self.weather_df = pd.DataFrame(index=df.index)
        self.weather_df['poa_global'] = poa_irradiance['poa_global']
        self.weather_df['poa_direct'] = poa_irradiance['poa_direct']
        self.weather_df['poa_diffuse'] = poa_irradiance['poa_diffuse']
        self.weather_df['temp_air'] = df['Temperature']
        self.weather_df['wind_speed'] = df['Wind Speed']

    def calculate_power_and_losses(self, target_stc_loss_fraction=0.02,
                                   mismatch_loss_fraction=0.02,
                                   diodes_connections_loss_fraction=0.01,
                                   tracking_error_loss_fraction=0.005,
                                   nameplate_loss_fraction=0.01):
        """Simulates power with layered explicit series and parallel system losses."""
        if not self.sizing_results:
            self.size_system()
        if self.weather_df is None:
            raise ValueError("Weather data must be loaded via process_weather() first.")

        # Preserve the exact native DatetimeIndex (15-min, 30-min, or 60-min) from process_weather()
        sim_weather = self.weather_df.copy()

        # Build core pvlib structural objects scaled to 1 single Sub-Inverter Block
        mount = FixedMount(surface_tilt=self.surface_tilt, surface_azimuth=self.surface_azimuth)
        array_obj = Array(
            mount=mount, module_parameters=self.module_parameters,
            temperature_model_parameters={'u0': 25.0, 'u1': 6.84},
            modules_per_string=self.sizing_results['modules_per_string'],
            strings=self.sizing_results['strings_per_inverter']
        )

        system_obj = PVSystem(arrays=[array_obj], inverter_parameters=self.cec_inverter_specs)
        mc = ModelChain(system_obj, self.location_obj, aoi_model='ashrae',
                        spectral_model='no_loss', temperature_model='faiman',
                        dc_model='cec', ac_model='sandia')

        mc.run_model_from_poa(sim_weather)

        # Extract single-inverter raw operational dynamics
        dc_current_raw = mc.results.dc['i_mp']
        dc_power_raw = mc.results.dc['p_mp']

        # Scale raw AC output to full multi-inverter plant size
        self.ac_power_raw_w = mc.results.ac * self.sizing_results['number_of_inverters']

        # --- Loss Layer 1: Dynamic Seasonal Soiling ---
        step_soiling_loss = np.array([self.soiling_factors[m] for m in sim_weather.index.month])
        dc_power_after_soiling = dc_power_raw * (1.0 - step_soiling_loss)

        # --- Loss Layer 2: Dynamic DC Wiring Ohmic (I^2 * R) ---
        pdc0 = self.module_stc_specs['pdc0']
        total_stc_dc_power = pdc0 * self.sizing_results['modules_per_string'] * self.sizing_results['strings_per_inverter']
        stc_string_current = self.module_stc_specs['i_mp'] * self.sizing_results['strings_per_inverter']
        r_cable_lumped = (target_stc_loss_fraction * total_stc_dc_power) / (stc_string_current ** 2)

        step_dc_ohmic_loss_w = ((dc_current_raw ** 2) * r_cable_lumped).fillna(0)
        dc_power_after_ohmic = np.clip(dc_power_after_soiling - step_dc_ohmic_loss_w, 0, None)

        # --- Loss Layer 3: Additional DC Mismatch and Mechanical Derates ---
        combined_dc_derate = (
            (1.0 - mismatch_loss_fraction)
            * (1.0 - diodes_connections_loss_fraction)
            * (1.0 - tracking_error_loss_fraction)
            * (1.0 - nameplate_loss_fraction)
        )
        dc_power_net = dc_power_after_ohmic * combined_dc_derate

        # --- Re-run Inversion & Scale up to Final Plant Architecture ---
        ac_power_corrected = pvlib.inverter.sandia(
            v_dc=mc.results.dc['v_mp'],
            p_dc=dc_power_net,
            inverter=self.cec_inverter_specs
        ).fillna(0)

        self.ac_power_final_kw = (ac_power_corrected * self.sizing_results['number_of_inverters']) / 1000.0

        # Ensure index matches weather_df
        self.ac_power_raw_w.index = self.weather_df.index
        self.ac_power_final_kw.index = self.weather_df.index

        return self.ac_power_raw_w, self.ac_power_final_kw, sim_weather['temp_air']

    


