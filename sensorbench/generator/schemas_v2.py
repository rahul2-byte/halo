"""v2 schemas, proposed by Mistral (expand_templates.py schemas), validated by construction and smoke generation.
Held out (eval/fresh only): rack_v10."""
from __future__ import annotations

from .schemas import Schema

PROPOSED = [
    Schema("wind_v6", ("timestamp_epoch", "ts"), ("turbine_id", "asset_code"), "WTG-",
           (("wind_speed_ms", "m/s"), ("rotor_rpm", "rpm"), ("pitch_deg", "deg"), ("vibration_mm_s", "mm/s")),
           (("active_power_kw", "kW"), ("active_power_w", "W")), "wind_farm", ("ridge", "coast", "plain", "mesa"),
           "epoch", ("firmware", "rssi", "seq"),
           {"readings": "wind_readings.csv", "assets": "turbines.csv", "maintenance": "wind_maintenance.csv",
            "calibrations": "wind_calibrations.csv", "events": "wind_events.csv"}),
    Schema("water_v7", ("sample_time", "ts"), ("plant_unit", "asset_id"), "WTP-",
           (("turbidity_ntu", "NTU"), ("ph", "pH"), ("flow_l_min", "L/min"), ("pressure_bar", "bar")),
           (("pump_power_kw", "kW"), ("pump_power_w", "W")), "basin", ("north_basin", "south_basin", "central_basin"),
           "iso_z", ("batch", "quality", "operator"),
           {"readings": "water_samples.csv", "assets": "units.csv", "maintenance": "water_maintenance.csv",
            "calibrations": "water_calibrations.csv", "events": "water_events.csv"}, ("gain", "offset"), ("maint_start", "maint_end")),
    Schema("ev_v8", ("charged_at", "ts"), ("charger_id", "evse_id"), "EV-",
           (("soc_pct", "%"), ("current_a", "A"), ("voltage_v", "V"), ("session_energy_kwh", "kWh")),
           (("charge_power_kw", "kW"), ("charge_power_w", "W")), "depot", ("north", "south", "east"),
           "iso", ("site_code", "seq", "battery_pct"),
           {"readings": "ev_sessions.csv", "assets": "chargers.csv", "maintenance": "ev_maintenance.csv",
            "calibrations": "ev_calibrations.csv", "events": "ev_events.csv"}, ("multiplier", "bias"), ("start_iso", "end_iso")),
    Schema("trucks_v9", ("logged_at", "ts"), ("truck_id", "vehicle_id"), "RFT-",
           (("cargo_temp_c", "C"), ("humidity_pct", "%"), ("compressor_pressure_bar", "bar"), ("vibration_mm_s", "mm/s")),
           (("reefer_power_kw", "kW"), ("reefer_power_w", "W")), "route", ("r1", "r2", "r3", "r4"),
           "space", ("operator", "firmware", "quality"),
           {"readings": "coldchain_log.csv", "assets": "trucks.csv", "maintenance": "reefer_service.csv",
            "calibrations": "coldchain_calibrations.csv", "events": "coldchain_events.csv"}, ("scale", "shift"), ("window_start", "window_end")),
    Schema("rack_v10", ("observed_at", "ts"), ("rack_id", "device_id"), "RACK-",
           (("inlet_temp_c", "C"), ("humidity_pct", "%"), ("fan_rpm", "rpm"), ("network_mbps", "Mbps")),
           (("rack_power_kw", "kW"), ("rack_power_w", "W")), "hall", ("H1", "H2", "H3"),
           "iso", ("firmware", "rssi", "batch"),
           {"readings": "rack_telemetry.csv", "assets": "racks.csv", "maintenance": "rack_maintenance.csv",
            "calibrations": "rack_calibrations.csv", "events": "rack_events.csv"}, ("factor", "offset"), ("start_ts", "end_ts")),
]

UNIT_RANGE_NEW = {
    "m/s": (0, 25),
    "deg": (0, 90),
    "NTU": (0, 100),
    "pH": (0, 14),
    "L/min": (0, 500),
    "bar": (0, 16),
    "kWh": (0, 120),
    "Mbps": (0, 1000),
}


NEW_SCHEMAS = {s.id: s for s in PROPOSED}
NEW_TRAIN_SCHEMA_IDS = ('wind_v6', 'water_v7', 'ev_v8', 'trucks_v9')
NEW_HELDOUT_SCHEMA_IDS = ('rack_v10',)
