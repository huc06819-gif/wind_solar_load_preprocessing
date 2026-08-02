from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xarray as xr


def parse_interval(start_time: str, end_time: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_text, end_text = str(start_time).strip(), str(end_time).strip()
    start = pd.Timestamp(start_text)
    end = pd.Timestamp(end_text)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", end_text):
        end += pd.Timedelta(hours=23)
    if start.tzinfo is not None:
        start = start.tz_convert("UTC").tz_localize(None)
    if end.tzinfo is not None:
        end = end.tz_convert("UTC").tz_localize(None)
    if start.minute or start.second or start.microsecond or end.minute or end.second or end.microsecond:
        raise ValueError("start_time and end_time must be exact hours or dates")
    if end < start:
        raise ValueError("end_time must not be earlier than start_time")
    return start, end


def hourly_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h")


def canonical_coordinates(
    lat_min: float, lat_max: float, lon_min: float, lon_max: float, resolution: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    values = [lat_min, lat_max, lon_min, lon_max]
    if not np.isfinite(values).all():
        raise ValueError("Bounds must be finite")
    if lat_min > lat_max or lon_min > lon_max:
        raise ValueError("Minimum bounds must not exceed maximum bounds")
    for value in values:
        scaled = value / resolution
        if not np.isclose(scaled, round(scaled), atol=1e-8):
            raise ValueError(f"Bound {value} is not aligned to the {resolution}-degree ERA5 grid")
    lat = np.arange(lat_min, lat_max + resolution / 2.0, resolution, dtype="float64")
    lon = np.arange(lon_min, lon_max + resolution / 2.0, resolution, dtype="float64")
    return lat, lon


def normalize_dataset(ds: xr.Dataset) -> xr.Dataset:
    rename = {}
    aliases = {
        "valid_time": "time", "lat": "latitude", "lon": "longitude",
        "surface_solar_radiation_downwards": "ssrd",
        "total_sky_direct_solar_radiation_at_surface": "fdir",
        "2m_temperature": "t2m",
        "2m_dewpoint_temperature": "d2m",
        "10m_u_component_of_wind": "u10",
        "10m_v_component_of_wind": "v10",
        "100m_u_component_of_wind": "u100",
        "100m_v_component_of_wind": "v100",
        "surface_pressure": "sp",
    }
    for old, new in aliases.items():
        if old in ds.data_vars and new not in ds.data_vars:
            rename[old] = new
        elif (old in ds.coords or old in ds.dims) and new not in ds.coords and new not in ds.dims:
            rename[old] = new
    if rename:
        ds = ds.rename(rename)
    if "longitude" in ds.coords and float(ds.longitude.max()) > 180.0:
        ds = ds.assign_coords(longitude=((ds.longitude + 180.0) % 360.0) - 180.0)
    for coord in ("time", "latitude", "longitude"):
        if coord in ds.coords:
            ds = ds.sortby(coord)
    return ds


def require_exact_cube(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
    latitude: np.ndarray,
    longitude: np.ndarray,
    required_vars: list[str],
) -> xr.Dataset:
    missing = [name for name in required_vars if name not in ds.data_vars]
    if missing:
        raise ValueError("Dataset is missing variables: " + ", ".join(missing))
    for coord in ("time", "latitude", "longitude"):
        if coord not in ds.coords:
            raise ValueError(f"Dataset is missing coordinate: {coord}")
    selected = ds.sel(
        time=xr.DataArray(times.to_numpy(), dims="time"),
        latitude=xr.DataArray(latitude, dims="latitude"),
        longitude=xr.DataArray(longitude, dims="longitude"),
    )
    if not np.array_equal(selected.time.values, times.to_numpy()):
        raise ValueError("Time coordinates do not exactly match the requested hourly index")
    if not np.array_equal(selected.latitude.values, latitude):
        raise ValueError("Latitude coordinates do not exactly match the canonical grid")
    if not np.array_equal(selected.longitude.values, longitude):
        raise ValueError("Longitude coordinates do not exactly match the canonical grid")
    return selected[required_vars]


def output_token(start: pd.Timestamp, end: pd.Timestamp) -> str:
    return f"{start.year}_{end.year}"
