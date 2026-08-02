"""Fixed-tilt solar CF model using the solar_power_cf project equations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


SOLAR_MODEL_VERSION = "0.2.0"


PEREZ = np.asarray([
    [-0.008, 0.588, -0.062, -0.060, 0.072, -0.022],
    [0.130, 0.683, -0.151, -0.019, 0.066, -0.029],
    [0.330, 0.487, -0.221, 0.055, -0.064, -0.026],
    [0.568, 0.187, -0.295, 0.109, -0.152, -0.014],
    [0.873, -0.392, -0.362, 0.226, -0.462, 0.001],
    [1.132, -1.237, -0.412, 0.288, -0.823, 0.056],
    [1.060, -1.600, -0.359, 0.264, -1.127, 0.131],
    [0.678, -0.327, -0.250, 0.156, -1.377, 0.251],
])
PEREZ_BOUNDS = np.asarray([1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200])


def _solar_position(valid_time, latitude, longitude):
    midpoint = pd.DatetimeIndex(valid_time.values) - pd.Timedelta(minutes=30)
    day = midpoint.dayofyear.to_numpy(dtype="float64")
    angle = 2.0 * np.pi * (day - 1.0) / 365.0
    declination = (
        0.006918 - 0.399912 * np.cos(angle) + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle) + 0.000907 * np.sin(2 * angle)
        - 0.002697 * np.cos(3 * angle) + 0.00148 * np.sin(3 * angle)
    )
    equation = 1440.0 / (2.0 * np.pi) * (
        0.0000075 + 0.001868 * np.cos(angle) - 0.032077 * np.sin(angle)
        - 0.014615 * np.cos(2 * angle) - 0.040849 * np.sin(2 * angle)
    )
    decimal_hour = midpoint.hour.to_numpy(dtype="float64") + midpoint.minute.to_numpy(dtype="float64") / 60.0
    dec = xr.DataArray(declination, dims="time", coords={"time": valid_time})
    eot = xr.DataArray(equation, dims="time", coords={"time": valid_time})
    utc_minutes = xr.DataArray(decimal_hour * 60.0, dims="time", coords={"time": valid_time})
    lat_r = np.deg2rad(latitude)
    solar_minutes = (utc_minutes + 4.0 * longitude + eot) % 1440.0
    hour_angle = np.deg2rad(solar_minutes / 4.0 - 180.0)
    cos_z = (
        np.sin(lat_r) * np.sin(dec)
        + np.cos(lat_r) * np.cos(dec) * np.cos(hour_angle)
    ).clip(min=-1.0, max=1.0)
    zenith = np.rad2deg(np.arccos(cos_z))
    azimuth = (
        np.rad2deg(np.arctan2(
            np.sin(hour_angle),
            np.cos(hour_angle) * np.sin(lat_r) - np.tan(dec) * np.cos(lat_r),
        )) + 180.0
    ) % 360.0
    return zenith.transpose("time", "latitude", "longitude"), azimuth.transpose(
        "time", "latitude", "longitude"
    )


def _extra_radiation(valid_time):
    midpoint = pd.DatetimeIndex(valid_time.values) - pd.Timedelta(minutes=30)
    b = 2.0 * np.pi * (midpoint.dayofyear.to_numpy(dtype="float64") - 1.0) / 365.0
    factor = 1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b) + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b)
    return xr.DataArray(1366.1 * factor, dims="time", coords={"time": valid_time})


def _cos_aoi(tilt, surface_azimuth, zenith, solar_azimuth):
    return (
        np.cos(np.deg2rad(zenith)) * np.cos(np.deg2rad(tilt))
        + np.sin(np.deg2rad(zenith)) * np.sin(np.deg2rad(tilt))
        * np.cos(np.deg2rad(solar_azimuth - surface_azimuth))
    ).clip(min=-1.0, max=1.0)


def _perez_numpy(dhi, dni, dni_extra, zenith, tilt, cos_aoi, airmass):
    z, t = np.deg2rad(zenith), np.deg2rad(tilt)
    delta = dhi * airmass / np.maximum(dni_extra, 1e-6)
    kappa = 1.041 * z**3
    epsilon = ((dhi + dni) / np.maximum(dhi, 1e-6) + kappa) / (1.0 + kappa)
    coeff = PEREZ[np.digitize(epsilon, PEREZ_BOUNDS, right=False)]
    f1 = np.maximum(0.0, coeff[..., 0] + coeff[..., 1] * delta + coeff[..., 2] * z)
    f2 = coeff[..., 3] + coeff[..., 4] * delta + coeff[..., 5] * z
    a = np.maximum(cos_aoi, 0.0)
    b = np.maximum(np.cos(z), np.cos(np.deg2rad(85.0)))
    sky = dhi * ((1.0 - f1) * (1.0 + np.cos(t)) / 2.0 + f1 * a / b + f2 * np.sin(t))
    return np.maximum(np.nan_to_num(sky), 0.0)


def compute_solar_cf(interval_end: xr.Dataset, config: dict) -> xr.DataArray:
    """Compute CF; input time is ERA5 interval end, output time is interval start."""
    cfg = config["solar"]
    zenith, solar_azimuth = _solar_position(
        interval_end.time, interval_end.latitude, interval_end.longitude
    )
    latitude, _ = xr.broadcast(interval_end.latitude, interval_end.longitude)
    tilt = abs(latitude).clip(
        min=float(cfg.get("tilt_min_deg", 10.0)),
        max=float(cfg.get("tilt_max_deg", 45.0)),
    )
    surface_azimuth = xr.full_like(tilt, float(cfg.get("surface_azimuth_deg", 180.0)))

    ghi = (interval_end.ssrd / 3600.0).clip(min=0.0)
    bhi = xr.where(interval_end.fdir / 3600.0 <= ghi, interval_end.fdir / 3600.0, ghi).clip(min=0.0)
    dhi = (ghi - bhi).clip(min=0.0)
    cos_z = np.cos(np.deg2rad(zenith)).clip(min=0.0)
    dni = xr.where(cos_z >= float(cfg.get("min_cos_zenith_for_dni", 0.0523359562)), bhi / cos_z, 0.0)
    dni_extra = _extra_radiation(interval_end.time)
    dni_cap = float(cfg.get("dni_extra_multiplier_cap", 1.10)) * dni_extra
    dni = xr.where(dni <= dni_cap, dni, dni_cap).clip(min=0.0)
    night = zenith >= 90.0
    ghi, dni, dhi = ghi.where(~night, 0.0), dni.where(~night, 0.0), dhi.where(~night, 0.0)

    cos_aoi = _cos_aoi(tilt, surface_azimuth, zenith, solar_azimuth)
    poa_direct = dni * cos_aoi.clip(min=0.0)
    base = (96.07995 - zenith).clip(min=1e-6)
    relative_airmass = xr.where(
        zenith < 90.0,
        1.0 / (np.cos(np.deg2rad(zenith)) + 0.50572 * base ** -1.6364),
        0.0,
    ).clip(min=0.0)
    absolute_airmass = relative_airmass * (interval_end.sp / 101325.0).clip(min=0.5, max=1.2)
    poa_sky = xr.apply_ufunc(
        _perez_numpy,
        dhi, dni, dni_extra, zenith, tilt, cos_aoi, absolute_airmass,
        dask="parallelized",
        output_dtypes=["float64"],
    )
    poa_ground = ghi * float(cfg.get("albedo", 0.20)) * (1.0 - np.cos(np.deg2rad(tilt))) / 2.0
    poa_global = (poa_direct + poa_sky + poa_ground).clip(min=0.0)

    a_r = float(cfg.get("iam_ar", 0.16))
    iam = xr.where(
        cos_aoi > 0.0,
        (1.0 - np.exp(-cos_aoi.clip(min=0.0) / a_r)) / (1.0 - np.exp(-1.0 / a_r)),
        0.0,
    ).clip(min=0.0, max=1.0)
    effective = (
        poa_direct * iam
        + poa_sky * float(cfg.get("diffuse_iam_sky", 0.98))
        + poa_ground * float(cfg.get("diffuse_iam_ground", 0.95))
    ).clip(min=0.0)

    losses = cfg["losses"]
    temp_air = interval_end.t2m - 273.15
    wind = np.sqrt(interval_end.u10**2 + interval_end.v10**2).clip(min=0.0)
    temp_cell = temp_air + poa_global / 800.0 * (float(cfg.get("noct_c", 46.2)) - 20.0) * (
        9.5 / (5.7 + 3.8 * 0.51 * wind)
    ) * (1.0 - float(cfg.get("module_efficiency", 0.20)) / 0.90)
    aggregate_loss = float(losses["aggregate_system_loss"])
    if not 0.0 <= aggregate_loss < 1.0:
        raise ValueError("solar.losses.aggregate_system_loss must be in [0, 1)")
    pdc = float(cfg.get("pdc0_kw", 1.20)) * effective / 1000.0 * (
        1.0 + float(cfg.get("gamma_pdc", -0.0043)) * (temp_cell - 25.0)
    )
    pdc = pdc.clip(min=0.0)
    # PVWatts aggregate system loss excludes inverter conversion efficiency.
    pdc *= 1.0 - aggregate_loss
    pac0 = float(cfg.get("pac0_kw", 1.0))
    eta_nom, eta_ref = float(cfg.get("inverter_nominal_efficiency", 0.978)), 0.9637
    inverter_pdc0 = pac0 / eta_nom
    zeta = pdc / inverter_pdc0
    safe = xr.where(zeta > 0.0, zeta, 1.0)
    eta = eta_nom / eta_ref * (-0.0162 * safe - 0.0059 / safe + 0.9858)
    pac = xr.where(pdc > 0.0, eta * pdc, 0.0).clip(min=0.0, max=pac0)
    cf = (pac / pac0).where(~night, 0.0).clip(min=0.0, max=1.0)
    cf = cf.assign_coords(time=np.asarray(interval_end.time.values) - np.timedelta64(1, "h"))
    cf = cf.transpose("time", "latitude", "longitude").astype("float32")
    cf.name = "solar_cf"
    cf.attrs.update({
        "description": "Hourly weather-driven technical solar PV capacity factor",
        "units": "1",
        "capacity_basis": "AC nameplate",
        "system": "fixed tilt, south-facing, generic crystalline silicon",
        "models": "Perez 1990; Martin-Ruiz IAM; NOCT-SAM; PVWatts DC/inverter",
        "solar_model_version": SOLAR_MODEL_VERSION,
        "aggregate_system_loss": aggregate_loss,
        "system_loss_definition": "PVWatts aggregate loss excluding inverter efficiency",
        "causality_rule": "equipment fixed ex ante; each CF uses its own ERA5 interval only",
        "output_time_convention": "hour interval start",
    })
    return cf
