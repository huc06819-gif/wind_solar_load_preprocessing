"""Wind CF model adapted from wind-cf-v02-nrel-main without modifying it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _wind_speed(u, v):
    return np.sqrt(u**2 + v**2)


def _specific_humidity(d2m, sp):
    td_c = d2m - 273.15
    vapor_pressure = 611.2 * np.exp(17.67 * td_c / (td_c + 243.5))
    return (0.622 * vapor_pressure / (sp - 0.378 * vapor_pressure)).clip(min=0.0, max=0.05)


def _air_density(t2m, sp, q, hub_height):
    r_dry, r_vapor, gravity, lapse = 287.05, 461.5, 9.80665, 0.0065
    hub_temperature = t2m - lapse * hub_height
    hub_pressure = sp * (hub_temperature / t2m) ** (gravity / (r_dry * lapse))
    vapor_pressure = q * hub_pressure / (0.622 + 0.378 * q)
    density = (
        (hub_pressure - vapor_pressure) / (r_dry * hub_temperature)
        + vapor_pressure / (r_vapor * hub_temperature)
    )
    return density.clip(min=0.7, max=1.5), hub_temperature


def _standard_wind(speed, density, rho0):
    return speed * (density / rho0) ** (1.0 / 3.0)


def _select_turbine(mean_wind, turbines):
    ordered = sorted(turbines, key=lambda row: row.get("mean_wind_max", np.inf))
    selected = xr.full_like(mean_wind, int(ordered[-1]["class_id"]), dtype="int8")
    for row in reversed(ordered[:-1]):
        selected = xr.where(
            mean_wind < float(row["mean_wind_max"]), int(row["class_id"]), selected
        )
    return selected.astype("int8")


def _load_curve(curve_path: Path):
    frame = pd.read_csv(curve_path)
    required = {"wind_speed_ms", "power_kw"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Power curve is missing columns: {sorted(required - set(frame.columns))}")
    speeds = frame.wind_speed_ms.to_numpy(dtype="float64")
    powers = frame.power_kw.to_numpy(dtype="float64")
    if np.any(np.diff(speeds) <= 0) or powers.max() <= 0:
        raise ValueError("Invalid NREL power curve")
    return speeds, np.clip(powers / powers.max(), 0.0, 1.0)


def _mapped_curve(vstd, turbine, speeds, normalized_power):
    vin, rated, vout = map(float, (turbine["vin"], turbine["vr"], turbine["vout"]))
    ref_vin, ref_rated, ref_vout = 3.0, 9.75, 25.0
    below = ref_vin + (vstd - vin) * (ref_rated - ref_vin) / (rated - vin)
    above = ref_rated + (vstd - rated) * (ref_vout - ref_rated) / (vout - rated)
    mapped = xr.where(vstd <= rated, below, above)
    mapped = xr.where(vstd < vin, ref_vin - 1.0, mapped)
    mapped = xr.where(vstd >= vout, ref_vout + 1.0, mapped)
    return xr.apply_ufunc(
        np.interp,
        mapped,
        kwargs={"xp": speeds, "fp": normalized_power, "left": 0.0, "right": 0.0},
        dask="parallelized",
        output_dtypes=["float64"],
    )


def _smoothed_curve(vstd, turbine, speeds, powers, sigma, points):
    if sigma == 0:
        return _mapped_curve(vstd, turbine, speeds, powers)
    nodes, weights = np.polynomial.hermite.hermgauss(points)
    output = xr.zeros_like(vstd, dtype="float64")
    for node, weight in zip(nodes, weights):
        perturbed = (vstd + np.sqrt(2.0) * sigma * node).clip(min=0.0)
        output += weight / np.sqrt(np.pi) * _mapped_curve(
            perturbed, turbine, speeds, powers
        )
    return output.clip(min=0.0, max=1.0)


def validate_reference(
    target: xr.Dataset,
    reference: xr.Dataset,
    policy: str = "strictly_historical",
) -> tuple[np.datetime64, np.datetime64]:
    target_start = np.asarray(target.time.values).min()
    reference_start = np.asarray(reference.time.values).min()
    reference_end = np.asarray(reference.time.values).max()
    if not reference_end < target_start:
        raise ValueError(
            "Wind reference period must end strictly before target start: "
            f"reference_end={reference_end}, target_start={target_start}"
        )
    if np.unique(reference.time.values).size != reference.sizes["time"]:
        raise ValueError("Wind reference contains duplicate timestamps")
    if policy == "previous_complete_calendar_year":
        target_year = pd.Timestamp(target_start).year
        expected = pd.date_range(
            f"{target_year - 1}-01-01 00:00",
            f"{target_year - 1}-12-31 23:00",
            freq="h",
        ).to_numpy()
        actual = np.asarray(reference.time.values).astype("datetime64[ns]")
        if not np.array_equal(actual, expected):
            raise ValueError(
                "Wind reference policy requires the complete previous calendar year: "
                f"expected={expected[0]}..{expected[-1]} ({len(expected)} hours), "
                f"actual={actual.min()}..{actual.max()} ({len(actual)} records)"
            )
    elif policy != "strictly_historical":
        raise ValueError(f"Unknown wind reference policy: {policy}")
    for coord in ("latitude", "longitude"):
        if not np.array_equal(reference[coord].values, target[coord].values):
            raise ValueError(f"Wind reference and target {coord} coordinates differ")
    return reference_start, reference_end


def compute_wind_cf(
    target: xr.Dataset,
    reference: xr.Dataset,
    config: dict,
    curve_path: Path,
) -> xr.DataArray:
    cfg = config["wind"]
    reference_start, reference_end = validate_reference(
        target, reference, str(cfg.get("reference_policy", "strictly_historical"))
    )
    hub_height = float(cfg.get("hub_height", 100))
    rho0 = float(cfg.get("rho0", 1.225))

    target_speed = _wind_speed(target.u100, target.v100)
    target_q = _specific_humidity(target.d2m, target.sp)
    target_density, hub_temperature = _air_density(
        target.t2m, target.sp, target_q, hub_height
    )
    target_standard = _standard_wind(target_speed, target_density, rho0)

    reference_speed = _wind_speed(reference.u100, reference.v100)
    reference_q = _specific_humidity(reference.d2m, reference.sp)
    reference_density, _ = _air_density(
        reference.t2m, reference.sp, reference_q, hub_height
    )
    reference_mean = _standard_wind(reference_speed, reference_density, rho0).mean("time")
    turbines = cfg["turbines"]
    turbine_class = _select_turbine(reference_mean, turbines)
    speeds, powers = _load_curve(curve_path)

    raw = xr.zeros_like(target_standard, dtype="float64")
    for turbine in turbines:
        curve = _smoothed_curve(
            target_standard,
            turbine,
            speeds,
            powers,
            float(cfg.get("smoothing_sigma_ms", 0.75)),
            int(cfg.get("quadrature_points", 7)),
        )
        raw = xr.where(turbine_class == int(turbine["class_id"]), curve, raw)
    cf = (float(cfg.get("eta_w", 0.855)) * raw).where(
        hub_temperature >= float(cfg.get("low_temp_shutdown_K", 243.15)), 0.0
    )
    cf = cf.clip(min=0.0, max=1.0).transpose("time", "latitude", "longitude")
    cf = cf.astype("float32")
    cf.name = "wind_cf"
    cf.attrs.update({
        "description": "Hourly weather-driven technical wind capacity factor",
        "units": "1",
        "hub_height_m": hub_height,
        "model": "wind-cf-v02 NREL mapped smoothed curve",
        "reference_period_start": str(reference_start),
        "reference_period_end": str(reference_end),
        "causality_rule": "reference_period_end < target_period_start",
    })
    return cf
