"""Unified wind CF, solar CF, and load-field preprocessing entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.config import load_config, resolve_project_path
from src.dataset_io import atomic_write_netcdf, discover_netcdf, open_netcdf_directory
from src.load_model import (
    canonical_us_mask,
    find_county_boundary,
    write_load_netcdf,
    _population_path,
)
from src.solar_model import SOLAR_MODEL_VERSION, compute_solar_cf
from src.timegrid import (
    canonical_coordinates,
    hourly_index,
    output_token,
    parse_interval,
    require_exact_cube,
)
from src.validation import validate_aligned_outputs
from src.wind_model import compute_wind_cf, validate_reference


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def _resolve_data_dirs(config):
    data = config["data"]
    return {
        "wind_target": resolve_project_path(config, data["wind_target"]),
        "wind_reference": resolve_project_path(config, data["wind_reference"]),
        "solar": resolve_project_path(config, data["solar"]),
    }


def _wind_inputs(config, dirs, times, latitude, longitude):
    chunks = config["io"]["chunks"]
    target_raw = open_netcdf_directory(dirs["wind_target"], chunks)
    target = require_exact_cube(
        target_raw, times, latitude, longitude, config["wind"]["required_target_vars"]
    )
    reference = open_netcdf_directory(dirs["wind_reference"], chunks)
    required = config["wind"]["required_reference_vars"]
    missing = [name for name in required if name not in reference.data_vars]
    if missing:
        raise ValueError("Wind reference is missing variables: " + ", ".join(missing))
    reference = reference.sel(
        latitude=xr.DataArray(latitude, dims="latitude"),
        longitude=xr.DataArray(longitude, dims="longitude"),
    )[required]
    return target, reference


def _solar_input(config, solar_dir, output_times, latitude, longitude):
    interval_end_times = output_times + pd.Timedelta(hours=1)
    raw = open_netcdf_directory(solar_dir, config["io"]["chunks"])
    return require_exact_cube(
        raw,
        interval_end_times,
        latitude,
        longitude,
        config["solar"]["required_vars"],
    )


def _with_mask(data: xr.DataArray, mask: np.ndarray) -> xr.Dataset:
    mask_da = xr.DataArray(
        mask.astype("uint8"),
        dims=("latitude", "longitude"),
        coords={"latitude": data.latitude, "longitude": data.longitude},
        name="us_mask",
    )
    return xr.Dataset({data.name: data.where(mask_da.astype(bool)), "us_mask": mask_da})


def _check_load_inputs(config, years):
    oedi = resolve_project_path(config, config["data"]["load_oedi"])
    if not oedi.exists():
        raise FileNotFoundError(f"OEDI county load file not found: {oedi}")
    boundary = find_county_boundary(config)
    populations = [_population_path(config, year - 1) for year in years]
    return oedi, boundary, populations


def run(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    start, end = parse_interval(args.start_time, args.end_time)
    times = hourly_index(start, end)
    resolution = float(config["project"].get("resolution_degrees", 0.25))
    latitude, longitude = canonical_coordinates(
        args.lat_min, args.lat_max, args.lon_min, args.lon_max, resolution
    )
    defaults = config["project"]["default_bounds"]
    full_latitude, full_longitude = canonical_coordinates(
        defaults["lat_min"], defaults["lat_max"], defaults["lon_min"], defaults["lon_max"], resolution
    )
    if (
        latitude.min() < full_latitude.min() or latitude.max() > full_latitude.max()
        or longitude.min() < full_longitude.min() or longitude.max() > full_longitude.max()
    ):
        raise ValueError("Requested bounds must stay inside the configured CONUS default domain")

    dirs = _resolve_data_dirs(config)
    for directory in dirs.values():
        discover_netcdf(directory)
    oedi, boundary, populations = _check_load_inputs(config, sorted(set(times.year)))
    wind_target, wind_reference = _wind_inputs(config, dirs, times, latitude, longitude)
    validate_reference(
        wind_target,
        wind_reference,
        str(config["wind"].get("reference_policy", "strictly_historical")),
    )
    solar_input = _solar_input(config, dirs["solar"], times, latitude, longitude)
    mask = canonical_us_mask(latitude, longitude, boundary)

    output_dir = Path(args.output_dir).expanduser().resolve()
    token = output_token(start, end)
    finals = {
        "wind": output_dir / f"wind_cf_{token}.nc",
        "solar": output_dir / f"solar_cf_{token}.nc",
        "load": output_dir / f"load_field_{token}.nc",
    }
    for path in finals.values():
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {path}; pass --overwrite to replace it")

    summary = {
        "start_time": str(start), "end_time": str(end), "hours": len(times),
        "bounds": [args.lat_min, args.lat_max, args.lon_min, args.lon_max],
        "grid": [len(latitude), len(longitude)],
        "wind_target_files": [str(p) for p in discover_netcdf(dirs["wind_target"])],
        "wind_reference_files": [str(p) for p in discover_netcdf(dirs["wind_reference"])],
        "solar_files": [str(p) for p in discover_netcdf(dirs["solar"])],
        "solar_model_version": SOLAR_MODEL_VERSION,
        "solar_aggregate_system_loss": config["solar"]["losses"].get("aggregate_system_loss"),
        "oedi": str(oedi), "county_boundary": str(boundary),
        "population_files": [str(p) for p in populations],
        "outputs": {key: str(path) for key, path in finals.items()},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run passed; inputs, time range, grid, and causality requirements are valid.")
        return finals

    output_dir.mkdir(parents=True, exist_ok=True)
    staged = {key: path.with_name(path.stem + ".staged.nc") for key, path in finals.items()}
    curve = ROOT / "assets" / "nrel_2020atb_4mw_150.csv"
    wind_cf = compute_wind_cf(wind_target, wind_reference, config, curve)
    solar_cf = compute_solar_cf(solar_input, config)
    common_attrs = {
        "preprocessing_project": "integrated wind-solar-load preprocessing",
        "requested_start_time": str(start), "requested_end_time": str(end),
        "grid_resolution_degrees": resolution,
        "alignment": "identical UTC time, latitude, longitude, and US mask",
    }
    wind_ds = _with_mask(wind_cf, mask)
    solar_ds = _with_mask(solar_cf, mask)
    wind_ds.attrs.update(common_attrs)
    solar_ds.attrs.update(common_attrs)
    solar_ds.attrs.update({
        "solar_model_version": SOLAR_MODEL_VERSION,
        "solar_aggregate_system_loss": float(
            config["solar"]["losses"].get("aggregate_system_loss", np.nan)
        ),
        "solar_validation": "EIA-930/EIA-860 2020Q1; coverage-reliable 18-BA energy bias -1.00%",
    })
    atomic_write_netcdf(
        wind_ds, staged["wind"], True, int(config["io"].get("compression_level", 4))
    )
    atomic_write_netcdf(
        solar_ds, staged["solar"], True, int(config["io"].get("compression_level", 4))
    )
    write_load_netcdf(
        staged["load"], times, latitude, longitude, full_latitude, full_longitude,
        config, ROOT / "cache" / "load_weights", True,
    )
    validate_aligned_outputs(staged, times, latitude, longitude)
    for key, final in finals.items():
        if final.exists():
            final.unlink()
        staged[key].replace(final)
    print("Finished and aligned:")
    for path in finals.values():
        print(path)
    return finals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate aligned hourly wind CF, solar CF, and load NetCDF files."
    )
    parser.add_argument(
        "--start_time", default="2020-01-01",
        help="Date or exact UTC hour; default: 2020-01-01.",
    )
    parser.add_argument(
        "--end_time", default="2020-03-31",
        help="Date or exact UTC hour; a date includes 23:00; default: 2020-03-31.",
    )
    parser.add_argument("--lat_min", type=float, default=24.0)
    parser.add_argument("--lat_max", type=float, default=50.0)
    parser.add_argument("--lon_min", type=float, default=-125.0)
    parser.add_argument("--lon_max", type=float, default=-66.25)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output_dir", default=str(ROOT / "outputs"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
