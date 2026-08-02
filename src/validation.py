from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr


def validate_aligned_outputs(paths: dict[str, Path], expected_times, latitude, longitude) -> None:
    expected_vars = {"wind": "wind_cf", "solar": "solar_cf", "load": "load_mw"}
    masks = []
    for kind, path in paths.items():
        with xr.open_dataset(path) as ds:
            if expected_vars[kind] not in ds.data_vars:
                raise ValueError(f"{path} is missing {expected_vars[kind]}")
            if ds[expected_vars[kind]].dims != ("time", "latitude", "longitude"):
                raise ValueError(f"{path} has non-standard dimensions")
            if not np.array_equal(ds.time.values, expected_times.to_numpy()):
                raise ValueError(f"{path} time axis is not aligned")
            if not np.array_equal(ds.latitude.values, latitude):
                raise ValueError(f"{path} latitude axis is not aligned")
            if not np.array_equal(ds.longitude.values, longitude):
                raise ValueError(f"{path} longitude axis is not aligned")
            if "us_mask" not in ds:
                raise ValueError(f"{path} is missing us_mask")
            masks.append(np.asarray(ds.us_mask.values, dtype=bool))
            values = ds[expected_vars[kind]]
            if kind in {"wind", "solar"}:
                valid = values.where(ds.us_mask.astype(bool))
                minimum = float(valid.min(skipna=True))
                maximum = float(valid.max(skipna=True))
                if minimum < -1e-6 or maximum > 1.0 + 1e-6:
                    raise ValueError(f"{path} CF is outside [0, 1]: {minimum}..{maximum}")
    if any(not np.array_equal(masks[0], mask) for mask in masks[1:]):
        raise ValueError("Output US masks are not identical")

