import numpy as np
import pandas as pd
import xarray as xr

from src.validation import validate_aligned_outputs


def test_three_outputs_share_exact_axes_and_mask(tmp_path):
    times = pd.date_range("2020-01-01", periods=2, freq="h")
    lat, lon = np.asarray([24.0, 24.25]), np.asarray([-125.0, -124.75])
    mask = np.asarray([[1, 0], [1, 1]], dtype="uint8")
    paths = {}
    for kind, variable in {"wind": "wind_cf", "solar": "solar_cf", "load": "load_mw"}.items():
        values = np.full((2, 2, 2), 0.5 if kind != "load" else 10.0, dtype="float32")
        values[:, mask == 0] = np.nan
        ds = xr.Dataset(
            {
                variable: (("time", "latitude", "longitude"), values),
                "us_mask": (("latitude", "longitude"), mask),
            },
            coords={"time": times, "latitude": lat, "longitude": lon},
        )
        path = tmp_path / f"{kind}.nc"
        ds.to_netcdf(path)
        paths[kind] = path
    validate_aligned_outputs(paths, times, lat, lon)

