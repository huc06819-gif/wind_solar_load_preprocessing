from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import pytest

from src.config import load_config
from src.solar_model import compute_solar_cf
from src.wind_model import compute_wind_cf
from src.wind_model import validate_reference


ROOT = Path(__file__).resolve().parents[1]


def cube(times, variables, latitude=(39.0, 39.25), longitude=(-105.0, -104.75)):
    shape = (len(times), len(latitude), len(longitude))
    return xr.Dataset(
        {name: (("time", "latitude", "longitude"), np.full(shape, value)) for name, value in variables.items()},
        coords={"time": times, "latitude": list(latitude), "longitude": list(longitude)},
    )


def test_wind_uses_strict_historical_reference():
    config = load_config(ROOT / "config.yaml")
    target = cube(
        pd.date_range("2020-01-01", periods=2, freq="h"),
        {"u100": 7.0, "v100": 1.0, "t2m": 280.0, "sp": 100000.0, "d2m": 275.0},
    )
    reference = cube(
        pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h"),
        {"u10": 5.0, "v10": 0.5, "u100": 7.0, "v100": 1.0, "t2m": 280.0, "sp": 100000.0, "d2m": 275.0},
    )
    result = compute_wind_cf(target, reference, config, ROOT / "assets" / "nrel_2020atb_4mw_150.csv").compute()
    assert result.dims == ("time", "latitude", "longitude")
    assert bool(((result >= 0) & (result <= 1)).all())


def test_solar_relabels_interval_end_to_start():
    config = load_config(ROOT / "config.yaml")
    source = cube(
        pd.date_range("2020-06-21 17:00", periods=2, freq="h"),
        {"ssrd": 2_880_000.0, "fdir": 2_160_000.0, "t2m": 298.15, "u10": 2.0, "v10": 1.0, "sp": 85000.0},
    )
    result = compute_solar_cf(source, config).compute()
    assert result.time.values[0] == np.datetime64("2020-06-21T16:00")
    assert bool(((result >= 0) & (result <= 1)).all())
    assert float(result.max()) > 0
    assert result.attrs["solar_model_version"] == "0.2.0"
    assert result.attrs["aggregate_system_loss"] == 0.14


def test_solar_aggregate_loss_reduces_output():
    config = load_config(ROOT / "config.yaml")
    source = cube(
        pd.date_range("2020-06-21 17:00", periods=2, freq="h"),
        {"ssrd": 2_880_000.0, "fdir": 2_160_000.0, "t2m": 298.15,
         "u10": 2.0, "v10": 1.0, "sp": 85000.0},
    )
    optimized = compute_solar_cf(source, config).compute()
    no_system_loss = load_config(ROOT / "config.yaml")
    no_system_loss["solar"]["losses"]["aggregate_system_loss"] = 0.0
    undrated = compute_solar_cf(source, no_system_loss).compute()
    assert float(optimized.max()) < float(undrated.max())


def test_solar_rejects_invalid_aggregate_loss():
    config = load_config(ROOT / "config.yaml")
    config["solar"]["losses"]["aggregate_system_loss"] = 1.0
    source = cube(
        pd.date_range("2020-06-21 17:00", periods=1, freq="h"),
        {"ssrd": 2_880_000.0, "fdir": 2_160_000.0, "t2m": 298.15,
         "u10": 2.0, "v10": 1.0, "sp": 85000.0},
    )
    with pytest.raises(ValueError, match="aggregate_system_loss"):
        compute_solar_cf(source, config)


def test_wind_rejects_reference_overlap():
    target = cube(pd.date_range("2020-01-01", periods=2, freq="h"), {"x": 1.0})
    reference = cube(pd.date_range("2020-01-01", periods=1, freq="h"), {"x": 1.0})
    with pytest.raises(ValueError, match="strictly before"):
        validate_reference(target, reference)


def test_wind_rejects_incomplete_previous_calendar_year():
    target = cube(pd.date_range("2020-01-01", periods=2, freq="h"), {"x": 1.0})
    reference = cube(pd.date_range("2019-01-01", periods=24, freq="h"), {"x": 1.0})
    with pytest.raises(ValueError, match="complete previous calendar year"):
        validate_reference(target, reference, "previous_complete_calendar_year")
