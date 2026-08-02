from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

import main as pipeline


ROOT = Path(__file__).resolve().parents[1]


def _write_cube(path, times, variables):
    latitude, longitude = [24.0, 24.25], [-125.0, -124.75]
    shape = (len(times), 2, 2)
    ds = xr.Dataset(
        {name: (("time", "latitude", "longitude"), np.full(shape, value)) for name, value in variables.items()},
        coords={"time": times, "latitude": latitude, "longitude": longitude},
    )
    ds.to_netcdf(path)


def test_unified_pipeline_names_and_alignment(tmp_path, monkeypatch):
    wind_target = tmp_path / "data" / "wind" / "target"
    wind_reference = tmp_path / "data" / "wind" / "reference"
    solar = tmp_path / "data" / "solar"
    for directory in (wind_target, wind_reference, solar):
        directory.mkdir(parents=True)
    output_times = pd.date_range("2020-01-01", periods=2, freq="h")
    _write_cube(
        wind_target / "target.nc", output_times,
        {"u100": 7.0, "v100": 1.0, "t2m": 280.0, "sp": 100000.0, "d2m": 275.0},
    )
    _write_cube(
        wind_reference / "reference.nc", pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h"),
        {"u10": 5.0, "v10": 0.5, "u100": 7.0, "v100": 1.0, "t2m": 280.0, "sp": 100000.0, "d2m": 275.0},
    )
    _write_cube(
        solar / "solar.nc", pd.date_range("2020-01-01 01:00", periods=2, freq="h"),
        {"ssrd": 1_800_000.0, "fdir": 1_200_000.0, "t2m": 285.0, "u10": 2.0, "v10": 1.0, "sp": 100000.0},
    )
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    config["data"]["wind_target"] = str(wind_target)
    config["data"]["wind_reference"] = str(wind_reference)
    config["data"]["solar"] = str(solar)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(pipeline, "_check_load_inputs", lambda config, years: (Path("oedi"), Path("boundary"), [Path("population")]))
    monkeypatch.setattr(pipeline, "canonical_us_mask", lambda lat, lon, boundary: np.ones((len(lat), len(lon)), dtype=bool))

    def fake_load(output, times, output_latitude, output_longitude, *args, **kwargs):
        values = np.ones((len(times), len(output_latitude), len(output_longitude)), dtype="float32")
        xr.Dataset(
            {
                "load_mw": (("time", "latitude", "longitude"), values),
                "us_mask": (("latitude", "longitude"), np.ones(values.shape[1:], dtype="uint8")),
            },
            coords={"time": times, "latitude": output_latitude, "longitude": output_longitude},
        ).to_netcdf(output)
        return output

    monkeypatch.setattr(pipeline, "write_load_netcdf", fake_load)
    outputs = pipeline.run(Namespace(
        config=str(config_path), start_time="2020-01-01 00:00", end_time="2020-01-01 01:00",
        lat_min=24.0, lat_max=24.25, lon_min=-125.0, lon_max=-124.75,
        output_dir=str(tmp_path / "outputs"), overwrite=False, dry_run=False,
    ))
    assert outputs["wind"].name == "wind_cf_2020_2020.nc"
    assert outputs["solar"].name == "solar_cf_2020_2020.nc"
    assert outputs["load"].name == "load_field_2020_2020.nc"
    for path in outputs.values():
        assert path.exists()
    with xr.open_dataset(outputs["solar"]) as solar_output:
        assert solar_output.attrs["solar_model_version"] == "0.2.0"
        assert solar_output.attrs["solar_aggregate_system_loss"] == 0.14
        assert solar_output.solar_cf.attrs["aggregate_system_loss"] == 0.14


def test_cli_defaults_to_2020_q1():
    args = pipeline.build_parser().parse_args([])
    assert args.start_time == "2020-01-01"
    assert args.end_time == "2020-03-31"
