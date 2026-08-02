from __future__ import annotations

import shutil
from pathlib import Path

import dask
import numpy as np
import xarray as xr

from .timegrid import normalize_dataset


def discover_netcdf(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Data directory does not exist: {directory}")
    files = sorted([*directory.glob("*.nc"), *directory.glob("*.nc4")])
    if not files:
        raise FileNotFoundError(f"No .nc/.nc4 files found under: {directory}")
    return files


def open_netcdf_directory(directory: Path, chunks: dict[str, int]) -> xr.Dataset:
    files = discover_netcdf(directory)
    if len(files) == 1:
        ds = normalize_dataset(xr.open_dataset(files[0], chunks={}))
    else:
        ds = xr.open_mfdataset(
            [str(path) for path in files],
            combine="by_coords",
            preprocess=normalize_dataset,
            coords="minimal",
            compat="override",
            join="exact",
            chunks={},
        )
    if "expver" in ds.dims:
        ds = ds.ffill("expver").isel(expver=-1, drop=True)
    existing = {name: int(size) for name, size in chunks.items() if name in ds.dims}
    return ds.chunk(existing) if existing else ds


def atomic_write_netcdf(
    ds: xr.Dataset, output: Path, overwrite: bool, compression_level: int = 4
) -> Path:
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output}; pass --overwrite to replace it")
        if output.is_dir():
            shutil.rmtree(output)
        else:
            output.unlink()
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        if temporary.is_dir():
            shutil.rmtree(temporary)
        else:
            temporary.unlink()
    encoding = {
        name: {"zlib": True, "complevel": compression_level, "dtype": "float32"}
        for name in ds.data_vars
        if np.issubdtype(ds[name].dtype, np.floating)
    }
    with dask.config.set(scheduler="single-threaded"):
        ds.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.rename(output)
    return output

