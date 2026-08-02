"""County-constrained, lagged-population load disaggregation on the ERA5 grid."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import resolve_project_path


def _geo_imports():
    try:
        import geopandas as gpd
        import rasterio
        import shapely
        from rasterio.features import geometry_window
        from shapely.geometry import box, mapping
    except ImportError as exc:
        raise ImportError(
            "Load-field generation requires geopandas, rasterio, shapely, and pyogrio. "
            "Install environment.yml before running."
        ) from exc
    return gpd, rasterio, shapely, geometry_window, box, mapping


def find_county_boundary(config: dict) -> Path:
    root = resolve_project_path(config, config["data"]["load_county_boundary"])
    if root.is_file() and root.suffix.lower() == ".shp":
        return root
    candidates = sorted(root.rglob("*.shp")) if root.exists() else []
    preferred = [p for p in candidates if "county" in p.name.lower()]
    chosen = preferred or candidates
    if not chosen:
        raise FileNotFoundError(f"No county shapefile found under: {root}")
    return chosen[0]


def read_counties(path: Path):
    gpd, _, _, _, _, _ = _geo_imports()
    counties = gpd.read_file(path)
    if counties.crs is None:
        raise ValueError("County boundary has no CRS")
    counties = counties.to_crs(4326).copy()
    counties.geometry = counties.geometry.make_valid()
    if "STATEFP" not in counties or "COUNTYFP" not in counties:
        raise ValueError("County boundary must contain STATEFP and COUNTYFP")
    counties["STATEFP"] = counties.STATEFP.astype(str).str.extract(r"(\d+)")[0].str.zfill(2)
    counties["COUNTYFP"] = counties.COUNTYFP.astype(str).str.extract(r"(\d+)")[0].str.zfill(3)
    counties["county_fips"] = counties.STATEFP + counties.COUNTYFP
    counties = counties.loc[counties.geometry.notna() & ~counties.geometry.is_empty].copy()
    if counties.county_fips.duplicated().any():
        raise ValueError("County boundary contains duplicate county FIPS")
    return counties[["county_fips", "geometry"]]


def canonical_us_mask(latitude, longitude, county_boundary: Path) -> np.ndarray:
    _, _, shapely, _, _, _ = _geo_imports()
    counties = read_counties(county_boundary)
    extent = shapely.box(
        float(longitude.min()) - 0.125,
        float(latitude.min()) - 0.125,
        float(longitude.max()) + 0.125,
        float(latitude.max()) + 0.125,
    )
    selected = counties.loc[counties.geometry.intersects(extent)]
    union = selected.geometry.union_all()
    lon2d, lat2d = np.meshgrid(longitude, latitude)
    cells = shapely.box(
        lon2d.ravel() - 0.125,
        lat2d.ravel() - 0.125,
        lon2d.ravel() + 0.125,
        lat2d.ravel() + 0.125,
    )
    return np.asarray(shapely.intersects(cells, union), dtype=bool).reshape(
        len(latitude), len(longitude)
    )


def _population_path(config: dict, population_year: int) -> Path:
    root = resolve_project_path(config, config["data"]["load_population"])
    candidates = sorted([
        path for path in root.rglob("*.tif*")
        if re.search(rf"(?<!\d){population_year}(?!\d)", str(path))
        and path.suffix.lower() in {".tif", ".tiff"}
    ]) if root.exists() else []
    if not candidates:
        raise FileNotFoundError(
            f"Load year {population_year + 1} strictly requires a LandScan {population_year} "
            f"GeoTIFF under {root}"
        )
    return candidates[0]


def _grid_frame(latitude, longitude):
    gpd, _, shapely, _, _, _ = _geo_imports()
    lon2d, lat2d = np.meshgrid(longitude, latitude)
    cells = shapely.box(
        lon2d.ravel() - 0.125,
        lat2d.ravel() - 0.125,
        lon2d.ravel() + 0.125,
        lat2d.ravel() + 0.125,
    )
    return gpd.GeoDataFrame(
        {
            "grid_id": np.arange(cells.size, dtype="int32"),
            "row": np.repeat(np.arange(len(latitude)), len(longitude)),
            "col": np.tile(np.arange(len(longitude)), len(latitude)),
        },
        geometry=cells,
        crs=4326,
    )


def _fractional_population(dataset, geometry) -> float:
    _, rasterio, _, geometry_window, box, mapping = _geo_imports()
    if dataset.crs is None:
        raise ValueError("LandScan raster has no CRS")
    try:
        window = geometry_window(dataset, [mapping(geometry)])
    except rasterio.errors.WindowError:
        return 0.0
    data = dataset.read(1, window=window, masked=True)
    transform = dataset.window_transform(window)
    total = 0.0
    for row, col in zip(*np.where(~np.ma.getmaskarray(data))):
        x0, y0 = transform * (col, row + 1)
        x1, y1 = transform * (col + 1, row)
        pixel = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        intersection = pixel.intersection(geometry)
        if not intersection.is_empty and pixel.area:
            total += float(data[row, col]) * intersection.area / pixel.area
    return total


def _weight_cache_paths(cache_dir: Path, population_year: int):
    prefix = cache_dir / f"conus_025deg_landscan{population_year}"
    return prefix.with_suffix(".npz"), prefix.with_suffix(".json")


def build_or_load_weights(
    config: dict,
    full_latitude: np.ndarray,
    full_longitude: np.ndarray,
    population_year: int,
    cache_dir: Path,
):
    matrix_path, meta_path = _weight_cache_paths(cache_dir, population_year)
    if matrix_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("latitude") == full_latitude.tolist() and meta.get("longitude") == full_longitude.tolist():
            return sparse.load_npz(matrix_path), meta["county_fips"], np.asarray(meta["us_mask"], dtype=bool)

    gpd, rasterio, shapely, _, _, _ = _geo_imports()
    population_path = _population_path(config, population_year)
    boundary_path = find_county_boundary(config)
    counties = read_counties(boundary_path)
    extent = shapely.box(
        float(full_longitude.min()) - 0.125,
        float(full_latitude.min()) - 0.125,
        float(full_longitude.max()) + 0.125,
        float(full_latitude.max()) + 0.125,
    )
    counties = counties.loc[counties.geometry.intersects(extent)].copy()
    grid = _grid_frame(full_latitude, full_longitude)
    intersections = gpd.overlay(counties, grid[["grid_id", "geometry"]], how="intersection", keep_geom_type=False)
    intersections = intersections.loc[~intersections.geometry.is_empty].copy()
    intersections["overlap_area"] = intersections.to_crs(5070).geometry.area
    with rasterio.open(population_path) as raster:
        raster_geometries = intersections.to_crs(raster.crs).geometry
        intersections["population"] = [
            _fractional_population(raster, geometry) for geometry in raster_geometries
        ]
    pop_total = intersections.groupby("county_fips").population.transform("sum")
    area_total = intersections.groupby("county_fips").overlap_area.transform("sum")
    if (area_total <= 0).any():
        raise ValueError("At least one county has zero grid overlap area")
    intersections["weight"] = np.where(
        pop_total > 0,
        intersections.population / pop_total.where(pop_total > 0, 1.0),
        intersections.overlap_area / area_total,
    )
    error = (intersections.groupby("county_fips").weight.sum() - 1.0).abs().max()
    if error > 1e-10:
        raise ValueError(f"County population weights do not sum to one: {error}")
    county_fips = sorted(intersections.county_fips.unique())
    county_index = {fips: index for index, fips in enumerate(county_fips)}
    matrix = sparse.csr_matrix(
        (
            intersections.weight.to_numpy(dtype="float64"),
            (
                intersections.grid_id.to_numpy(dtype="int32"),
                intersections.county_fips.map(county_index).to_numpy(dtype="int32"),
            ),
        ),
        shape=(len(full_latitude) * len(full_longitude), len(county_fips)),
    )
    us_mask = np.zeros(len(full_latitude) * len(full_longitude), dtype=bool)
    us_mask[np.unique(intersections.grid_id.to_numpy(dtype="int32"))] = True
    us_mask = us_mask.reshape(len(full_latitude), len(full_longitude))
    cache_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(matrix_path, matrix)
    meta = {
        "population_year": population_year,
        "population_path": str(population_path),
        "county_boundary": str(boundary_path),
        "latitude": full_latitude.tolist(),
        "longitude": full_longitude.tolist(),
        "county_fips": county_fips,
        "us_mask": us_mask.astype("uint8").tolist(),
        "causality_rule": "population_year = load_year - 1",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return matrix, county_fips, us_mask


def _decode_columns(raw) -> list[str]:
    columns = []
    for value in raw:
        text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
        match = re.search(r"(\d{1,5})$", text)
        if not match:
            raise ValueError(f"Cannot parse county FIPS from HDF5 column: {text}")
        columns.append(match.group(1).zfill(5))
    return columns


def write_load_netcdf(
    output: Path,
    times: pd.DatetimeIndex,
    output_latitude: np.ndarray,
    output_longitude: np.ndarray,
    full_latitude: np.ndarray,
    full_longitude: np.ndarray,
    config: dict,
    cache_dir: Path,
    overwrite: bool,
) -> Path:
    try:
        import netCDF4
        import tables
    except ImportError as exc:
        raise ImportError("Load output requires netCDF4 and tables") from exc
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    oedi_path = resolve_project_path(config, config["data"]["load_oedi"])
    if not oedi_path.exists():
        raise FileNotFoundError(f"OEDI county load file not found: {oedi_path}")
    lat_idx = np.searchsorted(full_latitude, output_latitude)
    lon_idx = np.searchsorted(full_longitude, output_longitude)
    flat_subset = (
        lat_idx[:, None] * len(full_longitude) + lon_idx[None, :]
    ).ravel()
    chunk_hours = int(config["load"].get("chunk_hours", 168))

    with tables.open_file(oedi_path, mode="r") as hdf:
        key = str(config["load"].get("hdf5_key", "/data")).strip("/")
        group = hdf.get_node("/" + key)
        stored_times = pd.to_datetime(group.axis1[:])
        hdf_columns = _decode_columns(group.axis0[:])
        column_lookup = {fips: index for index, fips in enumerate(hdf_columns)}
        positions = stored_times.get_indexer(times)
        if (positions < 0).any():
            missing = times[positions < 0]
            raise ValueError(f"OEDI load is missing requested hours, first={missing[0]}")

        with netCDF4.Dataset(output, "w", format="NETCDF4") as nc:
            nc.createDimension("time", len(times))
            nc.createDimension("latitude", len(output_latitude))
            nc.createDimension("longitude", len(output_longitude))
            time_var = nc.createVariable("time", "i8", ("time",))
            time_var.units = "seconds since 1970-01-01 00:00:00"
            time_var.calendar = "proleptic_gregorian"
            time_var[:] = (times.view("int64") // 1_000_000_000).astype("int64")
            nc.createVariable("latitude", "f8", ("latitude",))[:] = output_latitude
            nc.createVariable("longitude", "f8", ("longitude",))[:] = output_longitude
            load_var = nc.createVariable(
                "load_mw", "f4", ("time", "latitude", "longitude"),
                zlib=True, complevel=int(config["io"].get("compression_level", 4)),
                chunksizes=(min(chunk_hours, len(times)), min(25, len(output_latitude)), min(25, len(output_longitude))),
                fill_value=np.float32(np.nan),
            )
            mask_var = nc.createVariable("us_mask", "u1", ("latitude", "longitude"), zlib=True)
            load_var.units = "MW"
            load_var.cell_methods = "area: sum"
            load_var.long_name = "Gridded hourly electricity load"
            nc.model = "County-constrained lagged-population spatial disaggregation"
            nc.causality_rule = "population_year = load_year - 1"
            nc.grid_alignment = "ERA5 coordinate-centered 0.25-degree cells"

            output_mask = None
            for year in sorted(set(times.year)):
                year_selector = np.where(times.year == year)[0]
                matrix, county_fips, full_mask = build_or_load_weights(
                    config, full_latitude, full_longitude, year - 1, cache_dir
                )
                missing_counties = [fips for fips in county_fips if fips not in column_lookup]
                if missing_counties:
                    raise ValueError(f"OEDI is missing county FIPS: {missing_counties[:10]}")
                column_positions = np.asarray([column_lookup[fips] for fips in county_fips])
                year_mask = full_mask[np.ix_(lat_idx, lon_idx)]
                if output_mask is None:
                    output_mask = year_mask
                    mask_var[:] = year_mask.astype("uint8")
                elif not np.array_equal(output_mask, year_mask):
                    raise ValueError("US mask changed between population years")

                for local_start in range(0, len(year_selector), chunk_hours):
                    output_rows = year_selector[local_start:local_start + chunk_hours]
                    hdf_rows = positions[output_rows]
                    if not np.all(np.diff(hdf_rows) == 1):
                        raise ValueError("OEDI requested hours are not contiguous")
                    raw = np.asarray(
                        group.block0_values[int(hdf_rows[0]):int(hdf_rows[-1]) + 1, :],
                        dtype="float64",
                    )[:, column_positions]
                    full_grid = matrix.dot(raw.T).T
                    source_total = raw.sum(axis=1)
                    target_total = full_grid.sum(axis=1)
                    relative_error = np.abs(target_total - source_total) / np.maximum(
                        np.abs(source_total), np.finfo(float).eps
                    )
                    if relative_error.max(initial=0.0) > 1e-9:
                        raise ValueError(
                            f"Load conservation failed; max relative error={relative_error.max()}"
                        )
                    subset = full_grid[:, flat_subset].reshape(
                        len(output_rows), len(output_latitude), len(output_longitude)
                    )
                    subset[:, ~year_mask] = np.nan
                    load_var[output_rows, :, :] = subset.astype("float32")
    return output
