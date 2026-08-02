"""Download the fixed 2023 Census county-equivalent cartographic boundary."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", default=str(ROOT / "data" / "load" / "boundaries" / "county")
    )
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "cb_2023_us_county_500k.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL) as response, archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(output)
    print(f"County boundary ready: {output}")


if __name__ == "__main__":
    main()

