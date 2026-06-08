"""
Copernicus DEM GLO-30 access (elevation) -- AWS Open Data, no authentication.

Bucket s3://copernicus-dem-30m (eu-central-1), Cloud Optimized GeoTIFFs, 30 m.
GOTCHA (verified): GLO-30 filenames use code COG_10 (10 arc-seconds). The "30m" is
only the bucket name; using COG_30 silently fetches GLO-90 (90 m). Tiles are 1deg x 1deg
named by their SW (lower-left) corner -> floor coordinates to pick the tile.

rasterio is imported lazily so the URL/tile helpers stay dependency-free and testable.
"""
from __future__ import annotations

import math
import os
import urllib.request
from collections import defaultdict

DEM_BASE = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"

# (lat, lon) -- WGS84 elevation point; matches the order cost/gpx use.
LatLon = tuple[float, float]


def _tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def tile_url(lat_floor: int, lon_floor: int) -> str:
    name = _tile_name(lat_floor, lon_floor)
    return f"{DEM_BASE}/{name}/{name}.tif"


def cop_dem_url(lat: float, lon: float) -> str:
    """URL of the tile containing (lat, lon)."""
    return tile_url(math.floor(lat), math.floor(lon))


def tiles_for_bbox(min_lat: float, min_lon: float, max_lat: float, max_lon: float) -> list[tuple[int, int]]:
    """1deg tile corners covering the box (inclusive)."""
    return [
        (la, lo)
        for la in range(math.floor(min_lat), math.floor(max_lat) + 1)
        for lo in range(math.floor(min_lon), math.floor(max_lon) + 1)
    ]


def download_tiles(tiles: list[tuple[int, int]], dest_dir: str, skip_existing: bool = True) -> dict[tuple[int, int], str]:
    """Anonymously download the given DEM tiles. Returns {(lat,lon): local_path}."""
    os.makedirs(dest_dir, exist_ok=True)
    paths: dict[tuple[int, int], str] = {}
    for la, lo in tiles:
        dst = os.path.join(dest_dir, _tile_name(la, lo) + ".tif")
        if not (skip_existing and os.path.exists(dst)):
            urllib.request.urlretrieve(tile_url(la, lo), dst)  # no credentials needed
        paths[(la, lo)] = dst
    return paths


def fabdem_tile_relpath(lat_floor: int, lon_floor: int) -> str:
    """Bare-earth FABDEM 1deg tile filename (forests + buildings removed)."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}{ew}{abs(lon_floor):03d}_FABDEM_V1-2.tif"


def ensure_fabdem(min_lat, min_lon, max_lat, max_lon, dem_dir,
                  zip_name: str = "N40E010-N50E020_FABDEM_V1-2.zip") -> "DEMSampler":
    """Extract the FABDEM 1deg tiles for the bbox from the block zip, return a sampler."""
    import zipfile

    tiles = tiles_for_bbox(min_lat, min_lon, max_lat, max_lon)
    needed = [fabdem_tile_relpath(la, lo) for la, lo in tiles]
    missing = [t for t in needed if not os.path.exists(os.path.join(dem_dir, t))]
    if missing:
        zp = os.path.join(dem_dir, zip_name)
        if not os.path.exists(zp):
            raise RuntimeError(f"FABDEM block zip not found: {zp}")
        with zipfile.ZipFile(zp) as z:
            members = {os.path.basename(n): n for n in z.namelist()}
            for t in missing:
                if t not in members:
                    raise RuntimeError(f"FABDEM tile {t} not present in {zip_name}")
                with z.open(members[t]) as s, open(os.path.join(dem_dir, t), "wb") as d:
                    d.write(s.read())
    return DEMSampler(dem_dir, namer=fabdem_tile_relpath)


class DEMSampler:
    """Sample elevation, routing each point to its 1deg tile (open handles cached).

    namer(lat_floor, lon_floor) -> relative tile path under tile_dir. Defaults to the
    Copernicus flat-file naming; pass fabdem_tile_relpath for FABDEM.
    """

    def __init__(self, tile_dir: str, namer=None):
        self.tile_dir = tile_dir
        self.namer = namer or (lambda la, lo: _tile_name(la, lo) + ".tif")
        self._ds: dict[tuple[int, int], object] = {}

    def _dataset(self, lat_floor: int, lon_floor: int):
        import rasterio  # lazy: keeps URL helpers importable without GDAL

        key = (lat_floor, lon_floor)
        if key not in self._ds:
            path = os.path.join(self.tile_dir, self.namer(*key))
            self._ds[key] = rasterio.open(path)
        return self._ds[key]

    def _clean(self, ds, value) -> float | None:
        nd = ds.nodata
        if nd is not None and value == nd:
            return None
        return float(value)

    def sample(self, lat: float, lon: float) -> float | None:
        ds = self._dataset(math.floor(lat), math.floor(lon))
        return self._clean(ds, next(ds.sample([(lon, lat)]))[0])  # x=lon, y=lat

    def sample_many(self, points: list[LatLon]) -> list[float | None]:
        """Batch-sample, grouped by tile to minimize raster reads. Preserves order."""
        groups: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
        for i, (lat, lon) in enumerate(points):
            groups[(math.floor(lat), math.floor(lon))].append((i, lon, lat))
        out: list[float | None] = [None] * len(points)
        for key, items in groups.items():
            ds = self._dataset(*key)
            coords = [(lon, lat) for _, lon, lat in items]
            for (idx, _, _), val in zip(items, ds.sample(coords)):
                out[idx] = self._clean(ds, val[0])
        return out

    def close(self) -> None:
        for ds in self._ds.values():
            ds.close()
        self._ds.clear()
