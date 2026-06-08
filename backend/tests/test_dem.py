"""Exhaustive tests for app.dem: tile naming/URLs, bbox tiling, FABDEM paths,
download/ensure_fabdem (mocked I/O — NO network), and DEMSampler (mostly via a
fake dataset; one real-tile integration sample).

Run standalone: python3 backend/tests/test_dem.py   (URL/tile tests only)
Run via pytest:  .venv/bin/python -m pytest backend/tests/test_dem.py -q
"""
import math
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import dem  # noqa: E402
from app.dem import (  # noqa: E402
    DEMSampler,
    _tile_name,
    cop_dem_url,
    download_tiles,
    ensure_fabdem,
    fabdem_tile_relpath,
    tile_url,
    tiles_for_bbox,
)

# The exact URL verified live (HTTP 200) during research.
VERIFIED = (
    "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/"
    "Copernicus_DSM_COG_10_N45_00_E014_00_DEM/Copernicus_DSM_COG_10_N45_00_E014_00_DEM.tif"
)


# --------------------------------------------------------------------------- #
# _tile_name / tile_url / cop_dem_url
# --------------------------------------------------------------------------- #

def test_matches_verified_url():
    assert cop_dem_url(45.81, 14.50) == VERIFIED  # floors to N45/E014


def test_uses_cog_10_not_30():
    # The #1 gotcha: COG_10 = GLO-30 (30 m); COG_30 = GLO-90 (90 m).
    url = cop_dem_url(45.0, 15.0)
    assert "COG_10" in url and "COG_30" not in url


def test_floor_picks_tile():
    assert "N45_00_E015" in cop_dem_url(45.0, 15.0)
    assert "N45_00_E015" in cop_dem_url(45.999, 15.999)
    assert "N46_00_E016" in cop_dem_url(46.0, 16.0)


def test_negative_hemisphere():
    assert "S01_00_W001" in tile_url(-1, -1)


def test_bbox_six_tiles_for_course():
    tiles = tiles_for_bbox(44.0, 14.4, 46.1, 15.7)
    assert set(tiles) == {
        (44, 14), (44, 15),
        (45, 14), (45, 15),
        (46, 14), (46, 15),
    }
    assert len(tiles) == 6


def test_tile_name_exact_string():
    # Verify full structure of a name, including _00_ separators and DEM suffix.
    assert _tile_name(45, 14) == "Copernicus_DSM_COG_10_N45_00_E014_00_DEM"


def test_tile_name_two_digit_lat_three_digit_lon_padding():
    # lat is 2-digit zero-padded, lon is 3-digit zero-padded.
    assert _tile_name(5, 7) == "Copernicus_DSM_COG_10_N05_00_E007_00_DEM"
    assert _tile_name(0, 0) == "Copernicus_DSM_COG_10_N00_00_E000_00_DEM"


@pytest.mark.parametrize("lat_floor,lon_floor,ns,ew,lat_s,lon_s", [
    (45, 14, "N", "E", "45", "014"),
    (-1, -1, "S", "W", "01", "001"),
    (-46, 15, "S", "E", "46", "015"),
    (46, -120, "N", "W", "46", "120"),
    (0, 0, "N", "E", "00", "000"),       # zero is treated as N/E (>= 0)
])
def test_tile_name_hemispheres_and_padding(lat_floor, lon_floor, ns, ew, lat_s, lon_s):
    name = _tile_name(lat_floor, lon_floor)
    assert name == f"Copernicus_DSM_COG_10_{ns}{lat_s}_00_{ew}{lon_s}_00_DEM"


def test_tile_url_wraps_name_twice():
    name = _tile_name(45, 14)
    assert tile_url(45, 14) == f"{dem.DEM_BASE}/{name}/{name}.tif"


def test_cop_dem_url_floors_fractional_coords():
    # Fractional coords floor down to the SW corner tile.
    assert cop_dem_url(45.999, 14.001) == tile_url(45, 14)
    # Negative fractional floors toward -inf: -0.1 -> -1, so S/W with floor.
    assert cop_dem_url(-0.1, -0.1) == tile_url(-1, -1)


def test_cop_dem_url_negative_floor_direction():
    # -45.5 floors to -46 (toward -inf), not -45.
    assert math.floor(-45.5) == -46
    assert "S46" in cop_dem_url(-45.5, 14.0)


# --------------------------------------------------------------------------- #
# tiles_for_bbox
# --------------------------------------------------------------------------- #

def test_bbox_single_tile():
    tiles = tiles_for_bbox(45.2, 14.3, 45.8, 14.9)
    assert tiles == [(45, 14)]


def test_bbox_inclusive_upper_edge():
    # max coords landing exactly on an integer still include that tile row/col.
    tiles = tiles_for_bbox(45.0, 14.0, 46.0, 15.0)
    assert set(tiles) == {(45, 14), (45, 15), (46, 14), (46, 15)}
    assert len(tiles) == 4


def test_bbox_negative_hemisphere():
    tiles = tiles_for_bbox(-2.5, -1.5, -1.5, -0.5)
    # min_lat=-2.5 -> floor -3; max_lat=-1.5 -> floor -2 -> range(-3, -1) = -3,-2
    # min_lon=-1.5 -> floor -2; max_lon=-0.5 -> floor -1 -> range(-2, 0) = -2,-1
    assert set(tiles) == {(-3, -2), (-3, -1), (-2, -2), (-2, -1)}


def test_bbox_ordering_lat_outer_lon_inner():
    # Comprehension iterates lat (outer) then lon (inner) -> deterministic order.
    tiles = tiles_for_bbox(44.0, 14.0, 45.0, 15.0)
    assert tiles == [(44, 14), (44, 15), (45, 14), (45, 15)]


def test_bbox_degenerate_point():
    # A degenerate (point) box yields exactly the one containing tile.
    assert tiles_for_bbox(45.5, 14.5, 45.5, 14.5) == [(45, 14)]


# --------------------------------------------------------------------------- #
# fabdem_tile_relpath
# --------------------------------------------------------------------------- #

def test_fabdem_relpath_basic():
    assert fabdem_tile_relpath(45, 14) == "N45E014_FABDEM_V1-2.tif"


@pytest.mark.parametrize("la,lo,expected", [
    (45, 14, "N45E014_FABDEM_V1-2.tif"),
    (5, 7, "N05E007_FABDEM_V1-2.tif"),
    (0, 0, "N00E000_FABDEM_V1-2.tif"),
    (-1, -1, "S01W001_FABDEM_V1-2.tif"),
    (-46, 120, "S46E120_FABDEM_V1-2.tif"),
    (46, -120, "N46W120_FABDEM_V1-2.tif"),
])
def test_fabdem_relpath_hemispheres_and_padding(la, lo, expected):
    assert fabdem_tile_relpath(la, lo) == expected


# --------------------------------------------------------------------------- #
# download_tiles (mocked urlretrieve — NO network)
# --------------------------------------------------------------------------- #

def _patch_urlretrieve(monkeypatch):
    """Patch urllib.request.urlretrieve to record (url, dst) calls; touch dst."""
    calls = []

    def fake(url, dst):
        calls.append((url, dst))
        # Emulate a real download creating the file so subsequent skip logic works.
        with open(dst, "wb") as f:
            f.write(b"\x00")
        return dst, None

    monkeypatch.setattr(dem.urllib.request, "urlretrieve", fake)
    return calls


def test_download_tiles_creates_dest_dir_and_downloads_missing(monkeypatch, tmp_path):
    calls = _patch_urlretrieve(monkeypatch)
    dest = tmp_path / "newsub" / "dem"
    assert not dest.exists()

    tiles = [(45, 14), (45, 15)]
    paths = download_tiles(tiles, str(dest))

    assert dest.is_dir()  # makedirs created it
    assert set(paths.keys()) == {(45, 14), (45, 15)}
    for (la, lo), p in paths.items():
        assert p == os.path.join(str(dest), _tile_name(la, lo) + ".tif")
        assert os.path.exists(p)
    # Both missing -> both downloaded; URLs match tile_url.
    assert {c[0] for c in calls} == {tile_url(45, 14), tile_url(45, 15)}
    assert len(calls) == 2


def test_download_tiles_skips_existing_when_skip_existing_true(monkeypatch, tmp_path):
    calls = _patch_urlretrieve(monkeypatch)
    dest = tmp_path / "dem"
    dest.mkdir()
    # Pre-create the (45,14) tile file so it should be skipped.
    existing = dest / (_tile_name(45, 14) + ".tif")
    existing.touch()

    paths = download_tiles([(45, 14), (45, 15)], str(dest), skip_existing=True)

    # Only the missing tile (45,15) was downloaded.
    assert len(calls) == 1
    assert calls[0][0] == tile_url(45, 15)
    # But both paths are returned regardless.
    assert set(paths.keys()) == {(45, 14), (45, 15)}
    assert paths[(45, 14)] == str(existing)


def test_download_tiles_redownloads_when_skip_existing_false(monkeypatch, tmp_path):
    calls = _patch_urlretrieve(monkeypatch)
    dest = tmp_path / "dem"
    dest.mkdir()
    existing = dest / (_tile_name(45, 14) + ".tif")
    existing.touch()

    download_tiles([(45, 14)], str(dest), skip_existing=False)

    # Even though it exists, skip_existing=False forces a re-download.
    assert len(calls) == 1
    assert calls[0][0] == tile_url(45, 14)


def test_download_tiles_empty_list_no_calls(monkeypatch, tmp_path):
    calls = _patch_urlretrieve(monkeypatch)
    dest = tmp_path / "dem"
    paths = download_tiles([], str(dest))
    assert paths == {}
    assert calls == []
    assert dest.is_dir()  # still created the dir


# --------------------------------------------------------------------------- #
# ensure_fabdem (mocked: synthetic zip, NO network)
# --------------------------------------------------------------------------- #

def test_ensure_fabdem_missing_zip_raises(tmp_path):
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    # bbox needs a tile not on disk, and the zip is absent.
    with pytest.raises(RuntimeError, match="block zip not found"):
        ensure_fabdem(45.2, 14.2, 45.2, 14.2, str(dem_dir))


def test_ensure_fabdem_tile_not_in_zip_raises(tmp_path):
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    zip_name = "block.zip"
    zp = dem_dir / zip_name
    # Build a zip that does NOT contain the needed N45E014 tile.
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("N99E099_FABDEM_V1-2.tif", b"junk")

    with pytest.raises(RuntimeError, match="not present in"):
        ensure_fabdem(45.2, 14.2, 45.2, 14.2, str(dem_dir), zip_name=zip_name)


def test_ensure_fabdem_extracts_only_missing(tmp_path):
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    zip_name = "block.zip"
    zp = dem_dir / zip_name

    # bbox 44.2,14.2 -> 46.2,15.2 needs 6 tiles (lat rows 44,45,46 x lon cols 14,15).
    # Pre-place 1 on disk; zip carries only the 5 missing ones (with nested path
    # prefixes to exercise basename matching).
    needed = [fabdem_tile_relpath(la, lo) for (la, lo) in
              tiles_for_bbox(44.2, 14.2, 46.2, 15.2)]
    assert len(needed) == 6
    already = needed[0]
    (dem_dir / already).write_bytes(b"PREEXISTING")

    with zipfile.ZipFile(zp, "w") as z:
        for t in needed[1:]:
            # Nested member path -> ensure_fabdem matches by basename.
            z.writestr(f"subdir/nested/{t}", b"ZIPDATA-" + t.encode())

    sampler = ensure_fabdem(44.2, 14.2, 46.2, 15.2, str(dem_dir), zip_name=zip_name)

    assert isinstance(sampler, DEMSampler)
    assert sampler.tile_dir == str(dem_dir)
    assert sampler.namer is fabdem_tile_relpath
    # Pre-existing tile was NOT overwritten.
    assert (dem_dir / already).read_bytes() == b"PREEXISTING"
    # All other tiles got extracted with their zip content.
    for t in needed[1:]:
        assert (dem_dir / t).read_bytes() == b"ZIPDATA-" + t.encode()


def test_ensure_fabdem_all_present_does_not_open_zip(tmp_path, monkeypatch):
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    # Pre-place all needed tiles on disk; no zip exists at all.
    for (la, lo) in tiles_for_bbox(45.2, 14.2, 45.2, 14.2):
        (dem_dir / fabdem_tile_relpath(la, lo)).write_bytes(b"x")

    # Sabotage ZipFile so any attempt to open the zip would explode.
    import zipfile as _zf

    def boom(*a, **k):
        raise AssertionError("ZipFile should not be opened when all tiles present")

    monkeypatch.setattr(_zf, "ZipFile", boom)

    sampler = ensure_fabdem(45.2, 14.2, 45.2, 14.2, str(dem_dir))
    assert isinstance(sampler, DEMSampler)


# --------------------------------------------------------------------------- #
# DEMSampler — construction & namer
# --------------------------------------------------------------------------- #

def test_sampler_default_namer_is_copernicus():
    s = DEMSampler("/some/dir")
    assert s.namer(45, 14) == _tile_name(45, 14) + ".tif"
    assert s.tile_dir == "/some/dir"
    assert s._ds == {}


def test_sampler_custom_namer_used():
    s = DEMSampler("/some/dir", namer=fabdem_tile_relpath)
    assert s.namer(45, 14) == "N45E014_FABDEM_V1-2.tif"


# --------------------------------------------------------------------------- #
# DEMSampler — _clean / sample / sample_many via a FAKE dataset (no rasterio)
# --------------------------------------------------------------------------- #

class FakeDataset:
    """Minimal stand-in for a rasterio dataset.

    .sample(coords) yields one (value,) tuple per coord; the value is looked up
    from a {(lon,lat): value} map (defaulting to a flat fill). Records coords for
    grouping/order assertions, and whether close() was called.
    """

    def __init__(self, nodata=-9999.0, values=None, fill=100.0):
        self.nodata = nodata
        self._values = values or {}
        self._fill = fill
        self.sampled = []   # list of coord-lists passed to sample()
        self.closed = False

    def sample(self, coords):
        coords = list(coords)
        self.sampled.append(coords)
        for (lon, lat) in coords:
            yield (self._values.get((lon, lat), self._fill),)

    def close(self):
        self.closed = True


def _inject(monkeypatch, mapping):
    """Make DEMSampler._dataset return fakes from `mapping[(lat_floor,lon_floor)]`,
    caching like the real impl. Returns the sampler."""
    s = DEMSampler("/unused")

    def fake_dataset(self, lat_floor, lon_floor):
        key = (lat_floor, lon_floor)
        if key not in self._ds:
            self._ds[key] = mapping[key]
        return self._ds[key]

    monkeypatch.setattr(DEMSampler, "_dataset", fake_dataset)
    return s


def test_clean_nodata_returns_none():
    s = DEMSampler("/unused")
    ds = FakeDataset(nodata=-9999.0)
    assert s._clean(ds, -9999.0) is None


def test_clean_non_nodata_returns_float():
    s = DEMSampler("/unused")
    ds = FakeDataset(nodata=-9999.0)
    v = s._clean(ds, 123)
    assert v == 123.0 and isinstance(v, float)


def test_clean_nodata_is_none_always_float():
    # When ds.nodata is None, even the sentinel-looking value is kept as float.
    s = DEMSampler("/unused")
    ds = FakeDataset(nodata=None)
    v = s._clean(ds, -9999.0)
    assert v == -9999.0 and isinstance(v, float)
    # And a normal value, too.
    assert s._clean(ds, 50) == 50.0


def test_sample_routes_to_correct_tile(monkeypatch):
    ds45_14 = FakeDataset(values={(14.5, 45.5): 321.0})
    ds46_15 = FakeDataset(values={(15.2, 46.7): 999.0})
    s = _inject(monkeypatch, {(45, 14): ds45_14, (46, 15): ds46_15})

    assert s.sample(45.5, 14.5) == 321.0
    assert s.sample(46.7, 15.2) == 999.0
    # Each tile dataset got exactly one sample call with the right (lon,lat) coord.
    assert ds45_14.sampled == [[(14.5, 45.5)]]
    assert ds46_15.sampled == [[(15.2, 46.7)]]


def test_sample_passes_lon_lat_order(monkeypatch):
    # x=lon, y=lat ordering is critical for rasterio.
    ds = FakeDataset(values={(14.25, 45.75): 7.0})
    s = _inject(monkeypatch, {(45, 14): ds})
    assert s.sample(45.75, 14.25) == 7.0
    assert ds.sampled == [[(14.25, 45.75)]]


def test_sample_nodata_returns_none(monkeypatch):
    ds = FakeDataset(nodata=-9999.0, values={(14.5, 45.5): -9999.0})
    s = _inject(monkeypatch, {(45, 14): ds})
    assert s.sample(45.5, 14.5) is None


def test_sample_caches_dataset_handle(monkeypatch):
    ds = FakeDataset(values={(14.5, 45.5): 1.0, (14.6, 45.6): 2.0})
    s = _inject(monkeypatch, {(45, 14): ds})
    s.sample(45.5, 14.5)
    s.sample(45.6, 45.6 and 14.6)
    # Same dataset object reused for the same tile.
    assert s._ds[(45, 14)] is ds


def test_sample_many_groups_by_tile_and_preserves_order(monkeypatch):
    ds45_14 = FakeDataset(values={(14.1, 45.1): 10.0, (14.2, 45.2): 20.0})
    ds46_15 = FakeDataset(values={(15.5, 46.5): 30.0})
    s = _inject(monkeypatch, {(45, 14): ds45_14, (46, 15): ds46_15})

    pts = [
        (45.1, 14.1),  # tile (45,14) -> 10
        (46.5, 15.5),  # tile (46,15) -> 30
        (45.2, 14.2),  # tile (45,14) -> 20
    ]
    out = s.sample_many(pts)
    assert out == [10.0, 30.0, 20.0]  # order preserved despite grouping

    # Tile (45,14) sampled ONCE with both its coords (grouped), in input sub-order.
    assert ds45_14.sampled == [[(14.1, 45.1), (14.2, 45.2)]]
    assert ds46_15.sampled == [[(15.5, 46.5)]]


def test_sample_many_maps_nodata_to_none(monkeypatch):
    ds = FakeDataset(nodata=-9999.0,
                     values={(14.1, 45.1): -9999.0, (14.2, 45.2): 55.0})
    s = _inject(monkeypatch, {(45, 14): ds})
    out = s.sample_many([(45.1, 14.1), (45.2, 14.2)])
    assert out == [None, 55.0]


def test_sample_many_empty_returns_empty(monkeypatch):
    s = _inject(monkeypatch, {})
    assert s.sample_many([]) == []


def test_sample_many_all_floats_are_float_type(monkeypatch):
    ds = FakeDataset(values={(14.5, 45.5): 7})  # int input
    s = _inject(monkeypatch, {(45, 14): ds})
    out = s.sample_many([(45.5, 14.5)])
    assert out == [7.0] and isinstance(out[0], float)


# --------------------------------------------------------------------------- #
# DEMSampler.close
# --------------------------------------------------------------------------- #

def test_close_closes_and_clears(monkeypatch):
    ds45 = FakeDataset()
    ds46 = FakeDataset()
    s = _inject(monkeypatch, {(45, 14): ds45, (46, 15): ds46})
    s.sample(45.5, 14.5)
    s.sample(46.5, 15.5)
    assert len(s._ds) == 2

    s.close()
    assert ds45.closed is True
    assert ds46.closed is True
    assert s._ds == {}


def test_close_idempotent_when_empty():
    s = DEMSampler("/unused")
    s.close()  # nothing open; should not raise
    assert s._ds == {}


# --------------------------------------------------------------------------- #
# Integration — real local FABDEM tile (skips if absent)
# --------------------------------------------------------------------------- #

REAL_FABDEM_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "fabdem")
REAL_TILE = os.path.join(REAL_FABDEM_DIR, "N45E014_FABDEM_V1-2.tif")


@pytest.mark.integration
@pytest.mark.needs_rasterio
def test_real_fabdem_sample_plausible_elevation():
    if not os.path.exists(REAL_TILE):
        pytest.skip(f"real FABDEM tile absent: {REAL_TILE}")
    pytest.importorskip("rasterio")

    s = DEMSampler(REAL_FABDEM_DIR, namer=fabdem_tile_relpath)
    try:
        ele = s.sample(45.5, 14.5)
        assert ele is not None
        assert 0 < ele < 3000, f"implausible elevation {ele}"
        # sample_many must agree with sample for the same point.
        many = s.sample_many([(45.5, 14.5)])
        assert many == [ele]
    finally:
        s.close()


if __name__ == "__main__":
    # Standalone runner for the dependency-free (zero-arg, non-fixture) tests.
    fns = [
        v for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
        and v.__code__.co_argcount == 0
    ]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed (zero-arg only)")
    sys.exit(1 if failed else 0)
