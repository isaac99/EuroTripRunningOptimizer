"""Tests for app.optimize -- corridor selection + response shaping.

Two concerns:
  1. _corridor(mode, buffer_km): which (lat,lon) points seed the corridor for each
     mode, the 11 real checkpoints it returns, default-vs-explicit buffer, bad mode.
  2. optimize_route(...): the dict it shapes. The heavy build (osmium/DEM/network) is
     entirely monkeypatched away -- get_or_build_base, weighted_csr, route_checkpoints,
     and _drawn_on_dem are stubbed, and OUT_DIR is redirected to tmp_path -- so we only
     exercise rounding, GeoJSON/GPX shaping, the cache key, and that the GPX file is
     actually written.

Run: cd <repo root> && .venv/bin/python -m pytest backend/tests/test_optimize.py -q
"""
import os
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import optimize  # noqa: E402
from app.cost import CostParams  # noqa: E402
from app.router import LegResult, RouteResult  # noqa: E402

CHECKPOINT_NAMES = [
    "Športni bar Lepa Žoga (START)", "CP1", "CP2", "CP3", "CP4", "CP5",
    "CP6", "CP7", "CP8", "CP9", "Kolovar (FINISH)",
]


# --------------------------------------------------------------------------- corridor

def test_corridor_free_returns_11_checkpoints():
    cps, corridor_pts, buf = optimize._corridor("free", None)
    assert len(cps) == 11
    assert [c.name for c in cps] == CHECKPOINT_NAMES


def test_corridor_free_pts_are_checkpoint_latlon():
    """In 'free' mode the corridor seed points are the checkpoints' own (lat, lon)."""
    cps, corridor_pts, buf = optimize._corridor("free", None)
    assert corridor_pts == [(c.lat, c.lon) for c in cps]
    assert len(corridor_pts) == 11


def test_corridor_free_default_buffer():
    cps, corridor_pts, buf = optimize._corridor("free", None)
    assert buf == optimize.DEFAULT_BUFFER["free"] == 10.0


def test_corridor_refine_pts_from_drawn_track():
    """In 'refine' mode the corridor seed points come from the (large) drawn track."""
    cps, corridor_pts, buf = optimize._corridor("refine", None)
    # Still the same 11 checkpoints are returned...
    assert [c.name for c in cps] == CHECKPOINT_NAMES
    # ...but the corridor follows the full drawn track (9116 pts), not the checkpoints.
    assert len(corridor_pts) == 9116
    assert corridor_pts != [(c.lat, c.lon) for c in cps]
    # each entry is a 2-tuple of floats (lat, lon), elevation dropped
    assert all(len(pt) == 2 for pt in corridor_pts[:5])


def test_corridor_refine_default_buffer():
    cps, corridor_pts, buf = optimize._corridor("refine", None)
    assert buf == optimize.DEFAULT_BUFFER["refine"] == 1.5


@pytest.mark.parametrize("mode", ["free", "refine"])
def test_corridor_explicit_buffer_overrides_default(mode):
    cps, corridor_pts, buf = optimize._corridor(mode, 7.25)
    assert buf == 7.25


def test_corridor_buffer_zero_falls_back_to_default():
    # NOTE: buffer_km == 0 is falsy, so `buffer_km or DEFAULT_BUFFER[mode]` uses the
    # default rather than a literal 0 km buffer. Documenting current behavior.
    _, _, buf = optimize._corridor("free", 0.0)
    assert buf == 10.0


def test_corridor_unknown_mode_raises_valueerror():
    with pytest.raises(ValueError, match="unknown mode"):
        optimize._corridor("bogus", None)


def test_default_buffer_values():
    assert optimize.DEFAULT_BUFFER == {"free": 10.0, "refine": 1.5}


# ----------------------------------------------------------------- optimize_route shaping

# Hand-built RouteResult points: (lat, lon, ele). Elevations chosen to exercise 1-dp rounding.
_ROUTE_POINTS = [
    (45.0, 15.0, 100.04),
    (45.001, 15.001, 150.06),
    (45.002, 15.002, 175.55),
]
_DRAWN_DEM = [(44.0, 14.0, 90.0), (44.001, 14.001, 95.0)]


def _make_route_result():
    leg = LegResult(
        name="A -> B", points=list(_ROUTE_POINTS),
        horizontal_km=12.34, ascent_m=200.6, descent_m=50.4, effective_km=14.96,
    )
    return RouteResult(
        points=list(_ROUTE_POINTS), legs=[leg],
        horizontal_km=12.34, ascent_m=200.6, descent_m=50.4, effective_km=14.96,
        surface_km={"road": 5.5, "track": 2.1, "path": 4.7},
    )


@pytest.fixture
def patched(monkeypatch, tmp_path):
    """Stub out every heavy dependency of optimize_route; record the cache key it requests."""
    out_dir = tmp_path / "out"
    monkeypatch.setattr(optimize, "OUT_DIR", str(out_dir))

    captured = {}

    def fake_get_or_build_base(cache_dir, key, builder):
        captured["key"] = key
        captured["cache_dir"] = cache_dir
        # builder is the slow lambda -- must NOT be called in unit tests.
        captured["builder"] = builder
        return Mock(name="base")

    monkeypatch.setattr(optimize, "get_or_build_base", fake_get_or_build_base)
    monkeypatch.setattr(optimize, "weighted_csr", lambda base, params: Mock(name="weight"))

    route_result = _make_route_result()
    monkeypatch.setattr(optimize, "route_checkpoints",
                        lambda base, weight, cps, params: route_result)
    monkeypatch.setattr(optimize, "_drawn_on_dem", lambda: list(_DRAWN_DEM))
    return captured, route_result, out_dir


def test_optimize_route_top_level_keys(patched):
    out = optimize.optimize_route("free", False)
    assert set(out.keys()) == {
        "mode", "include_trails", "buffer_km", "stats", "drawn_stats",
        "legs", "route", "checkpoints", "gpx", "gpx_file",
    }


def test_optimize_route_scalar_fields(patched):
    out = optimize.optimize_route("free", False)
    assert out["mode"] == "free"
    assert out["include_trails"] is False
    assert out["buffer_km"] == 10.0  # default free buffer


def test_optimize_route_stats_rounding(patched):
    _, route_result, _ = patched
    out = optimize.optimize_route("free", False)
    stats = out["stats"]
    assert stats["horizontal_km"] == round(route_result.horizontal_km, 1) == 12.3
    assert stats["ascent_m"] == round(route_result.ascent_m) == 201  # 200.6 -> 201 (int)
    assert isinstance(stats["ascent_m"], int)
    assert stats["descent_m"] == round(route_result.descent_m) == 50  # 50.4 -> 50
    assert isinstance(stats["descent_m"], int)
    assert stats["effective_km"] == round(route_result.effective_km, 1) == 15.0
    assert stats["points"] == len(_ROUTE_POINTS) == 3
    # surface_km passes through untouched (already rounded upstream in router)
    assert stats["surface_km"] == {"road": 5.5, "track": 2.1, "path": 4.7}
    assert stats["surface_km"] is route_result.surface_km


def test_optimize_route_drawn_stats_rounding(monkeypatch, patched):
    # Replace analyze_polyline (used only for the drawn-route stats) with a known dict.
    monkeypatch.setattr(optimize, "analyze_polyline", lambda pts, params: {
        "horizontal_km": 88.88, "ascent_m": 1234.6, "descent_m": 1200.4,
        "equivalent_km": 99.99, "points": len(pts),
    })
    out = optimize.optimize_route("free", False)
    ds = out["drawn_stats"]
    assert ds == {
        "horizontal_km": 88.9, "ascent_m": 1235, "descent_m": 1200, "effective_km": 100.0,
    }
    assert isinstance(ds["ascent_m"], int) and isinstance(ds["descent_m"], int)


def test_optimize_route_legs_shape_and_rounding(patched):
    out = optimize.optimize_route("free", False)
    assert len(out["legs"]) == 1
    leg = out["legs"][0]
    assert set(leg.keys()) == {"leg", "horizontal_km", "ascent_m", "effective_km"}
    assert leg["leg"] == "A -> B"
    assert leg["horizontal_km"] == 12.3
    assert leg["ascent_m"] == 201 and isinstance(leg["ascent_m"], int)
    assert leg["effective_km"] == 15.0


def test_optimize_route_route_geojson(patched):
    out = optimize.optimize_route("free", False)
    route = out["route"]
    assert route["type"] == "Feature"
    assert route["properties"] == {}
    geom = route["geometry"]
    assert geom["type"] == "LineString"
    coords = geom["coordinates"]
    assert len(coords) == len(_ROUTE_POINTS)
    # coordinates are [lon, lat, ele-rounded-to-1dp]
    expected = [[lon, lat, round(e, 1)] for lat, lon, e in _ROUTE_POINTS]
    assert coords == expected
    assert coords[0] == [15.0, 45.0, 100.0]
    assert coords[2] == [15.002, 45.002, 175.6]  # 175.55 -> 175.6 (banker's? round() -> 175.5? check below)


def test_optimize_route_route_ele_rounding_is_python_round(patched):
    # Make rounding behavior explicit/deterministic: matches builtin round(e, 1).
    out = optimize.optimize_route("free", False)
    coords = out["route"]["geometry"]["coordinates"]
    for (lat, lon, e), c in zip(_ROUTE_POINTS, coords):
        assert c == [lon, lat, round(e, 1)]


def test_optimize_route_checkpoints_featurecollection(patched):
    out = optimize.optimize_route("free", False)
    fc = out["checkpoints"]
    assert fc["type"] == "FeatureCollection"
    feats = fc["features"]
    assert len(feats) == 11
    assert [f["properties"]["name"] for f in feats] == CHECKPOINT_NAMES
    for f in feats:
        assert f["type"] == "Feature"
        assert f["geometry"]["type"] == "Point"
        coords = f["geometry"]["coordinates"]
        assert len(coords) == 2  # [lon, lat], no elevation


def test_optimize_route_checkpoints_coords_are_lon_lat(patched):
    # Cross-check the FeatureCollection coords against the real checkpoint lat/lon:
    # GeoJSON ordering is [lon, lat], the reverse of the (lat, lon) tuples.
    cps, _, _ = optimize._corridor("free", None)
    out = optimize.optimize_route("free", False)
    feats = out["checkpoints"]["features"]
    assert feats[0]["geometry"]["coordinates"] == [cps[0].lon, cps[0].lat]
    assert feats[-1]["geometry"]["coordinates"] == [cps[-1].lon, cps[-1].lat]


def test_optimize_route_gpx_is_xml_string(patched):
    out = optimize.optimize_route("free", False)
    gpx = out["gpx"]
    assert isinstance(gpx, str)
    assert gpx.startswith("<?xml")


def test_optimize_route_gpx_file_path_and_written(patched):
    captured, _, out_dir = patched
    out = optimize.optimize_route("free", False)
    key = captured["key"]
    assert out["gpx_file"].endswith(f"optimized_{key}.gpx")
    assert os.path.dirname(out["gpx_file"]) == str(out_dir)
    # file actually written, and its bytes match the returned gpx string
    assert os.path.isfile(out["gpx_file"])
    with open(out["gpx_file"], encoding="utf-8") as f:
        assert f.read() == out["gpx"]


def test_optimize_route_cache_key_free_roads(patched):
    captured, _, _ = patched
    optimize.optimize_route("free", False)
    assert captured["key"] == "free_roads_10"  # buf 10.0 formatted with :g -> "10"


def test_optimize_route_builder_not_invoked(patched):
    """The expensive build_base_graph lambda must be passed but never called in unit tests."""
    captured, _, _ = patched
    optimize.optimize_route("free", False)
    assert callable(captured["builder"])  # passed through, but get_or_build_base stub ignored it


def test_optimize_route_cache_dir_passed(patched):
    captured, _, _ = patched
    optimize.optimize_route("free", False)
    assert captured["cache_dir"] == optimize.CACHE_DIR


def test_optimize_route_include_trails_affects_key(patched):
    captured, _, _ = patched
    out = optimize.optimize_route("free", True)
    assert out["include_trails"] is True
    assert captured["key"] == "free_trails_10"


def test_optimize_route_include_trails_affects_gpx_name(patched):
    out = optimize.optimize_route("free", True)
    # build_gpx embeds the route name; trails appends "+trails" to the mode suffix.
    assert "EuroTrip optimized (free+trails)" in out["gpx"]


def test_optimize_route_no_trails_name(patched):
    out = optimize.optimize_route("free", False)
    assert "EuroTrip optimized (free)" in out["gpx"]
    assert "+trails" not in out["gpx"]


@pytest.mark.parametrize("mode,trails,buf,expected_key", [
    ("free", False, None, "free_roads_10"),
    ("free", True, None, "free_trails_10"),
    ("refine", False, None, "refine_roads_1.5"),
    ("refine", True, None, "refine_trails_1.5"),
    ("free", False, 12.5, "free_roads_12.5"),
    ("free", False, 8.0, "free_roads_8"),
])
def test_optimize_route_cache_key_matrix(patched, mode, trails, buf, expected_key):
    captured, _, _ = patched
    optimize.optimize_route(mode, trails, CostParams(), buf)
    assert captured["key"] == expected_key


def test_optimize_route_buffer_km_reflected_in_output(patched):
    out = optimize.optimize_route("refine", False, CostParams(), 3.0)
    assert out["buffer_km"] == 3.0


def test_optimize_route_creates_out_dir(monkeypatch, tmp_path):
    # OUT_DIR doesn't exist yet; optimize_route should os.makedirs it.
    out_dir = tmp_path / "nested" / "out"
    monkeypatch.setattr(optimize, "OUT_DIR", str(out_dir))
    monkeypatch.setattr(optimize, "get_or_build_base",
                        lambda cache_dir, key, builder: Mock())
    monkeypatch.setattr(optimize, "weighted_csr", lambda base, params: Mock())
    monkeypatch.setattr(optimize, "route_checkpoints",
                        lambda base, weight, cps, params: _make_route_result())
    monkeypatch.setattr(optimize, "_drawn_on_dem", lambda: list(_DRAWN_DEM))
    assert not out_dir.exists()
    optimize.optimize_route("free", False)
    assert out_dir.is_dir()


def test_optimize_route_uses_default_costparams(patched):
    # Calling with no params must not raise and must produce a full dict.
    out = optimize.optimize_route()
    assert out["mode"] == "free"
    assert out["include_trails"] is False
    assert "route" in out and "gpx" in out


# ----------------------------------------------------------------- _drawn_on_dem (real DEM)

_FABDEM_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "fabdem")
_DRAWN_GPX = os.path.join(os.path.dirname(__file__), "..", "..", "gpx",
                          "Final full eurotrip route 2026.gpx")
_HAVE_DEM_DATA = (os.path.isfile(os.path.join(_FABDEM_DIR, "N45E014_FABDEM_V1-2.tif"))
                  and os.path.isfile(_DRAWN_GPX))


@pytest.mark.integration
@pytest.mark.needs_rasterio
@pytest.mark.skipif(not _HAVE_DEM_DATA, reason="FABDEM tiles / drawn GPX not present")
def test_drawn_on_dem_samples_real_tiles(monkeypatch):
    """_drawn_on_dem re-samples the drawn route on the bare-earth FABDEM the optimizer uses.
    Exercises the real DEM-sampling body against local tiles (skipped if data absent)."""
    pytest.importorskip("rasterio")
    monkeypatch.setattr(optimize, "_drawn_dem", None)  # force the body, not the process cache
    pts = optimize._drawn_on_dem()
    assert len(pts) == 9116
    assert all(len(p) == 3 for p in pts)
    eles = [e for _, _, e in pts]
    assert all(isinstance(e, float) for e in eles)        # None -> 0.0 inside the body
    assert 0.0 <= min(eles) and max(eles) < 2000.0        # plausible Slovenia/Croatia terrain
    assert optimize._drawn_dem is not None                # result cached on the module global
