"""Exhaustive tests for the recon feedback path (app.recon).

Covers the pure-Python parts (_nearest_recon_ele, map_recon_onto, recon_report) and the
graph-dependent reoptimize_with_recon (numpy/scipy, via the shared synthetic BaseGraph helper).

Run via pytest from the repo root:
    .venv/bin/python -m pytest backend/tests/test_recon.py -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from _helpers import line_graph  # noqa: E402
from app.cost import CostParams, haversine_m  # noqa: E402
from app.osm_graph import weighted_csr  # noqa: E402
from app.recon import (  # noqa: E402
    _nearest_recon_ele,
    map_recon_onto,
    recon_report,
    reoptimize_with_recon,
)
from app.router import RouteResult, route_checkpoints  # noqa: E402


# --------------------------------------------------------------------------- geometry helpers
LAT0, LON0 = 45.0, 15.0


def _leg(n=40, step_deg=0.00027):  # ~30 m lat steps
    return [(LAT0 + i * step_deg, LON0) for i in range(n)]


# =========================================================================== _nearest_recon_ele


def test_nearest_returns_within_radius():
    # A single recon point ~30 m away is well within the default 40 m radius.
    rlat = LAT0 + 0.00027
    assert _nearest_recon_ele(LAT0, LON0, [(rlat, LON0, 77.0)], 40.0) == 77.0


def test_nearest_none_when_nothing_in_radius():
    rlat = LAT0 + 0.001  # ~111 m away
    assert _nearest_recon_ele(LAT0, LON0, [(rlat, LON0, 77.0)], 40.0) is None


def test_nearest_empty_recon_returns_none():
    assert _nearest_recon_ele(LAT0, LON0, [], 40.0) is None


def test_nearest_boundary_is_inclusive():
    # Place a recon point at an exact distance d, then set max_dist_m == d: d <= bestd must match.
    rlat = LAT0 + 0.00027
    d = haversine_m(LAT0, LON0, rlat, LON0)
    assert _nearest_recon_ele(LAT0, LON0, [(rlat, LON0, 42.0)], d) == 42.0
    # Just under the distance -> excluded.
    assert _nearest_recon_ele(LAT0, LON0, [(rlat, LON0, 42.0)], d - 1e-6) is None


def test_nearest_picks_closest_of_several_in_range():
    # Three candidates all within range; the closest (middle, +0.00005 lat) must win.
    recon = [
        (LAT0 + 0.0002, LON0, 11.0),
        (LAT0 + 0.00005, LON0, 22.0),  # closest
        (LAT0 + 0.0003, LON0, 33.0),
    ]
    assert _nearest_recon_ele(LAT0, LON0, recon, 100.0) == 22.0


def test_nearest_ignores_out_of_range_keeps_closest_in_range():
    # A far point (out of range) plus a near one: returns the near one, not None.
    recon = [(LAT0 + 1.0, LON0, 999.0), (LAT0 + 0.0001, LON0, 5.0)]
    assert _nearest_recon_ele(LAT0, LON0, recon, 40.0) == 5.0


def test_nearest_zero_radius_only_exact_hit():
    # max_dist_m == 0: only a coincident point (d == 0) qualifies.
    assert _nearest_recon_ele(LAT0, LON0, [(LAT0, LON0, 9.0)], 0.0) == 9.0
    assert _nearest_recon_ele(LAT0, LON0, [(LAT0 + 0.00001, LON0, 9.0)], 0.0) is None


# =========================================================================== map_recon_onto


def test_map_recon_covers_when_aligned():
    pts = [(lat, lon, 100.0) for lat, lon in _leg()]
    recon = [(lat, lon, 100.0) for lat, lon in _leg()]
    mapped = map_recon_onto(pts, recon, max_dist_m=40.0)
    assert all(m is not None for m in mapped)


def test_map_recon_no_coverage_when_far():
    pts = [(lat, lon, 100.0) for lat, lon in _leg()]
    recon = [(lat + 1.0, lon, 100.0) for lat, lon in _leg()]  # ~111 km away
    mapped = map_recon_onto(pts, recon, max_dist_m=40.0)
    assert all(m is None for m in mapped)


def test_map_recon_empty_recon_all_none():
    pts = [(lat, lon, 100.0) for lat, lon in _leg(5)]
    assert map_recon_onto(pts, [], max_dist_m=40.0) == [None] * 5


def test_map_recon_partial_coverage():
    # Recon covers only the first half of the leg -> mix of values and Nones.
    pts = [(lat, lon, 100.0) for lat, lon in _leg(10)]
    recon = [(lat, lon, 100.0) for lat, lon in _leg(10)[:5]]
    mapped = map_recon_onto(pts, recon, max_dist_m=40.0)
    assert mapped[0] is not None and mapped[-1] is None
    assert any(m is None for m in mapped) and any(m is not None for m in mapped)


def test_map_recon_returns_overridden_values():
    # Each recon point carries a distinct elevation that must be returned per-point.
    pts = [(lat, lon, 0.0) for lat, lon in _leg(5)]
    recon = [(lat, lon, float(10 * i)) for i, (lat, lon) in enumerate(_leg(5))]
    mapped = map_recon_onto(pts, recon, max_dist_m=40.0)
    assert mapped == [0.0, 10.0, 20.0, 30.0, 40.0]


def test_map_recon_uses_lat_lon_from_first_two_fields():
    # points may be (lat, lon, ele) -- mapping must read p[0], p[1] regardless of extra fields.
    pts = [(LAT0, LON0, 100.0, "extra")]
    recon = [(LAT0, LON0, 55.0)]
    assert map_recon_onto(pts, recon, max_dist_m=40.0) == [55.0]


# =========================================================================== recon_report (coverage / early return)


def test_report_zero_covered_early_return():
    pts = [(lat, lon, 100.0) for lat, lon in _leg(5)]
    out = recon_report(pts, [], max_dist_m=40.0)
    assert out == {"coverage": 0.0, "covered_points": 0}


def test_report_one_covered_early_return():
    # Exactly one covered point (< 2) -> the short-circuit branch, no stats keys.
    # Wide ~100 m node spacing so a single recon point is within 40 m of just one route point.
    pts = [(LAT0 + i * 0.0009, LON0, 100.0) for i in range(5)]
    recon = [(LAT0, LON0, 50.0)]  # only the first point is within radius
    out = recon_report(pts, recon, max_dist_m=40.0)
    assert out == {"coverage": 0.0, "covered_points": 1}
    assert "mean_vert_error_m" not in out


def test_report_full_coverage_is_one():
    pts = [(lat, lon, 100.0) for lat, lon in _leg()]
    recon = [(lat, lon, 100.0) for lat, lon in _leg()]
    out = recon_report(pts, recon, max_dist_m=40.0)
    assert out["coverage"] == 1.0
    assert out["covered_points"] == len(pts)


def test_report_partial_coverage_fraction():
    # 20 of 40 points covered -> coverage == 0.5 over the FULL point count.
    pts = [(lat, lon, 100.0) for lat, lon in _leg(40)]
    recon = [(lat, lon, 100.0) for lat, lon in _leg(40)[:20]]
    out = recon_report(pts, recon, max_dist_m=40.0)
    # First 20 recon points cover roughly the first 20-21 route points (neighbor within 30 m).
    assert 0.4 < out["coverage"] < 0.6
    assert 0.0 < out["coverage"] < 1.0


# =========================================================================== recon_report (error stats / DEM bias)


def test_recon_report_flags_dem_bias():
    # DEM sees a fat 40 m bump (e.g. tree canopy) that the barometric recon (flat) does not.
    base = _leg()
    dem = []
    for i, (lat, lon) in enumerate(base):
        bump = max(0.0, 40.0 - abs(i - 20) * 5.0)  # triangle, peak +40 at i=20, ~480 m wide
        dem.append((lat, lon, 100.0 + bump))
    recon = [(lat, lon, 100.0) for lat, lon in base]  # measured: actually flat

    r = recon_report(dem, recon, max_dist_m=40.0)
    assert r["coverage"] == 1.0
    assert r["max_vert_error_m"] >= 30.0          # the bump is detected
    assert r["ascent_dem_m"] > 10.0               # DEM invents climb...
    assert r["ascent_recon_m"] < 3.0              # ...the ground is flat
    assert r["effective_km_dem"] > r["effective_km_recon"]  # phantom climb inflated effort


def test_report_mean_and_max_error_on_known_bump():
    # Flat DEM at 100, recon a clean +5 m offset everywhere -> every error is exactly 5 m.
    base = _leg()
    dem = [(lat, lon, 100.0) for lat, lon in base]
    recon = [(lat, lon, 105.0) for lat, lon in base]
    r = recon_report(dem, recon, max_dist_m=40.0)
    assert r["mean_vert_error_m"] == pytest.approx(5.0)
    assert r["max_vert_error_m"] == pytest.approx(5.0)


def test_report_max_error_at_single_spike():
    # Flat DEM; recon has one tall spike -> mean small, max == spike height.
    base = _leg()
    dem = [(lat, lon, 100.0) for lat, lon in base]
    recon = [(lat, lon, 100.0) for lat, lon in base]
    recon[20] = (recon[20][0], recon[20][1], 150.0)  # +50 m spike
    r = recon_report(dem, recon, max_dist_m=40.0)
    assert r["max_vert_error_m"] == pytest.approx(50.0)
    assert r["mean_vert_error_m"] == pytest.approx(50.0 / len(base))


def test_report_none_dem_treated_as_zero():
    # None DEM elevations are coerced to 0.0 before error/analysis.
    base = _leg()
    dem_none = [(lat, lon, None) for lat, lon in base]
    # recon also 0.0 -> zero error (proves None -> 0, not crash / not treated as missing).
    r0 = recon_report(dem_none, [(lat, lon, 0.0) for lat, lon in base], max_dist_m=40.0)
    assert r0["mean_vert_error_m"] == pytest.approx(0.0)
    assert r0["max_vert_error_m"] == pytest.approx(0.0)
    assert r0["ascent_dem_m"] == pytest.approx(0.0)
    # recon 5.0 -> error is 5 everywhere (|0 - 5|), confirming the None->0 substitution.
    r5 = recon_report(dem_none, [(lat, lon, 5.0) for lat, lon in base], max_dist_m=40.0)
    assert r5["mean_vert_error_m"] == pytest.approx(5.0)
    assert r5["max_vert_error_m"] == pytest.approx(5.0)


# =========================================================================== recon_report (tighter hysteresis)


def test_recon_uses_tighter_hysteresis_than_default():
    # The SAME ~3.5 m sustained feature appears in both the DEM and recon profiles.
    # Default params (min_gain_m == 5.0) discard it; recon params (clamped to <= 2.5) bank it.
    base = _leg(40)
    profile = []
    for i, (lat, lon) in enumerate(base):
        e = 100.0 if i < 15 else (103.5 if i < 25 else 100.0)  # +3.5 plateau then back
        profile.append((lat, lon, e))
    r = recon_report(profile, profile, max_dist_m=40.0)
    assert r["ascent_dem_m"] == pytest.approx(0.0)   # below the 5 m default hysteresis
    assert r["ascent_recon_m"] > 3.0                 # banked under the <= 2.5 m recon hysteresis


def test_recon_hysteresis_clamp_is_min_not_override():
    # If params.min_gain_m is already below 2.5, min(params.min_gain_m, 2.5) keeps the smaller
    # value, so DEM and recon analyses use the SAME threshold -> equal ascent.
    base = _leg(40)
    profile = []
    for i, (lat, lon) in enumerate(base):
        e = 100.0 if i < 20 else 101.5  # +1.5 m step
        profile.append((lat, lon, e))
    p = CostParams(min_gain_m=1.0)
    r = recon_report(profile, profile, params=p, max_dist_m=40.0)
    assert r["ascent_dem_m"] > 1.0
    assert r["ascent_recon_m"] == pytest.approx(r["ascent_dem_m"])


def test_report_keys_present_on_full_coverage():
    base = _leg()
    dem = [(lat, lon, 100.0) for lat, lon in base]
    recon = [(lat, lon, 100.0) for lat, lon in base]
    r = recon_report(dem, recon, max_dist_m=40.0)
    expected = {
        "coverage", "covered_points", "mean_vert_error_m", "max_vert_error_m",
        "ascent_dem_m", "ascent_recon_m", "effective_km_dem", "effective_km_recon",
    }
    assert expected <= set(r.keys())


# =========================================================================== reoptimize_with_recon

CPS = [("A", LAT0, LON0), ("B", LAT0, LON0 + 4 * 0.0027)]


def test_reoptimize_empty_recon_equals_plain_route():
    # No recon -> route on the original DEM elevations, identical to a plain route_checkpoints.
    base, _ = line_graph(n=5)
    p = CostParams()
    plain = route_checkpoints(base, weighted_csr(base, p), CPS, p)
    out = reoptimize_with_recon(base, [], CPS, p)
    assert isinstance(out, RouteResult)
    assert out.points == plain.points
    assert out.ascent_m == pytest.approx(plain.ascent_m)
    assert out.descent_m == pytest.approx(plain.descent_m)
    assert out.effective_km == pytest.approx(plain.effective_km)
    assert out.horizontal_km == pytest.approx(plain.horizontal_km)
    assert out.surface_km == plain.surface_km


def test_reoptimize_override_raises_ascent_where_covered():
    # Flat base -> no-recon route has zero ascent. A recon point at the middle node injects a
    # phantom +30 m bump, so the re-optimized route's ascent and effort both rise.
    base, _ = line_graph(n=5)
    p = CostParams()
    no_recon = route_checkpoints(base, weighted_csr(base, p), CPS, p)
    assert no_recon.ascent_m == pytest.approx(0.0)

    n2lon = LON0 + 2 * 0.0027
    recon = [(LAT0, n2lon, 130.0)]  # +30 m at node 2 (coincident -> within any radius)
    out = reoptimize_with_recon(base, recon, CPS, p, radius_m=40.0)
    assert out.points[2][2] == pytest.approx(130.0)   # overridden elevation flows into the route
    assert out.ascent_m > no_recon.ascent_m
    assert out.effective_km > no_recon.effective_km


def test_reoptimize_nodes_outside_radius_keep_dem():
    # DEM ramp 100..140; recon overrides ONLY node 2 (coincident). Others keep their DEM value.
    base, _ = line_graph(n=5, eles=[100.0, 110.0, 120.0, 130.0, 140.0])
    p = CostParams()
    n2lon = LON0 + 2 * 0.0027
    out = reoptimize_with_recon(base, [(LAT0, n2lon, 500.0)], CPS, p, radius_m=40.0)
    eles = [round(pt[2], 1) for pt in out.points]
    assert eles == [100.0, 110.0, 500.0, 130.0, 140.0]


def test_reoptimize_radius_gates_override():
    # A recon point ~30 m off node 2: covered at radius 40 m, ignored at radius 20 m.
    base, _ = line_graph(n=5)
    p = CostParams()
    n2lon = LON0 + 2 * 0.0027
    off_lat = LAT0 + 0.00027  # ~30 m north of node 2
    recon = [(off_lat, n2lon, 130.0)]
    covered = reoptimize_with_recon(base, recon, CPS, p, radius_m=40.0)
    ignored = reoptimize_with_recon(base, recon, CPS, p, radius_m=20.0)
    assert covered.points[2][2] == pytest.approx(130.0)  # 30 m <= 40 m -> overridden
    assert ignored.points[2][2] == pytest.approx(100.0)  # 30 m  > 20 m -> DEM kept
    assert ignored.ascent_m == pytest.approx(0.0)


def test_reoptimize_max_grade_does_not_change_stats_on_single_path():
    # The dz re-clip to +/- max_grade*length is for ROUTING WEIGHTS only. The reported ascent /
    # effective_km come from analyze_polyline on the route POINTS, which carry the raw overridden
    # node elevation (not the clipped dz). On a single-path chain, max_grade is therefore inert
    # in the stats: tightening it from 0.5 to 0.1 leaves ascent/effort identical.
    base, _ = line_graph(n=5)
    p = CostParams()
    n2lon = LON0 + 2 * 0.0027
    recon = [(LAT0, n2lon, 400.0)]
    loose = reoptimize_with_recon(base, recon, CPS, p, radius_m=40.0, max_grade=0.5)
    tight = reoptimize_with_recon(base, recon, CPS, p, radius_m=40.0, max_grade=0.1)
    assert tight.points[2][2] == pytest.approx(400.0)        # raw override lands in the route
    assert tight.ascent_m == pytest.approx(loose.ascent_m)   # despike doesn't touch the stats
    assert tight.effective_km == pytest.approx(loose.effective_km)


def test_reoptimize_dz_reclip_steers_routing_on_diamond():
    # The dz re-clip / override DOES change the chosen line. Diamond: start(0) -> {upper(1),
    # lower(2)} -> end(3). A recon point bumps the upper node to 300 m, making that edge costly,
    # so the re-optimized route takes the flat lower branch (node 2, at lat 44.9995).
    nodes = [
        (LON0, LAT0, 100.0),               # 0 start
        (LON0 + 0.0027, LAT0 + 0.0005, 100.0),   # 1 upper-mid
        (LON0 + 0.0027, LAT0 - 0.0005, 100.0),   # 2 lower-mid
        (LON0 + 0.0054, LAT0, 100.0),            # 3 end
    ]
    edges = [(0, 1), (1, 3), (0, 2), (2, 3)]
    from _helpers import build_base_graph_from
    base = build_base_graph_from(nodes, edges)
    cps = [("A", LAT0, LON0), ("B", LAT0, LON0 + 0.0054)]
    p = CostParams()
    recon = [(LAT0 + 0.0005, LON0 + 0.0027, 300.0)]  # +200 m bump on the upper node
    out = reoptimize_with_recon(base, recon, cps, p, radius_m=40.0)
    mid_lats = [round(pt[0], 4) for pt in out.points]
    assert 44.9995 in mid_lats          # took the lower (flat) branch
    assert 45.0005 not in mid_lats      # avoided the bumped upper node
    assert out.ascent_m == pytest.approx(0.0)


def test_reoptimize_does_not_mutate_base_elevations():
    # reoptimize copies base.ele; the caller's graph must be untouched (slider re-routes reuse it).
    base, _ = line_graph(n=5, eles=[100.0, 110.0, 120.0, 130.0, 140.0])
    before_ele = base.ele.copy()
    before_dz = base.dz.copy()
    n2lon = LON0 + 2 * 0.0027
    reoptimize_with_recon(base, [(LAT0, n2lon, 999.0)], CPS, CostParams())
    assert np.array_equal(base.ele, before_ele)
    assert np.array_equal(base.dz, before_dz)


def test_reoptimize_returns_routeresult_with_legs_and_surface():
    base, _ = line_graph(n=5)
    out = reoptimize_with_recon(base, [], CPS, CostParams())
    assert isinstance(out, RouteResult)
    assert len(out.legs) == len(CPS) - 1
    assert out.legs[0].name == "A -> B"
    assert "path" in out.surface_km
    # The chain is all CAT_PATH (helper default); the whole length lands under 'path'.
    assert out.surface_km["path"] > 0.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
