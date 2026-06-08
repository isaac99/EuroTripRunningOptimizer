"""Tests for app.route_metrics.leg_geometry -- the route-shape metrics that the
behavioral and golden routing tests assert on. Hand-built polylines with known
shape (straight / L / sawtooth / out-and-back / degenerate) pin every metric.

Pure-Python, no graph build. Run: .venv/bin/python -m pytest backend/tests/test_route_metrics.py -q
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from app.cost import haversine_m  # noqa: E402
from app.route_metrics import leg_geometry, _bearing, _angle_diff  # noqa: E402

LAT = 45.0
DLON = 0.0027            # ~210 m east at lat 45
DLAT = DLON * math.cos(math.radians(LAT))  # ~equal metres north


def _pt(lat, lon):
    return (lat, lon, 100.0)


# --------------------------------------------------------------------------- helpers

def test_angle_diff_wraps():
    assert _angle_diff(350, 10) == pytest.approx(20)
    assert _angle_diff(10, 350) == pytest.approx(-20)
    assert _angle_diff(0, 180) in (180, -180)


def test_bearing_cardinal_directions():
    assert _bearing(45, 15, 45, 15.01) == pytest.approx(90, abs=1)   # east
    assert abs(_bearing(45, 15, 45.01, 15)) < 1                       # north ~0


# --------------------------------------------------------------------------- straight

def test_straight_line_is_unweird():
    pts = [_pt(LAT, 15.0 + i * DLON) for i in range(8)]  # due east
    m = leg_geometry(pts)
    assert m["detour_ratio"] == pytest.approx(1.0, abs=0.01)
    assert m["reversals"] == 0
    assert m["sharp_kinks"] == 0
    assert m["turn_deg_per_km"] < 5
    assert m["backtrack_frac"] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- L-shape

def test_right_angle_L_one_kink_no_reversal():
    # east a, then north b (roughly equal legs): detour ~ sqrt(2), exactly one sharp kink.
    pts = [_pt(LAT, 15.0), _pt(LAT, 15.0 + 5 * DLON), _pt(LAT + 5 * DLAT, 15.0 + 5 * DLON)]
    m = leg_geometry(pts)
    assert m["detour_ratio"] == pytest.approx(math.sqrt(2), abs=0.03)
    assert m["sharp_kinks"] == 1          # the single 90-degree corner
    assert m["reversals"] == 0            # never crosses back over the A->B line
    assert m["backtrack_frac"] == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------------- sawtooth

def test_sawtooth_is_flagged_weird():
    # March east while oscillating north/south around the centerline (endpoints sit on
    # it): the staircase signature -- weaves across the straight line again and again.
    n = 12
    pts = []
    for i in range(n + 1):
        lat = LAT if i in (0, n) else LAT + (DLAT if i % 2 else -DLAT)
        pts.append(_pt(lat, 15.0 + i * DLON))
    m = leg_geometry(pts)
    assert m["reversals"] >= 6             # crosses the centerline many times
    assert m["turn_deg_per_km"] > 150      # densely kinked
    assert m["detour_ratio"] > 1.3         # much longer than the straight shot
    # A straight line over the same span is far cleaner -> metrics genuinely separate them.
    straight = leg_geometry([_pt(LAT, 15.0 + i * DLON) for i in range(n + 1)])
    assert straight["reversals"] == 0
    assert m["reversals"] > straight["reversals"]


# --------------------------------------------------------------------------- backtrack

def test_backtrack_fraction_counts_away_motion():
    # Go east, then partly back west to the final point: some distance is "away".
    pts = [_pt(LAT, 15.0), _pt(LAT, 15.0 + 10 * DLON), _pt(LAT, 15.0 + 4 * DLON)]
    m = leg_geometry(pts)
    # Path = 10 hops east + 6 hops back west = 16 hops; straight-line A->C = 4 hops east.
    assert m["backtrack_frac"] == pytest.approx(6.0 / 16.0, abs=0.02)
    assert m["detour_ratio"] == pytest.approx(16.0 / 4.0, abs=0.05)


# --------------------------------------------------------------------------- degenerate

def test_one_point_returns_zeros():
    m = leg_geometry([_pt(LAT, 15.0)])
    assert m["n_points"] == 1
    assert m["detour_ratio"] is None
    assert m["reversals"] == 0


def test_two_points_is_straight_by_definition():
    m = leg_geometry([_pt(LAT, 15.0), _pt(LAT, 15.0 + DLON)])
    assert m["detour_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert m["turn_deg_per_km"] == 0.0


def test_loop_back_to_start_has_no_detour_ratio():
    # Endpoint == start: straight-line distance ~0, detour undefined (guard, no div-by-zero).
    pts = [_pt(LAT, 15.0), _pt(LAT, 15.0 + DLON), _pt(LAT, 15.0)]
    m = leg_geometry(pts)
    assert m["detour_ratio"] is None
    assert m["length_km"] > 0


def test_length_matches_haversine_sum():
    pts = [_pt(LAT, 15.0 + i * DLON) for i in range(5)]
    expect = sum(haversine_m(LAT, 15.0 + i * DLON, LAT, 15.0 + (i + 1) * DLON) for i in range(4))
    assert leg_geometry(pts)["length_km"] == pytest.approx(expect / 1000.0, rel=1e-9)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
