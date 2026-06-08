"""Exhaustive tests for the effort cost model (app.cost).

Covers haversine_m, CostParams locked defaults/immutability, _descent_credit_scale,
segment_equivalent_distance (scalar) and its vectorized twin, _moving_average,
_resample_profile, _gain_loss, and analyze_polyline incl. the headline
density-invariance correctness claim.

Run: python3 backend/tests/test_cost.py  (or, canonically, pytest).
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import app.cost as cost  # noqa: E402
from app.cost import (  # noqa: E402
    EARTH_RADIUS_M,
    CostParams,
    analyze_polyline,
    haversine_m,
    segment_equivalent_distance,
    segment_equivalent_distance_array,
)

P = CostParams()


# ---------------------------------------------------------------------------
# Existing tests (kept verbatim)
# ---------------------------------------------------------------------------
def test_flat_segment_is_just_horizontal():
    assert segment_equivalent_distance(1000.0, 0.0, P) == 1000.0


def test_uphill_rule_100m_climb_equals_1km():
    # 100 m of climb over 1 km horizontal => +1 km equivalent (2 km total).
    assert segment_equivalent_distance(1000.0, 100.0, P) == 2000.0
    # The climb itself contributes exactly 10x its height regardless of horizontal.
    assert segment_equivalent_distance(0.0001, 100.0, P) == 0.0001 + 1000.0


def test_moderate_descent_gets_credit():
    # 10% descent (<= gentle 10%) => full credit of downhill_factor(1.5) * 100 = 150 m off.
    eq = segment_equivalent_distance(1000.0, -100.0, P)
    assert math.isclose(eq, 850.0, rel_tol=1e-9)


def test_descent_neutral_at_penalty_threshold():
    # 25% descent: past the credit-zero grade (20%) but at the penalty threshold (25%) => just horizontal.
    eq = segment_equivalent_distance(400.0, -100.0, P)  # 100/400 = 25% grade
    assert math.isclose(eq, 400.0, rel_tol=1e-9)


def test_very_steep_descent_is_penalized():
    # 100% grade descent => no credit AND a braking penalty => costs MORE than flat (Strava GAP / quad damage).
    eq = segment_equivalent_distance(100.0, -100.0, P)
    assert eq > 100.0


def test_segment_cost_always_positive():
    # No combination should produce a non-positive cost (Dijkstra safety).
    for h in (1.0, 50.0, 1000.0):
        for dz in (-500.0, -100.0, -10.0, 0.0, 10.0, 100.0, 500.0):
            assert segment_equivalent_distance(h, dz, P) > 0


def test_no_negative_cycle_over_hill():
    # Climb H then descend H over equal horizontal: net equivalent must exceed
    # the flat-only distance (uphill penalty always outweighs downhill credit).
    h, H = 1000.0, 80.0  # 8% grade, well inside gentle band
    up = segment_equivalent_distance(h, H, P)
    down = segment_equivalent_distance(h, -H, P)
    assert up + down > 2 * h


def test_haversine_known_distance():
    # ~1 deg of latitude is ~111 km.
    d = haversine_m(45.0, 15.0, 46.0, 15.0)
    assert 110_000 < d < 112_000


def test_analyze_polyline_flat_line():
    pts = [(45.0, 15.0, 100.0), (45.0, 15.01, 100.0), (45.0, 15.02, 100.0)]
    r = analyze_polyline(pts, P)
    assert r["ascent_m"] == 0.0 and r["descent_m"] == 0.0
    assert math.isclose(r["equivalent_km"], r["horizontal_km"], rel_tol=1e-9)


def test_analyze_polyline_climb_adds_equivalent():
    pts = [(45.0, 15.0, 0.0), (45.0, 15.0, 0.0), (45.001, 15.0, 200.0), (45.002, 15.0, 200.0)]
    r = analyze_polyline(pts, P)
    assert r["ascent_m"] > 0
    assert r["equivalent_km"] > r["horizontal_km"]  # climb inflates effort


# ---------------------------------------------------------------------------
# haversine_m
# ---------------------------------------------------------------------------
def test_haversine_zero_distance():
    assert haversine_m(45.0, 15.0, 45.0, 15.0) == 0.0
    assert haversine_m(-12.3, 100.0, -12.3, 100.0) == 0.0


def test_haversine_symmetry():
    a = haversine_m(45.0, 15.0, 46.0, 16.0)
    b = haversine_m(46.0, 16.0, 45.0, 15.0)
    assert a == b


def test_haversine_one_degree_latitude_is_111km():
    # A degree of latitude is constant everywhere ~= R * (pi/180).
    expected = EARTH_RADIUS_M * math.radians(1.0)
    assert math.isclose(haversine_m(0.0, 0.0, 1.0, 0.0), expected, rel_tol=1e-9)
    assert math.isclose(haversine_m(45.0, 0.0, 46.0, 0.0), expected, rel_tol=1e-9)
    assert math.isclose(expected, 111_194.9, rel_tol=1e-4)


def test_haversine_longitude_shrinks_with_latitude():
    # A longitude span at latitude L scales ~ cos(L) vs the equator. Use a small step so the
    # cos(lat) factorization is tight (over a full degree the great-circle geometry deviates).
    eq = haversine_m(0.0, 0.0, 0.0, 0.01)
    at60 = haversine_m(60.0, 0.0, 60.0, 0.01)
    assert math.isclose(at60, 0.5 * eq, rel_tol=1e-6)  # cos(60) = 0.5
    # equator longitude degree equals a latitude degree
    assert math.isclose(haversine_m(0.0, 0.0, 0.0, 1.0), haversine_m(0.0, 0.0, 1.0, 0.0), rel_tol=1e-9)


def test_haversine_east_west_smaller_than_north_south_at_high_lat():
    # At 45 deg, 1 deg of lon (~78.6 km) is shorter than 1 deg of lat (~111 km).
    ew = haversine_m(45.0, 0.0, 45.0, 1.0)
    ns = haversine_m(45.0, 0.0, 46.0, 0.0)
    assert ew < ns
    assert math.isclose(ew, 78_626.0, rel_tol=1e-3)


def test_haversine_small_distance_matches_flat_earth():
    # Over ~tens of metres, a meridian step ~= R * dphi (flat approximation).
    d = haversine_m(45.0, 15.0, 45.0001, 15.0)
    expected = EARTH_RADIUS_M * math.radians(0.0001)
    assert math.isclose(d, expected, rel_tol=1e-6)
    assert 11.0 < d < 11.2  # ~11.1 m


# ---------------------------------------------------------------------------
# CostParams: locked-model defaults + immutability
# ---------------------------------------------------------------------------
def test_cost_params_locked_defaults():
    assert P.uphill_factor == 10.0
    assert P.downhill_factor == 1.5
    assert P.gentle_grade == 0.10
    assert P.steep_grade == 0.20
    assert P.descent_penalty_grade == 0.25
    assert P.descent_penalty_factor == 1.5
    assert P.min_factor == 0.25
    assert P.resample_m == 30.0
    assert P.smooth_m == 90.0
    assert P.min_gain_m == 5.0


def test_cost_params_other_documented_defaults():
    # Remaining tunables that round out the locked config.
    assert P.smoothing_window == 5
    assert P.avoid_big_roads == 1.5
    assert P.prefer_trails == 1.0


def test_cost_params_is_frozen():
    with pytest.raises(Exception):  # dataclasses.FrozenInstanceError (subclass of Exception)
        P.uphill_factor = 5.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# _descent_credit_scale
# ---------------------------------------------------------------------------
def test_descent_credit_scale_full_at_or_below_gentle():
    assert cost._descent_credit_scale(0.0, P) == 1.0
    assert cost._descent_credit_scale(0.05, P) == 1.0
    assert cost._descent_credit_scale(P.gentle_grade, P) == 1.0  # boundary inclusive


def test_descent_credit_scale_zero_at_or_above_steep():
    assert cost._descent_credit_scale(P.steep_grade, P) == 0.0  # boundary inclusive
    assert cost._descent_credit_scale(0.30, P) == 0.0
    assert cost._descent_credit_scale(5.0, P) == 0.0


@pytest.mark.parametrize(
    "steepness, expected",
    [
        (0.15, 0.5),    # exact midpoint
        (0.125, 0.75),  # quarter in
        (0.175, 0.25),  # three-quarters in
    ],
)
def test_descent_credit_scale_linear_interior(steepness, expected):
    assert math.isclose(cost._descent_credit_scale(steepness, P), expected, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# segment_equivalent_distance (scalar)
# ---------------------------------------------------------------------------
def test_segment_zero_or_negative_horizontal_is_zero():
    assert segment_equivalent_distance(0.0, 50.0, P) == 0.0
    assert segment_equivalent_distance(-5.0, -50.0, P) == 0.0
    assert segment_equivalent_distance(0.0, 0.0, P) == 0.0


def test_segment_uphill_exact_formula():
    # h + uphill_factor * dz
    assert segment_equivalent_distance(500.0, 25.0, P) == 500.0 + 10.0 * 25.0


def test_segment_uphill_climb_term_independent_of_horizontal():
    # The climb contribution (equiv - h) is purely uphill_factor*dz, regardless of h.
    for h in (0.001, 1.0, 100.0, 10_000.0):
        eq = segment_equivalent_distance(h, 40.0, P)
        assert math.isclose(eq - h, 10.0 * 40.0, rel_tol=1e-9)


def test_segment_full_credit_descent_within_gentle():
    # 5% grade (< gentle 10%) => full credit: h - downhill_factor*descent.
    eq = segment_equivalent_distance(2000.0, -100.0, P)  # 100/2000 = 5%
    assert math.isclose(eq, 2000.0 - 1.5 * 100.0, rel_tol=1e-9)


def test_segment_credit_ramps_between_gentle_and_steep():
    # 15% grade: scale = 0.5 => credit = 1.5 * descent * 0.5.
    h, descent = 1000.0, 150.0  # 150/1000 = 15%
    eq = segment_equivalent_distance(h, -descent, P)
    expected = h - 1.5 * descent * 0.5
    assert math.isclose(eq, expected, rel_tol=1e-9)
    # Credit (h - eq) sits strictly between full-credit (gentle band) and zero-credit (>= steep)
    # for the SAME descent over the SAME horizontal -- it's the credit *scale* that ramps.
    full_credit = 1.5 * descent          # would apply if grade <= gentle
    ramped_credit = h - eq
    assert 0.0 < ramped_credit < full_credit
    assert math.isclose(ramped_credit, full_credit * 0.5, rel_tol=1e-9)


def test_segment_descent_at_penalty_grade_is_neutral():
    # At exactly descent_penalty_grade (25%): no credit (>steep), zero penalty (max(0, .)=0).
    eq = segment_equivalent_distance(400.0, -100.0, P)
    assert math.isclose(eq, 400.0, rel_tol=1e-9)


def test_segment_very_steep_descent_costs_more_than_flat():
    # 50% grade descent: penalty kicks in beyond 25%.
    h, descent = 200.0, 100.0  # 50% grade
    eq = segment_equivalent_distance(h, -descent, P)
    expected = h + 1.5 * descent * (0.5 - 0.25)  # no credit (scale 0), only penalty
    assert math.isclose(eq, expected, rel_tol=1e-9)
    assert eq > h


def test_segment_min_factor_floor_binds_for_extreme_credit():
    # With default params the floor never binds (max credit ~0.15h). It DOES bind when the
    # downhill credit is tuned up: downhill_factor=10 over a gentle 10% grade fully cancels h.
    p = CostParams(downhill_factor=10.0)
    eq = segment_equivalent_distance(1000.0, -100.0, p)  # 10% grade, credit=10*100=1000 -> raw 0
    assert math.isclose(eq, p.min_factor * 1000.0, rel_tol=1e-12)  # floored at 250
    assert eq > 0.0


def test_segment_strict_positivity_grid():
    grid_h = (0.5, 1.0, 7.3, 50.0, 500.0, 5000.0)
    grid_dz = (-5000.0, -800.0, -250.0, -100.0, -30.0, -5.0, -0.1, 0.0, 0.1, 5.0, 100.0, 800.0)
    for h in grid_h:
        for dz in grid_dz:
            assert segment_equivalent_distance(h, dz, P) > 0.0


# ---------------------------------------------------------------------------
# segment_equivalent_distance_array  (must mirror scalar exactly)
# ---------------------------------------------------------------------------
_PARITY_PARAMS = [CostParams(), CostParams(downhill_factor=10.0)]


@pytest.mark.parametrize("p", _PARITY_PARAMS, ids=["default", "df10-floor"])
@pytest.mark.parametrize("h", [0.0, -3.0, 0.5, 50.0, 400.0, 1000.0, 5000.0])
@pytest.mark.parametrize("dz", [-800.0, -250.0, -150.0, -100.0, -30.0, -5.0, 0.0, 5.0, 100.0, 600.0])
def test_array_matches_scalar(p, h, dz):
    arr = segment_equivalent_distance_array(np.array([h]), np.array([dz]), p)
    scalar = segment_equivalent_distance(h, dz, p)
    assert arr.shape == (1,)
    assert abs(float(arr[0]) - scalar) < 1e-9


def test_array_h_nonpositive_is_zero():
    h = np.array([0.0, -1.0, -100.0])
    dz = np.array([-50.0, 50.0, 0.0])
    out = segment_equivalent_distance_array(h, dz, P)
    assert np.allclose(out, 0.0)


def test_array_mixed_sign_batch_matches_scalar():
    rng = [-500.0, -100.0, -50.0, 0.0, 25.0, 200.0]
    h = np.array([0.0, 1.0, 50.0, 100.0, 400.0, 2000.0])
    dz = np.array(rng)
    out = segment_equivalent_distance_array(h, dz, P)
    expected = np.array([segment_equivalent_distance(float(hh), float(dd), P)
                         for hh, dd in zip(h, dz)])
    assert np.allclose(out, expected, atol=1e-9)


def test_array_returns_float64_and_preserves_shape():
    h = np.array([[100.0, 200.0], [300.0, 400.0]])
    dz = np.array([[10.0, -10.0], [-50.0, 0.0]])
    out = segment_equivalent_distance_array(h, dz, P)
    assert out.dtype == np.float64
    assert out.shape == (2, 2)


# ---------------------------------------------------------------------------
# _moving_average
# ---------------------------------------------------------------------------
def test_moving_average_window_le_1_passthrough():
    vals = [1.0, 2.0, 3.0]
    assert cost._moving_average(vals, 1) == vals
    assert cost._moving_average(vals, 0) == vals
    assert cost._moving_average(vals, -3) == vals
    # returns a new list (does not alias the input)
    out = cost._moving_average(vals, 1)
    assert out == vals and out is not vals


def test_moving_average_short_input_passthrough():
    assert cost._moving_average([5.0], 3) == [5.0]
    assert cost._moving_average([], 3) == []


def test_moving_average_centered_known_values():
    # window 3, half=1; edges average fewer elements.
    out = cost._moving_average([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    assert out == [1.5, 2.0, 3.0, 4.0, 4.5]


def test_moving_average_constant_signal_unchanged():
    out = cost._moving_average([7.0] * 6, 5)
    assert all(math.isclose(v, 7.0, rel_tol=1e-12) for v in out)


# ---------------------------------------------------------------------------
# _resample_profile
# ---------------------------------------------------------------------------
def test_resample_endpoint_always_included_and_spacing():
    dists = [0.0, 100.0, 200.0, 300.0]
    eles = [0.0, 100.0, 200.0, 300.0]  # ele == dist (slope 1)
    grid, out = cost._resample_profile(dists, eles, 30.0)
    assert grid[0] == 0.0
    assert grid[-1] == dists[-1] == 300.0
    # interior steps are exactly `step`
    for i in range(len(grid) - 2):
        assert math.isclose(grid[i + 1] - grid[i], 30.0, rel_tol=1e-12)


def test_resample_linear_interpolation_correct():
    # On a slope-1 profile the resampled elevation equals the grid distance.
    dists = [0.0, 100.0, 300.0]
    eles = [0.0, 100.0, 300.0]
    grid, out = cost._resample_profile(dists, eles, 30.0)
    for gd, ge in zip(grid, out):
        assert math.isclose(ge, gd, rel_tol=1e-9, abs_tol=1e-9)


def test_resample_piecewise_interpolation():
    # Two segments with different slopes; check an interior grid point.
    dists = [0.0, 100.0, 200.0]
    eles = [0.0, 50.0, 250.0]  # slope 0.5 then 2.0
    grid, out = cost._resample_profile(dists, eles, 30.0)
    # gd=30 falls in first segment: 0 + 0.5*30 = 15
    idx = grid.index(30.0)
    assert math.isclose(out[idx], 15.0, rel_tol=1e-9)
    # gd=120 falls in second segment: 50 + 2.0*(120-100) = 90
    idx = grid.index(120.0)
    assert math.isclose(out[idx], 90.0, rel_tol=1e-9)


def test_resample_zero_length_segment_t_zero_branch():
    # Duplicate distance => d1==d0 at some point; t forced to 0 (no div-by-zero).
    dists = [0.0, 0.0, 100.0]
    eles = [10.0, 20.0, 30.0]
    grid, out = cost._resample_profile(dists, eles, 30.0)
    assert grid[0] == 0.0
    assert math.isclose(out[0], 10.0, rel_tol=1e-12)  # uses eles[0] at gd=0, t=0
    assert grid[-1] == 100.0 and math.isclose(out[-1], 30.0, rel_tol=1e-12)
    assert all(math.isfinite(v) for v in out)


def test_resample_very_short_path():
    # total < step: grid is just [0, total].
    dists = [0.0, 12.0]
    eles = [100.0, 130.0]
    grid, out = cost._resample_profile(dists, eles, 30.0)
    assert grid == [0.0, 12.0]
    assert math.isclose(out[0], 100.0, rel_tol=1e-12)
    assert math.isclose(out[-1], 130.0, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# _gain_loss
# ---------------------------------------------------------------------------
def test_gain_loss_too_few_points():
    assert cost._gain_loss([], 5.0) == (0.0, 0.0)
    assert cost._gain_loss([42.0], 5.0) == (0.0, 0.0)


def test_gain_loss_ignores_subthreshold_jitter():
    # All deviations from the running ref stay < 5 m => nothing banked.
    eles = [0.0, 3.0, -2.0, 4.0, 1.0, 0.0]
    assert cost._gain_loss(eles, 5.0) == (0.0, 0.0)


def test_gain_loss_sustained_slow_climb_accumulates():
    # Steps of +2 never individually exceed 5, but the cumulative gain from the
    # banked ref does (6 >= 5 banks once), so a sustained climb still accrues.
    asc, desc = cost._gain_loss([0.0, 2.0, 4.0, 6.0, 8.0, 10.0], 5.0)
    assert asc == 6.0  # banked at e=6; remaining 8,10 sub-threshold from new ref
    assert desc == 0.0


def test_gain_loss_threshold_is_inclusive():
    # d >= threshold banks (>=, not >).
    assert cost._gain_loss([0.0, 5.0], 5.0) == (5.0, 0.0)
    assert cost._gain_loss([0.0, -5.0], 5.0) == (0.0, 5.0)
    # just below threshold => nothing
    assert cost._gain_loss([0.0, 4.999], 5.0) == (0.0, 0.0)
    assert cost._gain_loss([0.0, -4.999], 5.0) == (0.0, 0.0)


def test_gain_loss_separates_ascent_and_descent():
    # Clear up-then-down with each leg over threshold.
    asc, desc = cost._gain_loss([0.0, 20.0, 5.0], 5.0)
    assert math.isclose(asc, 20.0, rel_tol=1e-12)
    assert math.isclose(desc, 15.0, rel_tol=1e-12)  # 20 -> 5 is a 15 m drop


# ---------------------------------------------------------------------------
# analyze_polyline
# ---------------------------------------------------------------------------
_EXPECTED_KEYS = {"points", "horizontal_km", "ascent_m", "descent_m", "equivalent_km"}


def test_analyze_polyline_fewer_than_two_points():
    for pts in ([], [(45.0, 15.0, 100.0)]):
        r = analyze_polyline(pts, P)
        assert set(r.keys()) == _EXPECTED_KEYS
        assert r["points"] == len(pts)
        assert r["horizontal_km"] == 0.0
        assert r["ascent_m"] == 0.0
        assert r["descent_m"] == 0.0
        assert r["equivalent_km"] == 0.0


def test_analyze_polyline_has_all_keys():
    pts = [(45.0, 15.0, 100.0), (45.01, 15.0, 100.0)]
    assert set(analyze_polyline(pts, P).keys()) == _EXPECTED_KEYS


def test_analyze_polyline_short_path_uses_raw_points():
    # Horizontal < 2*resample_m (60 m) => the resample/smooth branch is skipped.
    # Single ~23.6 m hop with an 8 m climb (>= min_gain 5).
    p2 = (45.0, 15.0003)
    hop = haversine_m(45.0, 15.0, *p2)
    assert hop < 2 * P.resample_m
    pts = [(45.0, 15.0, 100.0), (p2[0], p2[1], 108.0)]
    r = analyze_polyline(pts, P)
    assert math.isclose(r["ascent_m"], 8.0, rel_tol=1e-9)
    # equivalent is computed on the raw single segment
    expected_equiv = segment_equivalent_distance(hop, 8.0, P) / 1000.0
    assert math.isclose(r["equivalent_km"], expected_equiv, rel_tol=1e-9)
    assert math.isclose(r["horizontal_km"], hop / 1000.0, rel_tol=1e-9)


def test_analyze_polyline_flat_equivalent_equals_horizontal():
    # A long flat line: equivalent_km == horizontal_km, no climb.
    pts = [(45.0, 15.0 + i * 0.005, 200.0) for i in range(5)]
    r = analyze_polyline(pts, P)
    assert r["ascent_m"] == 0.0 and r["descent_m"] == 0.0
    assert math.isclose(r["equivalent_km"], r["horizontal_km"], rel_tol=1e-9)


def test_analyze_polyline_none_elevations_treated_as_zero():
    # None elevations => 0.0; a flat (all-None) line has no climb and equiv==horizontal.
    pts = [(45.0, 15.0 + i * 0.005, None) for i in range(5)]
    r = analyze_polyline(pts, P)
    assert r["ascent_m"] == 0.0 and r["descent_m"] == 0.0
    assert math.isclose(r["equivalent_km"], r["horizontal_km"], rel_tol=1e-9)


def test_analyze_polyline_density_invariance():
    # HEADLINE CLAIM: the same physical line, drawn coarsely vs finely, yields the
    # same ascent_m and horizontal_km (resample-by-distance makes climb density-invariant).
    lat0, lon0 = 45.0, 15.0

    def make(nseg):
        return [(lat0, lon0 + (i / nseg) * 0.04, 300.0 * (i / nseg)) for i in range(nseg + 1)]

    coarse = analyze_polyline(make(4), P)
    fine = analyze_polyline(make(80), P)
    assert math.isclose(coarse["ascent_m"], fine["ascent_m"], abs_tol=1e-4)
    assert math.isclose(coarse["horizontal_km"], fine["horizontal_km"], rel_tol=1e-7)
    assert math.isclose(coarse["equivalent_km"], fine["equivalent_km"], rel_tol=1e-6)
    # And it really did climb close to the full 300 m (minus hysteresis edge effects).
    assert 290.0 < fine["ascent_m"] <= 300.0


def test_analyze_polyline_descent_recorded():
    # A net descent over a long line registers descent_m and gives credit (equiv < horizontal
    # when the grade sits in the credit band).
    lat0, lon0 = 45.0, 15.0
    # ~4.4 km east losing 200 m -> ~4.5% grade, full credit band.
    pts = [(lat0, lon0 + (i / 60) * 0.056, 200.0 * (1 - i / 60)) for i in range(61)]
    r = analyze_polyline(pts, P)
    assert r["descent_m"] > 150.0
    assert r["ascent_m"] == 0.0
    assert r["equivalent_km"] < r["horizontal_km"]
