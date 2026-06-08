"""Behavioral / metamorphic tests for the optimizer's *emergent* route shape.

These are the tests the cost-model unit tests can't be: they reproduce, on tiny
synthetic graphs, the two pathologies seen on the real map --

  1. the field-grid 'staircase' (a long, sawtoothing leg through farmland), and
  2. the surprise detour --

and pin down WHY they happen, so a future fix has a regression guard:

  * On a grid, the shortest path is ~sqrt(2) longer than straight by construction
    (Manhattan) -- a big detour ratio there is correct, not a bug.
  * Many grid paths are co-optimal, so the *shape* among them is undetermined by
    cost (forward != reverse, L == sawtooth in length) -- that's the jaggedness.
  * The cost knobs move the route *monotonically* and routing is deterministic --
    the invariants a refactor must not break.

Pure synthetic graphs (via _helpers): fast, deterministic, no osmium/DEM/network.
Run: .venv/bin/python -m pytest backend/tests/test_routing_behavior.py -q
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402

from _helpers import build_base_graph_from, grid_graph  # noqa: E402
from app.cost import CostParams  # noqa: E402
from app.osm_graph import CAT_MINOR, CAT_PATH, CAT_PRIMARY, CAT_TRACK, weighted_csr  # noqa: E402
from app.route_metrics import leg_geometry  # noqa: E402
from app.router import route_checkpoints  # noqa: E402

GRID_N = 6


def _route(base, cps, params=CostParams()):
    return route_checkpoints(base, weighted_csr(base, params), cps, params)


# ============================================================ 1. the staircase is STRUCTURAL

def test_grid_corner_detour_is_manhattan_not_a_bug():
    """Corner-to-corner on a square field-track grid: the *only* available shortest
    path is a Manhattan walk ~sqrt(2) longer than straight. So a ~1.4 detour ratio
    on real grid terrain (the coastal-plain legs) is the graph, not a routing bug."""
    base, coord = grid_graph(n=GRID_N)
    a, b = coord(0, 0), coord(GRID_N - 1, GRID_N - 1)
    rr = _route(base, [("A", *a), ("B", *b)])
    m = leg_geometry(rr.points)
    assert m["detour_ratio"] == pytest.approx(math.sqrt(2), abs=0.05)
    # Length equals the Manhattan distance (east span + north span), within a hop.
    manhattan_km = (rr.surface_km["path"])  # all edges are CAT_PATH here
    straight_km = m["straight_km"]
    assert m["length_km"] == pytest.approx(straight_km * math.sqrt(2), rel=0.05)
    assert manhattan_km == pytest.approx(m["length_km"], abs=0.1)


# ============================================================ 2. the JAGGEDNESS is degeneracy

def test_grid_optimal_cost_is_direction_independent():
    """The optimal *cost* A->B must equal B->A (a hard invariant). It's the *path*
    that isn't unique -- which is exactly why the rendered shape looks arbitrary."""
    base, coord = grid_graph(n=GRID_N)
    a = base.snap(*coord(0, 0))
    b = base.snap(*coord(GRID_N - 1, GRID_N - 1))
    w = weighted_csr(base, CostParams())
    dist_ab, _ = dijkstra(w, directed=True, indices=a, return_predecessors=True)
    dist_ba, _ = dijkstra(w, directed=True, indices=b, return_predecessors=True)
    assert dist_ab[b] == pytest.approx(dist_ba[a], rel=1e-9)


def test_equal_cost_paths_have_wildly_different_shape():
    """Two monotone corner-to-corner walks on the same grid -- an L and a sawtooth --
    have *identical length* (so cost cannot prefer one) yet opposite shape metrics.
    This is the root of the visual weirdness: the cost model under-determines the
    geometry, and Dijkstra returns an arbitrary representative."""
    base, coord = grid_graph(n=GRID_N)
    L = [coord(0, c) for c in range(GRID_N)] + [coord(r, GRID_N - 1) for r in range(1, GRID_N)]
    saw = []
    r = 0
    for c in range(GRID_N):              # climb one row at every step -> staircase
        saw.append(coord(r, c))
        if r + 1 < GRID_N:
            r += 1
            saw.append(coord(r, c))
    L_pts = [(la, lo, 100.0) for la, lo in L]
    saw_pts = [(la, lo, 100.0) for la, lo in saw]
    mL, mS = leg_geometry(L_pts), leg_geometry(saw_pts)

    assert mL["length_km"] == pytest.approx(mS["length_km"], rel=0.02)  # same cost
    assert mL["reversals"] == 0 and mS["reversals"] >= 4                # opposite shape
    assert mS["turn_deg_per_km"] > mL["turn_deg_per_km"] * 3


def test_routing_is_deterministic():
    """Same graph + params twice -> byte-identical route. Guards against any
    nondeterminism (dict ordering, unstable tie-breaks) creeping into the path."""
    base, coord = grid_graph(n=GRID_N)
    cps = [("A", *coord(0, 0)), ("B", *coord(GRID_N - 1, GRID_N - 1))]
    r1 = _route(base, cps)
    r2 = _route(base, cps)
    assert r1.points == r2.points
    assert r1.effective_km == r2.effective_km


# ============================================================ 3. metamorphic knob monotonicity


def _diamond_base():
    """Two ways S(0)->E(3): a steep direct branch via 1 (+/-100 m, short) and a flat
    but longer branch via 2 (laterally offset)."""
    DLON = 0.0027
    nodes = [
        (15.0, 45.0, 100.0),                  # 0 start
        (15.0 + DLON, 45.0, 200.0),           # 1 high point (steep up then down)
        (15.0 + DLON, 45.0 + 0.0020, 100.0),  # 2 flat detour (longer horizontal)
        (15.0 + 2 * DLON, 45.0, 100.0),       # 3 end
    ]
    return build_base_graph_from(nodes, [(0, 1), (1, 3), (0, 2), (2, 3)])


def test_uphill_factor_monotonically_reduces_route_ascent():
    base = _diamond_base()
    cps = [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * 0.0027)]
    ascents = []
    for uf in (0.0, 1.0, 2.0, 4.0, 8.0, 12.0):
        rr = _route(base, cps, CostParams(uphill_factor=uf))
        ascents.append(rr.ascent_m)
    # Penalizing climb harder can only ever lower (never raise) the chosen route's ascent.
    for earlier, later in zip(ascents, ascents[1:]):
        assert later <= earlier + 1e-6
    assert ascents[0] > ascents[-1]  # the knob actually changes the route somewhere


def _parallel_base(cat_a, cat_b, offset=0.0006):
    """S(0)->E(3): branch A via 1 (straight, type cat_a) vs branch B via 2 (slightly
    longer because offset north, type cat_b)."""
    DLON = 0.0027
    nodes = [
        (15.0, 45.0, 100.0),
        (15.0 + DLON, 45.0, 100.0),                 # 1 on the straight (cat_a) branch
        (15.0 + DLON, 45.0 + offset, 100.0),        # 2 on the longer (cat_b) branch
        (15.0 + 2 * DLON, 45.0, 100.0),
    ]
    edges = [(0, 1, cat_a), (1, 3, cat_a), (0, 2, cat_b), (2, 3, cat_b)]
    return build_base_graph_from(nodes, edges)


def test_avoid_big_roads_monotonically_reduces_bigroad_km():
    # Straight primary road vs a slightly longer path alongside it.
    base = _parallel_base(CAT_PRIMARY, CAT_PATH)
    cps = [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * 0.0027)]
    primary_km = []
    for avoid in (1.0, 1.5, 2.0, 3.0):
        rr = _route(base, cps, CostParams(avoid_big_roads=avoid, prefer_trails=1.0))
        primary_km.append(rr.surface_km["primary"])
    for earlier, later in zip(primary_km, primary_km[1:]):
        assert later <= earlier + 1e-9
    assert primary_km[0] > 0 and primary_km[-1] == 0  # cheap road taken, then avoided


def test_prefer_trails_monotonically_increases_trail_km():
    # Straight minor road (multiplier always 1.0) vs a slightly longer parallel track.
    base = _parallel_base(CAT_MINOR, CAT_TRACK)
    cps = [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * 0.0027)]
    track_km = []
    for prefer in (1.0, 0.8, 0.6, 0.3):  # lower => trails cheaper => more trail used
        rr = _route(base, cps, CostParams(avoid_big_roads=1.0, prefer_trails=prefer))
        track_km.append(rr.surface_km["track"])
    for earlier, later in zip(track_km, track_km[1:]):
        assert later >= earlier - 1e-9
    assert track_km[0] == 0 and track_km[-1] > 0  # road first, then the discounted track


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
