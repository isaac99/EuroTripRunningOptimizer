"""Exhaustive tests for app.router (Dijkstra-per-leg checkpoint routing).

Covers _reconstruct (normal / src==dst / unreachable sentinel) and
route_checkpoints (leg/route stat self-consistency, surface_km breakdown,
no-duplicate-node concatenation, cost-honoring on a diamond, snapping, and the
unreachable RuntimeError). Pure-Python + synthetic graphs from _helpers, so it
is fast and deterministic (no network, no osmium, no DEM tiles).

Run standalone:  python3 backend/tests/test_router.py
Run via pytest:  .venv/bin/python -m pytest backend/tests/test_router.py -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from _helpers import build_base_graph_from, line_graph  # noqa: E402
from app.cost import CostParams, analyze_polyline, haversine_m  # noqa: E402
from app.osm_graph import (  # noqa: E402
    CATEGORY_NAMES,
    CAT_PATH,
    CAT_PRIMARY,
    weighted_csr,
)
from app.router import LegResult, RouteResult, _reconstruct, route_checkpoints  # noqa: E402

DLON = 0.0027  # ~210 m hops at lat 45, matching _helpers.line_graph default


# --------------------------------------------------------------------------- _reconstruct

def test_reconstruct_multihop_in_order():
    # scipy-style predecessor array: pred[i] = node before i on the tree from src=0.
    pred = np.array([-9999, 0, 1, 2, 3], dtype=np.int32)
    assert _reconstruct(pred, 0, 4) == [0, 1, 2, 3, 4]


def test_reconstruct_single_intermediate():
    pred = np.array([-9999, 0, 1], dtype=np.int32)
    assert _reconstruct(pred, 0, 1) == [0, 1]


def test_reconstruct_src_equals_dst():
    # No hops: a node is trivially reachable from itself -> just [src].
    pred = np.array([-9999, 0, 1, 2], dtype=np.int32)
    assert _reconstruct(pred, 0, 0) == [0]
    assert _reconstruct(pred, 2, 2) == [2]


def test_reconstruct_unreachable_sentinel_returns_none():
    # scipy marks unreachable nodes with a negative sentinel (-9999).
    pred = np.array([-9999, 0, -9999, -9999], dtype=np.int32)
    assert _reconstruct(pred, 0, 2) is None
    assert _reconstruct(pred, 0, 3) is None


def test_reconstruct_negative_sentinel_breaks_walk():
    # The `cur >= 0` guard must stop the predecessor walk the moment it hits a
    # negative entry (rather than indexing with a negative value), and since that
    # node != src the path is unreachable -> None.
    pred = np.array([-9999, -9999, 1], dtype=np.int32)  # node 1 unreachable from src 0
    assert _reconstruct(pred, 0, 2) is None


def test_reconstruct_dijkstra_predecessors_real_graph():
    # End-to-end against scipy's actual predecessor output on a real chain.
    from scipy.sparse.csgraph import dijkstra

    base, _ = line_graph(5)
    w = weighted_csr(base, CostParams())
    _, pred = dijkstra(w, directed=True, indices=0, return_predecessors=True)
    assert _reconstruct(pred, 0, 4) == [0, 1, 2, 3, 4]
    assert _reconstruct(pred, 0, 0) == [0]


# --------------------------------------------------------------------------- 2 checkpoints

def _line_route(n=5, eles=None):
    base, nodes = line_graph(n, eles=eles)
    w = weighted_csr(base, CostParams())
    cps = [("A", 45.0, 15.0), ("B", 45.0, 15.0 + (n - 1) * DLON)]
    return base, route_checkpoints(base, w, cps), nodes


def test_two_checkpoints_returns_routeresult():
    _, rr, _ = _line_route()
    assert isinstance(rr, RouteResult)
    assert all(isinstance(l, LegResult) for l in rr.legs)


def test_two_checkpoints_points_span_chain():
    base, rr, nodes = _line_route(5)
    # Point format is (lat, lon, ele). First/last node coords (lon/lat swapped from lonlat).
    assert rr.points[0] == (45.0, 15.0, 100.0)
    assert rr.points[-1][1] == pytest.approx(15.0 + 4 * DLON)
    assert rr.points[-1][0] == pytest.approx(45.0)
    assert len(rr.points) == 5  # full chain traversed


def test_two_checkpoints_horizontal_km_positive():
    _, rr, _ = _line_route()
    assert rr.horizontal_km > 0


def test_two_checkpoints_one_leg_named():
    _, rr, _ = _line_route()
    assert len(rr.legs) == 1
    assert rr.legs[0].name == "A -> B"


def test_surface_km_has_all_category_names():
    _, rr, _ = _line_route()
    assert set(rr.surface_km.keys()) == set(CATEGORY_NAMES.values())


def test_surface_km_sums_to_path_length():
    # Default line_graph edges are all CAT_PATH; rounded km should ~ horizontal_km.
    _, rr, _ = _line_route(5)
    assert rr.surface_km["path"] == pytest.approx(round(rr.horizontal_km, 1), abs=0.1)
    assert sum(rr.surface_km.values()) == pytest.approx(rr.surface_km["path"])


def test_route_stats_equal_analyze_polyline_of_full_points():
    base, rr, _ = _line_route(5, eles=[100, 150, 120, 200, 180])
    st = analyze_polyline(rr.points, CostParams())
    assert rr.horizontal_km == st["horizontal_km"]
    assert rr.ascent_m == st["ascent_m"]
    assert rr.descent_m == st["descent_m"]
    assert rr.effective_km == st["equivalent_km"]


def test_leg_stats_self_consistent_with_analyze_polyline():
    _, rr, _ = _line_route(5, eles=[100, 150, 120, 200, 180])
    leg = rr.legs[0]
    ls = analyze_polyline(leg.points, CostParams())
    assert leg.horizontal_km == ls["horizontal_km"]
    assert leg.ascent_m == ls["ascent_m"]
    assert leg.descent_m == ls["descent_m"]
    assert leg.effective_km == ls["equivalent_km"]


def test_single_leg_route_equals_its_only_leg():
    _, rr, _ = _line_route(5, eles=[100, 130, 110, 90, 140])
    leg = rr.legs[0]
    assert rr.points == leg.points
    assert rr.horizontal_km == leg.horizontal_km
    assert rr.ascent_m == leg.ascent_m
    assert rr.descent_m == leg.descent_m
    assert rr.effective_km == leg.effective_km


def test_point_tuple_format_is_lat_lon_ele():
    base, rr, _ = _line_route(5)
    for p, i in zip(rr.points, range(5)):
        lat, lon, ele = p
        assert lat == pytest.approx(float(base.lonlat[i, 1]))
        assert lon == pytest.approx(float(base.lonlat[i, 0]))
        assert ele == pytest.approx(float(base.ele[i]))


# --------------------------------------------------------------------------- 3 checkpoints

def _three_cp_route(n=7, eles=None):
    base, nodes = line_graph(n, eles=eles)
    w = weighted_csr(base, CostParams())
    mid = (n - 1) // 2
    cps = [
        ("A", 45.0, 15.0),
        ("M", 45.0, 15.0 + mid * DLON),
        ("B", 45.0, 15.0 + (n - 1) * DLON),
    ]
    return base, route_checkpoints(base, w, cps), nodes


def test_three_checkpoints_two_legs():
    _, rr, _ = _three_cp_route()
    assert len(rr.legs) == 2


def test_three_checkpoints_leg_names():
    _, rr, _ = _three_cp_route()
    assert [l.name for l in rr.legs] == ["A -> M", "M -> B"]


def test_legs_count_equals_checkpoints_minus_one():
    # 4 checkpoints -> 3 legs.
    base, nodes = line_graph(7)
    w = weighted_csr(base, CostParams())
    cps = [
        ("A", 45.0, 15.0),
        ("B", 45.0, 15.0 + 2 * DLON),
        ("C", 45.0, 15.0 + 4 * DLON),
        ("D", 45.0, 15.0 + 6 * DLON),
    ]
    rr = route_checkpoints(base, w, cps)
    assert len(rr.legs) == len(cps) - 1 == 3
    assert [l.name for l in rr.legs] == ["A -> B", "B -> C", "C -> D"]


def test_concatenation_does_not_duplicate_shared_nodes():
    _, rr, _ = _three_cp_route(7)
    sum_leg = sum(len(l.points) for l in rr.legs)
    n_legs = len(rr.legs)
    assert len(rr.points) == sum_leg - (n_legs - 1)


def test_concatenation_shared_node_appears_once():
    # The midpoint checkpoint node is the last of leg 0 and first of leg 1; in the
    # concatenated route it must appear exactly once at the seam.
    _, rr, _ = _three_cp_route(7)
    seam = rr.legs[0].points[-1]
    assert seam == rr.legs[1].points[0]
    assert rr.points.count(seam) == 1


def test_full_points_equal_legs_joined_without_seam_dup():
    _, rr, _ = _three_cp_route(7, eles=[100, 120, 90, 160, 140, 110, 130])
    rebuilt = list(rr.legs[0].points)
    for leg in rr.legs[1:]:
        rebuilt += leg.points[1:]
    assert rr.points == rebuilt


def test_three_checkpoint_route_stats_match_full_analyze():
    _, rr, _ = _three_cp_route(7, eles=[100, 120, 90, 160, 140, 110, 130])
    st = analyze_polyline(rr.points, CostParams())
    assert rr.horizontal_km == st["horizontal_km"]
    assert rr.ascent_m == st["ascent_m"]
    assert rr.descent_m == st["descent_m"]
    assert rr.effective_km == st["equivalent_km"]


# --------------------------------------------------------------------------- surface breakdown

def test_surface_km_attributes_primary_vs_path():
    # Chain 0-1(primary)-2(path)-3(primary): 2 primary segments + 1 path segment.
    nodes = [(15.0 + i * DLON, 45.0, 100.0) for i in range(4)]
    edges = [(0, 1, CAT_PRIMARY), (1, 2, CAT_PATH), (2, 3, CAT_PRIMARY)]
    base = build_base_graph_from(nodes, edges)
    w = weighted_csr(base, CostParams())
    cps = [("A", 45.0, 15.0), ("B", 45.0, 15.0 + 3 * DLON)]
    rr = route_checkpoints(base, w, cps)

    seg_km = haversine_m(45.0, 15.0, 45.0, 15.0 + DLON) / 1000.0
    assert rr.surface_km["primary"] == pytest.approx(round(2 * seg_km, 1), abs=0.05)
    assert rr.surface_km["path"] == pytest.approx(round(seg_km, 1), abs=0.05)
    # Untraversed categories stay at 0.
    for c in ("track", "minor", "tertiary", "secondary"):
        assert rr.surface_km[c] == 0.0


def test_surface_km_values_rounded_to_one_decimal():
    _, rr, _ = _line_route(5)
    for v in rr.surface_km.values():
        assert v == round(v, 1)


# --------------------------------------------------------------------------- cost honoring (diamond)


def _diamond_base():
    # 0=start, 3=end. Top branch via node 1 (steep: +100 m then -100 m, shorter horiz).
    # Bottom branch via node 2 (flat, but laterally offset => longer horizontal).
    nodes = [
        (15.0, 45.0, 100.0),               # 0 start
        (15.0 + DLON, 45.0, 200.0),        # 1 high (steep climb/descent)
        (15.0 + DLON, 45.0 + 0.0020, 100.0),  # 2 flat detour (longer)
        (15.0 + 2 * DLON, 45.0, 100.0),    # 3 end
    ]
    edges = [(0, 1), (1, 3), (0, 2), (2, 3)]
    return build_base_graph_from(nodes, edges)


@pytest.mark.parametrize(
    "uphill_factor,expect_flat_detour",
    [
        (10.0, True),   # climbing is heavily penalized -> take the flat (longer) detour
        (0.0, False),   # climbing is free -> take the shorter steep direct branch
    ],
)
def test_routing_honors_cost_diamond(uphill_factor, expect_flat_detour):
    base = _diamond_base()
    params = CostParams(uphill_factor=uphill_factor)
    w = weighted_csr(base, params)
    cps = [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * DLON)]
    rr = route_checkpoints(base, w, cps, params)

    flat_lat = round(45.0 + 0.0020, 5)
    used_flat = flat_lat in [round(p[0], 5) for p in rr.points]
    assert used_flat is expect_flat_detour
    # Either way the route goes start -> 1 intermediate -> end.
    assert len(rr.points) == 3
    assert rr.points[0][:2] == pytest.approx((45.0, 15.0))
    assert rr.points[-1][1] == pytest.approx(15.0 + 2 * DLON)


def test_diamond_steep_branch_has_higher_ascent():
    # Sanity: the steep branch (uphill_factor=0 choice) really does climb.
    base = _diamond_base()
    p0 = CostParams(uphill_factor=0.0)
    rr_steep = route_checkpoints(base, weighted_csr(base, p0),
                                 [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * DLON)], p0)
    p10 = CostParams(uphill_factor=10.0)
    rr_flat = route_checkpoints(base, weighted_csr(base, p10),
                                [("S", 45.0, 15.0), ("E", 45.0, 15.0 + 2 * DLON)], p10)
    assert rr_steep.ascent_m > rr_flat.ascent_m


# --------------------------------------------------------------------------- unreachable

def test_unreachable_raises_runtimeerror_with_both_names():
    # Two disconnected 3-node chains; consecutive checkpoints land one in each.
    nodes = ([(15.0 + i * DLON, 45.0, 100.0) for i in range(3)]
             + [(16.0 + i * DLON, 45.0, 100.0) for i in range(3)])
    edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
    base = build_base_graph_from(nodes, edges)
    w = weighted_csr(base, CostParams())
    cps = [("CompA", 45.0, 15.0 + DLON), ("CompB", 45.0, 16.0 + DLON)]
    with pytest.raises(RuntimeError) as ei:
        route_checkpoints(base, w, cps)
    msg = str(ei.value)
    assert "CompA" in msg and "CompB" in msg


def test_unreachable_reports_the_failing_leg_only():
    # 3 checkpoints: A->B reachable, B->C not. Error names the B->C leg.
    nodes = ([(15.0 + i * DLON, 45.0, 100.0) for i in range(3)]
             + [(16.0 + i * DLON, 45.0, 100.0) for i in range(3)])
    edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
    base = build_base_graph_from(nodes, edges)
    w = weighted_csr(base, CostParams())
    cps = [("A", 45.0, 15.0), ("B", 45.0, 15.0 + 2 * DLON), ("C", 45.0, 16.0 + DLON)]
    with pytest.raises(RuntimeError, match=r"B -> C"):
        route_checkpoints(base, w, cps)


# --------------------------------------------------------------------------- snapping

def test_snap_used_for_approximate_checkpoints():
    # Checkpoints given a few metres off the actual nodes still snap and route.
    base, nodes = line_graph(5)
    w = weighted_csr(base, CostParams())
    cps = [
        ("A", 45.00005, 15.00005),                 # ~7 m off node 0
        ("B", 44.99995, 15.0 + 4 * DLON + 0.00005),  # ~7 m off node 4
    ]
    rr = route_checkpoints(base, w, cps)
    assert len(rr.points) == 5
    assert rr.points[0] == (45.0, 15.0, 100.0)
    assert rr.points[-1][1] == pytest.approx(15.0 + 4 * DLON)


def test_snap_prefers_through_node_over_deadend_spur():
    # Build a chain with a dead-end spur node nearest the checkpoint coordinate;
    # snap() should pick the >=2-degree through node instead.
    # Chain: 0-1-2-3 (through). Spur node 4 hangs off node 1 (deg 1), placed very
    # close to where we query so a naive nearest-node snap would pick it.
    nodes = [
        (15.0, 45.0, 100.0),               # 0
        (15.0 + DLON, 45.0, 100.0),        # 1 through (deg>=2)
        (15.0 + 2 * DLON, 45.0, 100.0),    # 2 through
        (15.0 + 3 * DLON, 45.0, 100.0),    # 3 endpoint (deg 1)
        (15.0 + DLON, 45.0 + 0.00002, 100.0),  # 4 spur off node 1, ~2 m north (deg 1)
    ]
    edges = [(0, 1), (1, 2), (2, 3), (1, 4)]
    base = build_base_graph_from(nodes, edges)
    # node 4 has out-degree 1 (spur), node 1 has out-degree 3.
    assert base.deg[4] == 1 and base.deg[1] >= 2
    # Query right at the spur: snap should return the through node 1, not 4.
    assert base.snap(45.0 + 0.00002, 15.0 + DLON) == 1


# --------------------------------------------------------------------------- dijkstra positivity invariant

def test_all_edge_weights_strictly_positive():
    # TECH_SPEC: every segment cost stays > 0 so Dijkstra is valid (no negative edges).
    base, _ = line_graph(5, eles=[100, 50, 300, 80, 200])  # mix of up/down/steep
    for params in (CostParams(), CostParams(uphill_factor=0.0),
                   CostParams(downhill_factor=5.0, prefer_trails=0.1)):
        w = weighted_csr(base, params)
        nz = w.data[w.data != 0]
        assert (nz > 0).all()


def test_route_effective_km_at_least_horizontal_for_default_params():
    # With the default model uphill adds effort and downhill credit is capped, so on a
    # net-climbing chain effective_km >= horizontal_km.
    _, rr, _ = _line_route(5, eles=[100, 130, 170, 210, 260])
    assert rr.effective_km >= rr.horizontal_km


if __name__ == "__main__":  # pragma: no cover - convenience standalone runner
    sys.exit(pytest.main([__file__, "-q"]))
