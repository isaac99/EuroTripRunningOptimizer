"""Exhaustive tests for app.osm_graph (corridor network builder).

Covers every public function and private helper:
  _hw_category, CAT_* / CATEGORY_NAMES invariants, class_multiplier_array,
  weighted_csr (Dijkstra positivity + hand-checked weight), BaseGraph.snap,
  corridor_polygon + _write_geojson (shapely), extract_corridor (mocked osmium
  subprocess), _parse_network (real pyosmium SimpleWriter fixture: junction
  preservation, exclusion, categories, DEM-resolution decimation, length accrual),
  build_base_graph (mocked extract/parse/DEM: directed-pair layout, dz sign flip +
  despike clip, out-degree, kdtree, empty -> RuntimeError), and get_or_build_base
  (cache miss/hit/corrupt + version token in filename).

Heavy I/O (the osmium CLI binary, .pbf parsing, DEM tiles) is mocked: these tests
are fast, deterministic, and need no network. pyosmium IS installed, so
_parse_network is exercised against a real tiny .opl written with SimpleWriter.
"""
import json
import math
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app.osm_graph as og  # noqa: E402
from app.osm_graph import (  # noqa: E402
    BASEGRAPH_VERSION,
    CAT_MINOR,
    CAT_PATH,
    CAT_PRIMARY,
    CAT_SECONDARY,
    CAT_TERTIARY,
    CAT_TRACK,
    CATEGORY_NAMES,
    BaseGraph,
    _hw_category,
    _write_geojson,
    build_base_graph,
    class_multiplier_array,
    corridor_polygon,
    extract_corridor,
    get_or_build_base,
    weighted_csr,
)
from app.cost import CostParams, haversine_m, segment_equivalent_distance_array  # noqa: E402
from app.osm_filters import ROAD_CATEGORY  # noqa: E402

from _helpers import build_base_graph_from, line_graph  # noqa: E402


# ----------------------------------------------------------------- _hw_category

@pytest.mark.parametrize("hw,code", list(ROAD_CATEGORY.items()))
def test_hw_category_every_road_maps_to_its_code(hw, code):
    # Single-source-of-truth: every key in ROAD_CATEGORY returns exactly its road code.
    assert _hw_category(hw) == code


def test_hw_category_track():
    assert _hw_category("track") == CAT_TRACK


@pytest.mark.parametrize("hw", ["path", "footway", "steps", "unknown_value", None, ""])
def test_hw_category_foot_and_unknown_fall_to_path(hw):
    # path/footway/steps and anything not a known road or 'track' -> on-foot CAT_PATH.
    assert _hw_category(hw) == CAT_PATH


# ----------------------------------------------------------------- CAT_* / names

def test_category_constants_are_zero_through_five():
    assert (CAT_PATH, CAT_TRACK, CAT_MINOR, CAT_TERTIARY, CAT_SECONDARY, CAT_PRIMARY) == (0, 1, 2, 3, 4, 5)


def test_category_names_complete_and_no_gaps():
    # Codes 0..5 contiguous, no gaps, names match by meaning.
    assert sorted(CATEGORY_NAMES) == [0, 1, 2, 3, 4, 5]
    assert CATEGORY_NAMES == {
        CAT_PATH: "path", CAT_TRACK: "track", CAT_MINOR: "minor",
        CAT_TERTIARY: "tertiary", CAT_SECONDARY: "secondary", CAT_PRIMARY: "primary",
    }


def test_road_categories_route_through_named_codes():
    # Every road code coming out of ROAD_CATEGORY has a corresponding CATEGORY_NAMES entry.
    for code in ROAD_CATEGORY.values():
        assert code in CATEGORY_NAMES


# ----------------------------------------------------------------- class_multiplier_array

def test_class_multiplier_default_params():
    p = CostParams()  # avoid_big_roads=1.5, prefer_trails=1.0
    cls = np.array([CAT_PATH, CAT_TRACK, CAT_MINOR, CAT_TERTIARY, CAT_SECONDARY, CAT_PRIMARY], dtype=np.int8)
    m = class_multiplier_array(cls, p)
    assert m.shape == cls.shape
    expected = np.array([
        p.prefer_trails,      # path
        p.prefer_trails,      # track
        1.0,                  # minor unchanged
        1.0,                  # tertiary unchanged
        p.avoid_big_roads,    # secondary
        p.avoid_big_roads,    # primary
    ])
    assert np.allclose(m, expected)


def test_class_multiplier_custom_params():
    p = CostParams(avoid_big_roads=3.0, prefer_trails=0.5)
    cls = np.array([CAT_PATH, CAT_TRACK, CAT_MINOR, CAT_TERTIARY, CAT_SECONDARY, CAT_PRIMARY], dtype=np.int8)
    m = class_multiplier_array(cls, p)
    assert np.allclose(m, [0.5, 0.5, 1.0, 1.0, 3.0, 3.0])


def test_class_multiplier_dtype_and_minor_tertiary_unchanged():
    p = CostParams(avoid_big_roads=2.0, prefer_trails=0.1)
    cls = np.array([CAT_MINOR, CAT_TERTIARY], dtype=np.int8)
    m = class_multiplier_array(cls, p)
    assert m.dtype == np.float64
    assert np.all(m == 1.0)  # tertiary & minor are never re-scaled


def test_class_multiplier_empty():
    m = class_multiplier_array(np.array([], dtype=np.int8), CostParams())
    assert m.shape == (0,)


# ----------------------------------------------------------------- weighted_csr

def test_weighted_csr_shape_nnz_and_positivity():
    # Chain of 6 nodes with varied terrain -> all 10 directed edges stored & strictly positive.
    base, _ = line_graph(n=6, eles=[100, 130, 90, 200, 150, 50])
    M = weighted_csr(base, CostParams())
    from scipy.sparse import csr_matrix
    assert isinstance(M, csr_matrix)
    assert M.shape == (base.n, base.n)
    assert M.nnz == len(base.src) == 2 * (base.n - 1)
    # Dijkstra positivity invariant: every stored weight strictly > 0.
    assert np.all(M.data > 0.0)


def test_weighted_csr_weight_matches_formula_for_hand_edge():
    p = CostParams(avoid_big_roads=2.0, prefer_trails=0.5)
    # node0 -> node1 over a track (prefer_trails), uphill +30 m.
    nodes = [(15.0, 45.0, 100.0), (15.0032, 45.0, 130.0)]
    base = build_base_graph_from(nodes, [(0, 1, CAT_TRACK)])
    M = weighted_csr(base, p).tocoo()
    # locate the 0->1 directed entry
    w01 = None
    for r, c, v in zip(M.row, M.col, M.data):
        if r == 0 and c == 1:
            w01 = v
    assert w01 is not None
    L = base.length[0]
    dz = base.dz[0]
    expected = segment_equivalent_distance_array(np.array([L]), np.array([dz]), p)[0] * p.prefer_trails
    assert w01 == pytest.approx(expected)


def test_weighted_csr_class_multiplier_steers_cost():
    # Same geometry, big road costs more than a trail under default params.
    nodes = [(15.0, 45.0, 100.0), (15.0032, 45.0, 100.0)]
    trail = build_base_graph_from(nodes, [(0, 1, CAT_TRACK)])
    road = build_base_graph_from(nodes, [(0, 1, CAT_PRIMARY)])
    p = CostParams(avoid_big_roads=1.5, prefer_trails=0.5)
    wt = weighted_csr(trail, p).tocoo().data
    wr = weighted_csr(road, p).tocoo().data
    assert np.all(wt < wr)


# ----------------------------------------------------------------- BaseGraph.snap

def _spur_graph():
    """A through-corridor 0-1-2 (node 1 is a junction, deg>=2) with a dead-end spur 3 off node 1.

    Node 3 sits very close to node 1 but is a deg-1 dead end; snapping near node 1 must
    prefer the through node, not the spur.
    """
    nodes = [
        (15.0, 45.0, 100.0),       # 0 through end
        (15.0027, 45.0, 100.0),    # 1 junction (through + spur)
        (15.0054, 45.0, 100.0),    # 2 through end
        (15.00271, 45.0005, 100.0),  # 3 dead-end spur, ~tiny offset from node 1
    ]
    edges = [(0, 1), (1, 2), (1, 3)]
    return build_base_graph_from(nodes, edges)


def test_snap_prefers_through_node_over_spur():
    base = _spur_graph()
    # query right at the spur tip; spur (3) is deg 1, junction (1) is deg 3 and within tol.
    idx = base.snap(45.0005, 15.00271, tol_m=200.0)
    assert base.deg[idx] >= 2
    assert idx == 1  # the through junction, not the dead-end spur (3)


def test_snap_falls_back_to_nearest_when_nothing_in_tol():
    base = _spur_graph()
    # A point far from everything: no through node within tol_m -> nearest node overall.
    idx = base.snap(45.0, 15.0, tol_m=1.0)  # 1 m tol: nothing qualifies
    # nearest by kd-tree distance is node 0 (exactly at query)
    assert idx == 0


def test_snap_tiny_graph_k_clamped():
    # n < 30 must not crash (k = min(30, n)).
    base, _ = line_graph(n=2)
    idx = base.snap(45.0, 15.0, tol_m=500.0)
    assert idx in (0, 1)


def test_snap_single_node_graph():
    base = build_base_graph_from([(15.0, 45.0, 100.0)], [])
    # n == 1, deg == [0]; nothing has deg>=2 so falls back to the only node.
    assert base.snap(45.0, 15.0, tol_m=1000.0) == 0


def test_snap_returns_python_int():
    base, _ = line_graph(n=5)
    assert isinstance(base.snap(45.0, 15.0), int)


# ----------------------------------------------------------------- corridor_polygon

def test_corridor_polygon_contains_input_points():
    from shapely.geometry import Point
    pts = [(45.0, 15.0), (45.0, 15.01), (45.0, 15.02)]  # (lat, lon)
    poly = corridor_polygon(pts, buffer_km=1.0)
    for lat, lon in pts:
        assert poly.contains(Point(lon, lat)) or poly.touches(Point(lon, lat))


def test_corridor_polygon_larger_buffer_bigger_area():
    pts = [(45.0, 15.0), (45.0, 15.02)]
    small = corridor_polygon(pts, buffer_km=1.0)
    big = corridor_polygon(pts, buffer_km=5.0)
    assert big.area > small.area


def test_corridor_polygon_is_simplified():
    # simplify(0.001) should keep the vertex count modest for a short straight line.
    pts = [(45.0, 15.0), (45.0, 15.02)]
    poly = corridor_polygon(pts, buffer_km=1.0)
    assert len(poly.exterior.coords) < 40


def test_corridor_polygon_geometry_in_lonlat_order():
    # Geometry must be lon/lat: a point at (lon=15.01, lat=45) is inside; the swapped
    # (lon=45, lat=15.01) is far outside.
    from shapely.geometry import Point
    poly = corridor_polygon([(45.0, 15.0), (45.0, 15.02)], buffer_km=1.0)
    assert poly.contains(Point(15.01, 45.0))
    assert not poly.contains(Point(45.0, 15.01))


# ----------------------------------------------------------------- _write_geojson

def test_write_geojson_roundtrips_to_feature(tmp_path):
    from shapely.geometry import shape, Point
    poly = corridor_polygon([(45.0, 15.0), (45.0, 15.02)], buffer_km=1.0)
    path = str(tmp_path / "corr.geojson")
    _write_geojson(poly, path)
    with open(path) as f:
        d = json.load(f)
    assert d["type"] == "Feature"
    assert d["properties"] == {}
    geom = shape(d["geometry"])
    assert geom.geom_type == "Polygon"
    # Round-trips to a geometry that still contains a midpoint of the corridor.
    assert geom.contains(Point(15.01, 45.0))


# ----------------------------------------------------------------- extract_corridor (mocked osmium CLI)

class _RunRecorder:
    """Stand-in for subprocess.run that records argv (never executes osmium)."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, check=False, **kw):
        self.calls.append((list(argv), check))

        class _CP:
            returncode = 0
        return _CP()


def test_extract_corridor_single_pbf_uses_cat(monkeypatch):
    rec = _RunRecorder()
    monkeypatch.setattr(og.subprocess, "run", rec)
    poly = corridor_polygon([(45.0, 15.0), (45.0, 15.02)], buffer_km=1.0)
    out = extract_corridor(["/data/slovenia.osm.pbf"], poly, "/out/corridor.osm.pbf")
    assert out == "/out/corridor.osm.pbf"
    # one extract per pbf, then a cat (single-pbf path), every call check=True.
    verbs = [argv[1] for argv, _ in rec.calls]
    assert verbs == ["extract", "cat"]
    assert all(check is True for _, check in rec.calls)
    extract_argv = rec.calls[0][0]
    assert extract_argv[0] == "osmium"
    assert "-p" in extract_argv  # the geojson polygon flag
    gj = extract_argv[extract_argv.index("-p") + 1]
    assert gj.endswith(".geojson")
    assert "/data/slovenia.osm.pbf" in extract_argv  # input pbf passed through
    cat_argv = rec.calls[1][0]
    assert cat_argv[:2] == ["osmium", "cat"]
    assert "-o" in cat_argv and cat_argv[cat_argv.index("-o") + 1] == "/out/corridor.osm.pbf"


def test_extract_corridor_multiple_pbfs_uses_merge(monkeypatch):
    rec = _RunRecorder()
    monkeypatch.setattr(og.subprocess, "run", rec)
    poly = corridor_polygon([(45.0, 15.0), (45.0, 15.02)], buffer_km=1.0)
    extract_corridor(["/a.pbf", "/b.pbf"], poly, "/out/corridor.osm.pbf")
    verbs = [argv[1] for argv, _ in rec.calls]
    assert verbs == ["extract", "extract", "merge"]  # one extract per pbf, then merge
    merge_argv = rec.calls[2][0]
    assert merge_argv[:2] == ["osmium", "merge"]
    assert "-o" in merge_argv and merge_argv[merge_argv.index("-o") + 1] == "/out/corridor.osm.pbf"
    assert all(check is True for _, check in rec.calls)


def test_extract_corridor_geojson_written_during_run(monkeypatch):
    # The polygon geojson must exist on disk at the moment osmium extract is invoked
    # (it lives in a TemporaryDirectory that is cleaned up afterward).
    seen = {}

    def fake_run(argv, check=False, **kw):
        argv = list(argv)
        if argv[1] == "extract":
            gj = argv[argv.index("-p") + 1]
            seen["existed"] = os.path.exists(gj)

            class _CP:
                returncode = 0
            return _CP()

        class _CP2:
            returncode = 0
        return _CP2()

    monkeypatch.setattr(og.subprocess, "run", fake_run)
    poly = corridor_polygon([(45.0, 15.0), (45.0, 15.02)], buffer_km=1.0)
    extract_corridor(["/a.pbf"], poly, "/out.pbf")
    assert seen["existed"] is True


# ----------------------------------------------------------------- _parse_network (real pyosmium)

def _write_opl(path, nodes, ways):
    """nodes: list of (id, lat, lon); ways: list of (id, [node_ids], tags)."""
    import osmium
    from osmium.osm import mutable

    w = osmium.SimpleWriter(path)
    try:
        for nid, lat, lon in nodes:
            w.add_node(mutable.Node(id=nid, location=osmium.osm.Location(lon, lat)))
        for wid, refs, tags in ways:
            w.add_way(mutable.Way(id=wid, nodes=refs, tags=tags))
    finally:
        w.close()


@pytest.mark.needs_osmium
def test_parse_network_excludes_motorway_keeps_junction_and_categories(tmp_path):
    opl = str(tmp_path / "net.opl")
    nodes = [
        (1, 45.0, 15.0),
        (2, 45.0, 15.0032),     # ~250 m, kept
        (3, 45.0, 15.0064),     # ~250 m, JUNCTION (shared by track + residential)
        (4, 45.0, 15.0096),     # residential continues
        (5, 45.1, 15.0),        # motorway nodes -> must be absent
        (6, 45.1, 15.0032),
    ]
    ways = [
        (10, [1, 2, 3], {"highway": "track"}),
        (11, [3, 4], {"highway": "residential"}),
        (12, [5, 6], {"highway": "motorway"}),
    ]
    _write_opl(opl, nodes, ways)
    coords, edges = og._parse_network(opl, include_trails=False, min_segment_m=30.0)

    # motorway is excluded -> its nodes never appear.
    assert 5 not in coords and 6 not in coords
    # the shared junction node is preserved.
    assert 3 in coords
    # categories: track -> CAT_TRACK (1), residential -> CAT_MINOR (2).
    by_pair = {(u, v): cat for u, v, _, cat in edges}
    assert by_pair[(1, 2)] == CAT_TRACK
    assert by_pair[(2, 3)] == CAT_TRACK
    assert by_pair[(3, 4)] == CAT_MINOR
    # every edge length is positive and roughly the 250 m hop spacing.
    for _, _, L, _ in edges:
        assert L > 0
    assert edges[0][2] == pytest.approx(haversine_m(45.0, 15.0, 45.0, 15.0032), rel=1e-6)


@pytest.mark.needs_osmium
def test_parse_network_decimates_close_vertices(tmp_path):
    # 5 vertices spaced ~3.8 m (0.00005 deg) so the whole way is < min_segment_m: the
    # intermediates collapse to a single edge 1->5, and its length accumulates the true
    # sub-segment distance (sum of the small hops), not a single straight chord.
    opl = str(tmp_path / "dec.opl")
    step = 0.00005
    nodes = [(i + 1, 45.0, 15.0 + i * step) for i in range(5)]
    _write_opl(opl, nodes, [(20, [1, 2, 3, 4, 5], {"highway": "track"})])
    coords, edges = og._parse_network(opl, include_trails=False, min_segment_m=30.0)

    assert sorted(coords) == [1, 5]          # intermediates 2,3,4 dropped
    assert len(edges) == 1
    u, v, L, cat = edges[0]
    assert (u, v) == (1, 5)
    true_len = sum(haversine_m(45.0, 15.0 + i * step, 45.0, 15.0 + (i + 1) * step) for i in range(4))
    assert L == pytest.approx(true_len, rel=1e-9)  # accumulated, not straight-line shortcut


@pytest.mark.needs_osmium
def test_parse_network_skips_way_with_fewer_than_two_valid_nodes(tmp_path):
    # A runnable way with a single node yields seq < 2 -> the way is skipped (no edge),
    # and a normal 2-node way alongside it still parses (guards osm_graph.py:181).
    opl = str(tmp_path / "stub.opl")
    nodes = [(1, 45.0, 15.0), (2, 45.0, 15.0032)]
    ways = [
        (40, [1], {"highway": "track"}),          # single node -> len(seq) < 2 -> return
        (41, [1, 2], {"highway": "track"}),        # valid 2-node way -> one edge
    ]
    _write_opl(opl, nodes, ways)
    coords, edges = og._parse_network(opl, include_trails=False, min_segment_m=30.0)
    assert len(edges) == 1 and (edges[0][0], edges[0][1]) == (1, 2)


@pytest.mark.needs_osmium
def test_parse_network_keeps_far_apart_vertices(tmp_path):
    # The same 5-vertex way but spaced ~250 m apart -> nothing decimated (4 edges).
    opl = str(tmp_path / "far.opl")
    step = 0.0032
    nodes = [(i + 1, 45.0, 15.0 + i * step) for i in range(5)]
    _write_opl(opl, nodes, [(30, [1, 2, 3, 4, 5], {"highway": "track"})])
    coords, edges = og._parse_network(opl, include_trails=False, min_segment_m=30.0)
    assert sorted(coords) == [1, 2, 3, 4, 5]
    assert len(edges) == 4


@pytest.mark.needs_osmium
def test_parse_network_junction_breaks_decimation(tmp_path):
    # Close-spaced vertices (would otherwise collapse) but the middle one (node 3) is a
    # junction shared with a second way -> it is preserved, splitting the edge there.
    opl = str(tmp_path / "junc.opl")
    step = 0.00005  # ~3.8 m
    main = [(i + 1, 45.0, 15.0 + i * step) for i in range(5)]  # nodes 1..5
    # a crossing way that also uses node 3 -> node 3 becomes a junction (use>=2)
    cross = [(6, 45.0005, 15.0 + 2 * step), (3, 45.0, 15.0 + 2 * step)]
    nodes = main + [cross[0]]  # node 3 already in main list
    ways = [
        (40, [1, 2, 3, 4, 5], {"highway": "track"}),
        (41, [6, 3], {"highway": "residential"}),
    ]
    _write_opl(opl, nodes, ways)
    coords, edges = og._parse_network(opl, include_trails=False, min_segment_m=30.0)
    # node 3 is preserved (junction), so an edge ends/starts there even though it would
    # otherwise be decimated away.
    assert 3 in coords
    pairs = {(u, v) for u, v, _, _ in edges}
    assert any(v == 3 for u, v in pairs)  # the track edge breaks at the junction


@pytest.mark.needs_osmium
def test_parse_network_include_trails_admits_footway(tmp_path):
    opl = str(tmp_path / "trail.opl")
    nodes = [(1, 45.0, 15.0), (2, 45.0, 15.0032)]
    _write_opl(opl, nodes, [(50, [1, 2], {"highway": "footway"})])
    # Profile A rejects footway; Profile B (include_trails) admits it as CAT_PATH.
    c_a, e_a = og._parse_network(opl, include_trails=False)
    assert e_a == []
    c_b, e_b = og._parse_network(opl, include_trails=True)
    assert len(e_b) == 1 and e_b[0][3] == CAT_PATH


# ----------------------------------------------------------------- build_base_graph (mocked)

def _install_build_mocks(monkeypatch, coords, edges, eles):
    calls = {"extract": 0}

    def fake_extract(pbf_paths, poly, out):
        calls["extract"] += 1
        return out

    def fake_parse(pbf, include_trails, min_segment_m=30.0):
        return dict(coords), list(edges)

    class FakeDEM:
        def sample_many(self, pts):
            return list(eles)

        def close(self):
            pass

    def fake_dem(lonlat, dem_dir):
        return FakeDEM()

    monkeypatch.setattr(og, "extract_corridor", fake_extract)
    monkeypatch.setattr(og, "_parse_network", fake_parse)
    monkeypatch.setattr(og, "_ensure_dem", fake_dem)
    return calls


def test_build_base_graph_directed_pairs_and_layout(monkeypatch):
    coords = {100: (15.0, 45.0), 101: (15.0032, 45.0), 102: (15.0064, 45.0)}
    edges = [(100, 101, 250.0, CAT_TRACK), (101, 102, 250.0, CAT_MINOR)]
    eles = [100.0, 130.0, 100.0]  # ids sorted: 100,101,102
    calls = _install_build_mocks(monkeypatch, coords, edges, eles)

    base = build_base_graph(["x.pbf"], [(45.0, 15.0), (45.0, 15.0064)], 1.0, False, "/tmp/dem")

    assert calls["extract"] == 1
    assert base.n == 3  # number of unique node ids
    assert len(base.src) == len(base.dst) == 2 * len(edges)  # both directions per edge
    # forward/backward pairs: dst/src swapped and dz sign-flipped between the pair.
    for k in range(len(edges)):
        assert base.src[2 * k] == base.dst[2 * k + 1]
        assert base.dst[2 * k] == base.src[2 * k + 1]
        assert base.dz[2 * k] == pytest.approx(-base.dz[2 * k + 1])
        assert base.length[2 * k] == base.length[2 * k + 1]
        assert base.cls[2 * k] == base.cls[2 * k + 1]
    # deg == bincount of src.
    assert np.array_equal(base.deg, np.bincount(base.src, minlength=base.n))
    assert base.kdtree is not None
    assert base.scale_x == pytest.approx(math.cos(math.radians(45.0)), rel=1e-6)


def test_build_base_graph_dz_clipped_to_max_grade(monkeypatch):
    # 200 m rise over a 250 m segment is grade 0.8; with max_grade 0.5 it clips to +/-125.
    coords = {1: (15.0, 45.0), 2: (15.0032, 45.0)}
    edges = [(1, 2, 250.0, CAT_TRACK)]
    eles = [100.0, 300.0]  # +200 m
    _install_build_mocks(monkeypatch, coords, edges, eles)
    base = build_base_graph(["x.pbf"], [(45.0, 15.0), (45.0, 15.0032)], 1.0, False, "/tmp/dem", max_grade=0.5)
    assert base.dz[0] == pytest.approx(125.0)
    assert base.dz[1] == pytest.approx(-125.0)


def test_build_base_graph_dz_unclipped_when_within_grade(monkeypatch):
    coords = {1: (15.0, 45.0), 2: (15.0032, 45.0)}
    edges = [(1, 2, 250.0, CAT_TRACK)]
    eles = [100.0, 130.0]  # +30 m over 250 m = grade 0.12 < 0.5, untouched
    _install_build_mocks(monkeypatch, coords, edges, eles)
    base = build_base_graph(["x.pbf"], [(45.0, 15.0), (45.0, 15.0032)], 1.0, False, "/tmp/dem")
    assert base.dz[0] == pytest.approx(30.0)


def test_build_base_graph_nan_elevation_zeroed(monkeypatch):
    coords = {1: (15.0, 45.0), 2: (15.0032, 45.0)}
    edges = [(1, 2, 250.0, CAT_TRACK)]
    eles = [float("nan"), 50.0]  # NaN -> nan_to_num -> 0.0
    _install_build_mocks(monkeypatch, coords, edges, eles)
    base = build_base_graph(["x.pbf"], [(45.0, 15.0), (45.0, 15.0032)], 1.0, False, "/tmp/dem")
    assert base.ele[0] == 0.0
    assert base.dz[0] == pytest.approx(50.0)  # 50 - 0


def test_build_base_graph_empty_edges_raises(monkeypatch):
    _install_build_mocks(monkeypatch, {}, [], [])
    with pytest.raises(RuntimeError, match="no routable ways"):
        build_base_graph(["x.pbf"], [(45.0, 15.0), (45.0, 15.0032)], 1.0, False, "/tmp/dem")


# ----------------------------------------------------------------- get_or_build_base (cache)

def test_basegraph_version_is_int():
    assert isinstance(BASEGRAPH_VERSION, int)


def _tiny_base():
    base, _ = line_graph(n=3)
    return base


def test_get_or_build_miss_builds_once_and_writes_pkl(tmp_path):
    counter = {"n": 0}

    def build_fn():
        counter["n"] += 1
        return _tiny_base()

    cache = str(tmp_path / "cache")
    base = get_or_build_base(cache, "sloA", build_fn)
    assert counter["n"] == 1
    assert isinstance(base, BaseGraph)
    expected = os.path.join(cache, f"base_sloA_v{BASEGRAPH_VERSION}.pkl")
    assert os.path.exists(expected)  # pickle written, filename carries the version token


def test_get_or_build_hit_does_not_rebuild(tmp_path):
    counter = {"n": 0}

    def build_fn():
        counter["n"] += 1
        return _tiny_base()

    cache = str(tmp_path / "cache")
    get_or_build_base(cache, "k", build_fn)
    get_or_build_base(cache, "k", build_fn)  # second call: cache hit (pkl on disk)
    assert counter["n"] == 1


def test_get_or_build_hit_from_disk(tmp_path):
    # The cached pkl persists on disk, so a later call loads it instead of rebuilding.
    counter = {"n": 0}

    def build_fn():
        counter["n"] += 1
        return _tiny_base()

    cache = str(tmp_path / "cache")
    first = get_or_build_base(cache, "disk", build_fn)
    second = get_or_build_base(cache, "disk", build_fn)
    assert counter["n"] == 1  # loaded from disk, build_fn NOT called again
    assert second.n == first.n


def test_get_or_build_corrupt_pkl_rebuilds(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f"base_bad_v{BASEGRAPH_VERSION}.pkl")
    with open(path, "wb") as f:
        f.write(b"\x00\x01not a pickle\xff")  # garbage -> unpickle raises -> treated as miss

    counter = {"n": 0}

    def build_fn():
        counter["n"] += 1
        return _tiny_base()

    base = get_or_build_base(cache, "bad", build_fn)  # must not raise
    assert counter["n"] == 1
    assert isinstance(base, BaseGraph)
    # the rebuilt graph is re-pickled over the garbage and now loads cleanly.
    with open(path, "rb") as f:
        reloaded = pickle.load(f)
    assert reloaded.n == base.n


def test_get_or_build_version_in_filename(tmp_path):
    cache = str(tmp_path / "cache")
    get_or_build_base(cache, "ver", lambda: _tiny_base())
    names = os.listdir(cache)
    assert any(f"_v{BASEGRAPH_VERSION}.pkl" in n and n.startswith("base_ver_") for n in names)


# ----------------------------------------------------------------- _ensure_dem (real FABDEM)

_FABDEM_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "fabdem")
_HAVE_FABDEM = os.path.isfile(os.path.join(_FABDEM_DIR, "N45E014_FABDEM_V1-2.tif"))


@pytest.mark.integration
@pytest.mark.needs_rasterio
@pytest.mark.skipif(not _HAVE_FABDEM, reason="local FABDEM tile N45E014 not present")
def test_ensure_dem_returns_working_sampler():
    """_ensure_dem wraps ensure_fabdem with the lonlat bbox; against the real local tile it
    yields a DEMSampler that returns a plausible bare-earth elevation."""
    pytest.importorskip("rasterio")
    lonlat = np.array([[14.5, 45.5], [14.6, 45.6]])  # (lon, lat) inside the N45/E014 tile
    sampler = og._ensure_dem(lonlat, _FABDEM_DIR)
    try:
        ele = sampler.sample(45.5, 14.5)
        assert ele is None or (0.0 <= ele < 3000.0)
    finally:
        sampler.close()
