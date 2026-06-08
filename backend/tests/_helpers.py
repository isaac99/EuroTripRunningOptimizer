"""Shared test helpers — synthetic in-memory BaseGraph construction.

Building a real ``BaseGraph`` (osm_graph.build_base_graph) needs the osmium CLI,
hundreds of MB of .pbf, and the DEM tiles. For unit-testing the routing / recon /
re-weight logic we instead hand-build a tiny graph with a known topology, mirroring
exactly how ``build_base_graph`` lays out its directed arrays (both directions per
undirected edge, dz sign-flipped, despike clip, out-degree, lon-scaled kd-tree).

Not named ``test_*`` so pytest does not collect it as a test module.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from app.cost import haversine_m
from app.osm_graph import BaseGraph, CAT_PATH


def build_base_graph_from(nodes, edges, max_grade: float = 0.5) -> BaseGraph:
    """Construct a BaseGraph from a small explicit description.

    nodes : list of (lon, lat, ele)            -- node index = position in this list
    edges : list of (u_idx, v_idx[, cat])      -- UNDIRECTED; each becomes two directed
                                                  arcs. cat defaults to CAT_PATH.
    Lengths are real great-circle metres between the node coords. dz is the elevation
    delta along src->dst, despiked to +/- max_grade*length (as build_base_graph does).
    """
    lonlat = np.array([(lon, lat) for lon, lat, _ in nodes], dtype=np.float64)
    ele = np.array([e for _, _, e in nodes], dtype=np.float64)
    n = len(nodes)

    norm = []
    for edge in edges:
        if len(edge) == 3:
            u, v, cat = edge
        else:
            u, v = edge
            cat = CAT_PATH
        norm.append((u, v, cat))

    e = len(norm)
    src = np.empty(2 * e, dtype=np.int32)
    dst = np.empty(2 * e, dtype=np.int32)
    length = np.empty(2 * e, dtype=np.float64)
    dz = np.empty(2 * e, dtype=np.float64)
    cls = np.empty(2 * e, dtype=np.int8)
    for k, (a, b, cat) in enumerate(norm):
        L = haversine_m(lonlat[a, 1], lonlat[a, 0], lonlat[b, 1], lonlat[b, 0])
        d = ele[b] - ele[a]
        src[2 * k], dst[2 * k], length[2 * k], dz[2 * k], cls[2 * k] = a, b, L, d, cat
        src[2 * k + 1], dst[2 * k + 1], length[2 * k + 1], dz[2 * k + 1], cls[2 * k + 1] = b, a, L, -d, cat

    np.clip(dz, -max_grade * length, max_grade * length, out=dz)
    deg = np.bincount(src, minlength=n).astype(np.int32)
    kx = math.cos(math.radians(float(lonlat[:, 1].mean()))) or 1.0
    kdtree = cKDTree(np.column_stack([lonlat[:, 0] * kx, lonlat[:, 1]]))
    return BaseGraph(lonlat=lonlat, ele=ele, src=src, dst=dst, length=length, dz=dz,
                     cls=cls, deg=deg, kdtree=kdtree, scale_x=kx, n=n)


def line_graph(n: int = 5, lat0: float = 45.0, lon0: float = 15.0,
               dlon: float = 0.0027, eles=None):
    """A simple connected chain 0-1-2-...-(n-1) heading east (~210 m hops at 45 deg).

    Returns (base_graph, nodes). eles defaults to flat 100 m everywhere.
    """
    if eles is None:
        eles = [100.0] * n
    nodes = [(lon0 + i * dlon, lat0, eles[i]) for i in range(n)]
    edges = [(i, i + 1) for i in range(n - 1)]
    return build_base_graph_from(nodes, edges), nodes


def grid_graph(n: int = 5, lat0: float = 45.0, lon0: float = 15.0,
               dlon: float = 0.0027, ele: float = 100.0, cat=CAT_PATH):
    """An n x n lattice with only orthogonal edges -- a stylized field-track grid,
    the structure behind the real coastal-plain 'staircase'. Spacing is equal in
    metres on both axes (dlat = dlon * cos(lat)), so a corner-to-corner shortest
    path is a Manhattan walk ~sqrt(2) longer than the straight line, with many
    equal-cost representatives.

    Returns (base_graph, coord) where coord(r, c) -> (lat, lon) of node (r, c)
    and the node index of (r, c) is r * n + c.
    """
    dlat = dlon * math.cos(math.radians(lat0))
    nodes = [(lon0 + c * dlon, lat0 + r * dlat, ele) for r in range(n) for c in range(n)]

    def idx(r, c):
        return r * n + c

    edges = []
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                edges.append((idx(r, c), idx(r, c + 1), cat))
            if r + 1 < n:
                edges.append((idx(r, c), idx(r + 1, c), cat))

    def coord(r, c):
        return (lat0 + r * dlat, lon0 + c * dlon)

    return build_base_graph_from(nodes, edges), coord
