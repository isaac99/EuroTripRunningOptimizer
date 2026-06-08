"""
Route between checkpoints (fixed order) on a BaseGraph + an effort-weight matrix.

One Dijkstra per leg (single-source on the directed CSR, reconstruct to the target),
concatenated into the full route. The weight matrix comes from osm_graph.weighted_csr,
so swapping cost params is cheap (no rebuild).
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .cost import CostParams, analyze_polyline
from .osm_graph import CATEGORY_NAMES, BaseGraph

Point = tuple[float, float, float]  # lat, lon, ele


@dataclass
class LegResult:
    name: str
    points: list[Point]
    horizontal_km: float
    ascent_m: float
    descent_m: float
    effective_km: float


@dataclass
class RouteResult:
    points: list[Point]
    legs: list[LegResult]
    horizontal_km: float
    ascent_m: float
    descent_m: float
    effective_km: float
    surface_km: dict  # {'road':.., 'track':.., 'path':..}


def _reconstruct(pred, src: int, dst: int) -> list[int] | None:
    out: list[int] = []
    cur = dst
    while cur != src and cur >= 0:
        out.append(cur)
        cur = int(pred[cur])
    if cur != src:
        return None  # unreachable
    out.append(src)
    out.reverse()
    return out


def route_checkpoints(base: BaseGraph, weight: csr_matrix,
                      checkpoints: list[tuple[str, float, float]],
                      params: CostParams = CostParams()) -> RouteResult:
    """checkpoints: ordered (name, lat, lon). Returns the concatenated optimal route + stats."""
    snapped = [base.snap(lat, lon) for _, lat, lon in checkpoints]
    # (src,dst) -> (category, length) lookup for the surface breakdown.
    emap = {(s, d): (c, l) for s, d, c, l in
            zip(base.src.tolist(), base.dst.tolist(), base.cls.tolist(), base.length.tolist())}
    surf = {c: 0.0 for c in CATEGORY_NAMES}

    legs: list[LegResult] = []
    full: list[Point] = []

    for k in range(len(snapped) - 1):
        s, t = snapped[k], snapped[k + 1]
        _, pred = dijkstra(weight, directed=True, indices=s, return_predecessors=True)
        node_path = _reconstruct(pred, s, t)
        if node_path is None:
            raise RuntimeError(f"no path: {checkpoints[k][0]} -> {checkpoints[k + 1][0]}")
        for u, v in zip(node_path, node_path[1:]):
            e = emap.get((u, v))
            if e:
                surf[e[0]] += e[1]
        pts = [(float(base.lonlat[i, 1]), float(base.lonlat[i, 0]), float(base.ele[i])) for i in node_path]
        st = analyze_polyline(pts, params)
        legs.append(LegResult(
            name=f"{checkpoints[k][0]} -> {checkpoints[k + 1][0]}",
            points=pts, horizontal_km=st["horizontal_km"], ascent_m=st["ascent_m"],
            descent_m=st["descent_m"], effective_km=st["equivalent_km"],
        ))
        full += pts if not full else pts[1:]  # avoid duplicating the shared checkpoint node

    tot = analyze_polyline(full, params)
    return RouteResult(
        points=full, legs=legs, horizontal_km=tot["horizontal_km"], ascent_m=tot["ascent_m"],
        descent_m=tot["descent_m"], effective_km=tot["equivalent_km"],
        surface_km={CATEGORY_NAMES[c]: round(m / 1000, 1) for c, m in surf.items()},
    )
