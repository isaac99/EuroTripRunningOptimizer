"""
Build a routable, elevation-weighted graph for a corridor of the course.

Pipeline (TECH_SPEC.md S1/S4):
  corridor polygon (shapely buffer) -> osmium extract from each country .pbf + merge
  -> pyosmium parse with the runnable-way predicates -> drape Copernicus DEM elevation
  -> directed edge arrays (length + signed dz). Edge weights are computed separately so
     cost-slider changes only need a fast re-weight + re-route, not a rebuild.

BaseGraph (the slow, parameter-independent part) is pickle-cached to disk.
Heavy deps (numpy/scipy/shapely/osmium/rasterio) only load here -- container, not host.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .cost import CostParams, haversine_m, segment_equivalent_distance_array
from .dem import DEMSampler, download_tiles, ensure_fabdem, tiles_for_bbox
from .osm_filters import ROAD_CATEGORY, way_allowed


# Surface categories: granular enough to (a) show the road/track/path breakdown and
# (b) let the cost steer off big roads / onto trails. Named so cost logic reads by meaning,
# not magic numbers; road codes come straight from osm_filters.ROAD_CATEGORY (single source).
CAT_PATH, CAT_TRACK, CAT_MINOR, CAT_TERTIARY, CAT_SECONDARY, CAT_PRIMARY = 0, 1, 2, 3, 4, 5
CATEGORY_NAMES = {CAT_PATH: "path", CAT_TRACK: "track", CAT_MINOR: "minor",
                  CAT_TERTIARY: "tertiary", CAT_SECONDARY: "secondary", CAT_PRIMARY: "primary"}


def _hw_category(hw: str) -> int:
    cat = ROAD_CATEGORY.get(hw)
    if cat is not None:
        return cat                 # primary/secondary/tertiary/minor road (a car can follow)
    if hw == "track":
        return CAT_TRACK           # unpaved farm/forest road
    return CAT_PATH                # path/footway/trail/steps: on foot


def class_multiplier_array(cls: np.ndarray, params: CostParams) -> np.ndarray:
    """Per-edge cost multiplier from surface preferences (steers the route, not the stats)."""
    m = np.ones(cls.shape, dtype=np.float64)
    m[(cls == CAT_PRIMARY) | (cls == CAT_SECONDARY)] = params.avoid_big_roads
    m[(cls == CAT_TRACK) | (cls == CAT_PATH)] = params.prefer_trails
    return m


@dataclass
class BaseGraph:
    """Parameter-independent corridor network. Edge weights are derived on demand."""
    lonlat: np.ndarray   # (N, 2) lon, lat
    ele: np.ndarray      # (N,) metres
    src: np.ndarray      # (E,) directed edge source indices
    dst: np.ndarray      # (E,) directed edge target indices
    length: np.ndarray   # (E,) horizontal metres
    dz: np.ndarray       # (E,) signed elevation change along src->dst
    cls: np.ndarray      # (E,) surface category code (see CATEGORY_NAMES)
    deg: np.ndarray      # (N,) out-degree per node (>=2 means a through-trail, not a dead-end)
    kdtree: cKDTree
    scale_x: float       # lon scaling for the kd-tree (cos(mean_lat))
    n: int

    def snap(self, lat: float, lon: float, tol_m: float = 200.0) -> int:
        """Snap to the nearest *through*-trail node within tol_m (checkpoints are approximate).

        Avoids snapping onto a dead-end spur, which would force an out-and-back at the checkpoint.
        Falls back to the nearest node if nothing better is within tolerance.
        """
        k = min(30, self.n)
        d, i = self.kdtree.query([lon * self.scale_x, lat], k=k)
        d = np.atleast_1d(d)
        i = np.atleast_1d(i)
        for dd, ii in zip(d, i):
            if dd * 111_000.0 <= tol_m and self.deg[int(ii)] >= 2:
                return int(ii)
        return int(i[0])


def weighted_csr(base: BaseGraph, params: CostParams) -> csr_matrix:
    """Directed effort-weight matrix for the given cost params (fast: vectorized).

    Effort = segment_equivalent_distance, then scaled by surface preference so the
    route can be steered off big roads / onto trails without distorting the reported
    effort stats (those use the unscaled cost).
    """
    w = segment_equivalent_distance_array(base.length, base.dz, params)
    w = w * class_multiplier_array(base.cls, params)
    return csr_matrix((w, (base.src, base.dst)), shape=(base.n, base.n))


# ----------------------------------------------------------------- corridor polygon

def corridor_polygon(points: list[tuple[float, float]], buffer_km: float):
    """Buffered polygon (in lon/lat) around a line of (lat, lon) points."""
    from shapely.affinity import scale
    from shapely.geometry import LineString

    mean_lat = sum(p[0] for p in points) / len(points)
    kx = math.cos(math.radians(mean_lat)) or 1.0
    line = LineString([(lon * kx, lat) for lat, lon in points])  # scale lon so buffer ~ isotropic
    poly = line.buffer(buffer_km / 111.0)
    poly = scale(poly, xfact=1.0 / kx, yfact=1.0, origin=(0, 0))
    return poly.simplify(0.001, preserve_topology=True)  # trim vertices for a fast extract


def _write_geojson(poly, path: str) -> None:
    from shapely.geometry import mapping

    with open(path, "w") as f:
        json.dump({"type": "Feature", "properties": {}, "geometry": mapping(poly)}, f)


def extract_corridor(pbf_paths: list[str], poly, out_pbf: str) -> str:
    """osmium extract the polygon from each .pbf, then merge into one corridor .pbf."""
    with tempfile.TemporaryDirectory() as td:
        gj = os.path.join(td, "poly.geojson")
        _write_geojson(poly, gj)
        parts = []
        for i, pbf in enumerate(pbf_paths):
            part = os.path.join(td, f"part{i}.osm.pbf")
            subprocess.run(["osmium", "extract", "-p", gj, "-o", part, "--overwrite", pbf], check=True)
            parts.append(part)
        if len(parts) == 1:
            subprocess.run(["osmium", "cat", parts[0], "-o", out_pbf, "--overwrite"], check=True)
        else:
            subprocess.run(["osmium", "merge", *parts, "-o", out_pbf, "--overwrite"], check=True)
    return out_pbf


# ----------------------------------------------------------------- parse network

def _parse_network(pbf: str, include_trails: bool, min_segment_m: float = 30.0):
    """Return (coords: osmid->(lon,lat), edges: list[(u,v,length_m,cat)]) for runnable ways.

    DEM-resolution decimation: within each way, intermediate vertices closer than
    ``min_segment_m`` to the last kept vertex are dropped -- but every junction (a node
    used by >=2 ways) and every way endpoint is preserved, so the network topology and
    connectivity are unchanged. This makes edges long enough for the 30 m DEM to resolve
    *real* slope; without it ~80% of edges are sub-30 m and their elevation deltas are
    dominated by DEM sampling noise, which (under the climb penalty) corrupts routing.
    Edge length accumulates the true sub-segment distance, so horizontal km is preserved.
    """
    import osmium

    # Pass 1: count node usage across runnable ways -> a node used by >=2 ways is a junction.
    use: dict[int, int] = defaultdict(int)

    class Counter(osmium.SimpleHandler):
        def way(self, w):
            tags = {t.k: t.v for t in w.tags}
            if not way_allowed(tags, include_trails):
                return
            for nr in w.nodes:
                use[nr.ref] += 1

    Counter().apply_file(pbf, locations=False)

    coords: dict[int, tuple[float, float]] = {}
    edges: list[tuple[int, int, float, int]] = []

    # Pass 2: build decimated, junction-preserving edges.
    class Handler(osmium.SimpleHandler):
        def way(self, w):
            tags = {t.k: t.v for t in w.tags}
            if not way_allowed(tags, include_trails):
                return
            cat = _hw_category(tags.get("highway"))
            seq = [(nr.ref, nr.location.lon, nr.location.lat)
                   for nr in w.nodes if nr.location.valid()]
            if len(seq) < 2:
                return
            uref, ulon, ulat = seq[0]
            coords[uref] = (ulon, ulat)
            acc = 0.0
            for i in range(1, len(seq)):
                a = seq[i - 1]
                bref, blon, blat = seq[i]
                acc += haversine_m(a[2], a[1], blat, blon)
                keep = (use[bref] >= 2) or (i == len(seq) - 1) or (acc >= min_segment_m)
                if keep and acc > 0 and bref != uref:
                    coords[bref] = (blon, blat)
                    edges.append((uref, bref, acc, cat))
                    uref, ulon, ulat = bref, blon, blat
                    acc = 0.0

    Handler().apply_file(pbf, locations=True)
    return coords, edges


# ----------------------------------------------------------------- DEM

def _ensure_dem(lonlat: np.ndarray, dem_dir: str) -> DEMSampler:
    # Bare-earth FABDEM (forests + buildings removed) -- avoids the ~2x ascent inflation
    # the Copernicus DSM produces under tree canopy / over buildings.
    return ensure_fabdem(
        float(lonlat[:, 1].min()), float(lonlat[:, 0].min()),
        float(lonlat[:, 1].max()), float(lonlat[:, 0].max()), dem_dir,
    )


# ----------------------------------------------------------------- build (slow)

def build_base_graph(pbf_paths, corridor_pts, buffer_km, include_trails, dem_dir,
                     min_segment_m: float = 30.0, max_grade: float = 0.5) -> BaseGraph:
    poly = corridor_polygon(corridor_pts, buffer_km)
    with tempfile.TemporaryDirectory() as td:
        corridor_pbf = os.path.join(td, "corridor.osm.pbf")
        extract_corridor(pbf_paths, poly, corridor_pbf)
        coords, edges = _parse_network(corridor_pbf, include_trails, min_segment_m)
    if not edges:
        raise RuntimeError("no routable ways found in corridor")

    ids = sorted({a for a, b, _, _ in edges} | {b for a, b, _, _ in edges})
    idx = {oid: i for i, oid in enumerate(ids)}
    n = len(ids)
    lonlat = np.array([coords[oid] for oid in ids], dtype=np.float64)

    dem = _ensure_dem(lonlat, dem_dir)
    ele = np.nan_to_num(np.array(dem.sample_many([(lat, lon) for lon, lat in lonlat]), dtype=np.float64), nan=0.0)
    dem.close()

    # Directed arrays: each undirected segment yields both directions (dz sign flips).
    e = len(edges)
    src = np.empty(2 * e, dtype=np.int32)
    dst = np.empty(2 * e, dtype=np.int32)
    length = np.empty(2 * e, dtype=np.float64)
    dz = np.empty(2 * e, dtype=np.float64)
    cls = np.empty(2 * e, dtype=np.int8)
    for k, (a, b, L, cat) in enumerate(edges):
        ia, ib = idx[a], idx[b]
        d = ele[ib] - ele[ia]
        src[2 * k], dst[2 * k], length[2 * k], dz[2 * k], cls[2 * k] = ia, ib, L, d, cat
        src[2 * k + 1], dst[2 * k + 1], length[2 * k + 1], dz[2 * k + 1], cls[2 * k + 1] = ib, ia, L, -d, cat

    # Despike: clip each edge to a max plausible grade. Even at ~30 m spacing the Copernicus
    # DSM throws occasional building/canopy/void spikes; a >max_grade delta over a runnable
    # segment is noise, not terrain (and unrunnable anyway). Bounds residual ascent inflation.
    np.clip(dz, -max_grade * length, max_grade * length, out=dz)

    deg = np.bincount(src, minlength=n).astype(np.int32)  # out-degree per node, for snapping
    kx = math.cos(math.radians(float(lonlat[:, 1].mean()))) or 1.0
    kdtree = cKDTree(np.column_stack([lonlat[:, 0] * kx, lonlat[:, 1]]))
    return BaseGraph(lonlat=lonlat, ele=ele, src=src, dst=dst, length=length, dz=dz,
                     cls=cls, deg=deg, kdtree=kdtree, scale_x=kx, n=n)


# Bump when the BaseGraph layout or build logic changes, so stale .pkl caches are ignored.
# (Loading a pickle whose dataclass fields no longer match silently yields a broken graph --
# exactly what happened when the `deg` field was added: snap() crashed on old caches.)
BASEGRAPH_VERSION = 2


def get_or_build_base(cache_dir: str, key: str, build_fn) -> BaseGraph:
    """Load a cached BaseGraph by key, or build it once and cache it.

    The version token in the filename invalidates caches built by an older layout; a corrupt
    or layout-incompatible pickle is treated as a cache miss and rebuilt rather than crashing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"base_{key}_v{BASEGRAPH_VERSION}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass  # stale / corrupt / layout-changed -> fall through and rebuild
    base = build_fn()
    with open(path, "wb") as f:
        pickle.dump(base, f)
    return base
