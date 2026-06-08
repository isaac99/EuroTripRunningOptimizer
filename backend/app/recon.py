"""Fold real reconnaissance GPS + barometric traces back into the route as ground truth.

Even bare-earth FABDEM at 30 m is an *estimate*; a barometric watch trace run on the actual
ground is the truth. Whole-route recon (the user can pre-run the course over time) lets us
replace the modelled elevation with measured elevation wherever we have a trace. This module:

  (1) recon_report  -- quantify how wrong the DEM was on a recon'd leg (vertical error,
                       ascent and effective-km under DEM vs measured), so you can see which
                       legs the model mis-judged and by how much.
  (2) reoptimize_with_recon -- override the graph's node elevations with the recon trace
                       (within a snap radius) and re-route, so the chosen line is decided on
                       real data where we have it.

(1) is pure-Python (testable without the heavy stack). (2) needs the graph (numpy/scipy).
"""
from __future__ import annotations

from .cost import CostParams, analyze_polyline, haversine_m


def _nearest_recon_ele(lat: float, lon: float, recon, max_dist_m: float):
    """Elevation of the nearest recon point within max_dist_m, else None. O(len(recon))."""
    best = None
    bestd = max_dist_m
    for rlat, rlon, rele in recon:
        d = haversine_m(lat, lon, rlat, rlon)
        if d <= bestd:
            bestd = d
            best = rele
    return best


def map_recon_onto(points, recon, max_dist_m: float = 40.0):
    """For each (lat, lon, ...) in points, the nearest recon elevation within max_dist_m (or None)."""
    return [_nearest_recon_ele(p[0], p[1], recon, max_dist_m) for p in points]


def recon_report(route_points, recon, params: CostParams = CostParams(), max_dist_m: float = 40.0) -> dict:
    """Compare DEM-estimated vs recon-measured elevation along a route leg.

    route_points: [(lat, lon, dem_ele), ...]   recon: [(lat, lon, baro_ele), ...]
    Returns coverage, vertical-error stats, and ascent/effective-km under DEM vs measured
    truth over the recon-covered span. Uses a tighter hysteresis for the recon profile
    (barometric data is much cleaner than a DEM).
    """
    mapped = map_recon_onto(route_points, recon, max_dist_m)
    covered = [(rp, m) for rp, m in zip(route_points, mapped) if m is not None]
    if len(covered) < 2:
        return {"coverage": 0.0, "covered_points": len(covered)}

    dem_seg = [(rp[0], rp[1], rp[2] if rp[2] is not None else 0.0) for rp, _ in covered]
    recon_seg = [(rp[0], rp[1], m) for rp, m in covered]
    errs = [abs((rp[2] if rp[2] is not None else 0.0) - m) for rp, m in covered]

    from dataclasses import replace
    recon_params = replace(params, min_gain_m=min(params.min_gain_m, 2.5))  # baro is clean
    a_dem = analyze_polyline(dem_seg, params)
    a_rec = analyze_polyline(recon_seg, recon_params)
    return {
        "coverage": len(covered) / len(route_points),
        "covered_points": len(covered),
        "mean_vert_error_m": sum(errs) / len(errs),
        "max_vert_error_m": max(errs),
        "ascent_dem_m": a_dem["ascent_m"],
        "ascent_recon_m": a_rec["ascent_m"],
        "effective_km_dem": a_dem["equivalent_km"],
        "effective_km_recon": a_rec["equivalent_km"],
    }


def reoptimize_with_recon(base, recon, checkpoints, params: CostParams = CostParams(),
                          radius_m: float = 40.0, max_grade: float = 0.5):
    """Override graph node elevations with the recon trace (within radius_m) and re-route.

    Container-side (numpy/scipy). `base` is a BaseGraph; `recon` is [(lat, lon, ele), ...];
    `checkpoints` is the ordered [(name, lat, lon), ...]. Returns a RouteResult computed on a
    graph whose elevation is measured truth wherever recon covers it, DEM elsewhere.
    """
    import numpy as np
    from dataclasses import replace
    from scipy.spatial import cKDTree

    from .osm_graph import weighted_csr
    from .router import route_checkpoints

    ele = base.ele.copy()
    if recon:
        kx = base.scale_x
        rtree = cKDTree(np.array([[rlon * kx, rlat] for rlat, rlon, _ in recon], dtype=np.float64))
        rele = np.array([r[2] for r in recon], dtype=np.float64)
        d, idx = rtree.query(np.column_stack([base.lonlat[:, 0] * kx, base.lonlat[:, 1]]))
        within = (d * 111_000.0) <= radius_m
        ele[within] = rele[idx[within]]

    dz = ele[base.dst] - ele[base.src]
    np.clip(dz, -max_grade * base.length, max_grade * base.length, out=dz)
    corrected = replace(base, ele=ele, dz=dz)
    return route_checkpoints(corrected, weighted_csr(corrected, params), checkpoints, params)
