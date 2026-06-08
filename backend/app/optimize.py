"""
End-to-end optimization + caching, used by the CLI and the API.

The slow, parameter-independent BaseGraph (OSM corridor + DEM) is built once per
(mode, trails, buffer) and cached to disk. Cost-param changes only re-weight + re-route,
which is fast -- so the GUI sliders/trails toggle re-optimize in well under a second
after the first build.

CLI:
  python -m app.optimize --mode free
  python -m app.optimize --mode refine --trails
"""
from __future__ import annotations

import json
import os

from .cost import CostParams, analyze_polyline
from .dem import ensure_fabdem
from .gpx_io import Waypoint, build_gpx, load_checkpoints, load_track
from .osm_graph import build_base_graph, get_or_build_base, weighted_csr
from .router import route_checkpoints

GPX_DIR = os.environ.get("GPX_DIR", "gpx")
DATA_DIR = os.environ.get("DATA_DIR", "backend/data")
OSM_DIR = os.path.join(DATA_DIR, "osm")
DEM_DIR = os.path.join(DATA_DIR, "fabdem")  # bare-earth FABDEM tiles (extracted from the block zip)
OUT_DIR = os.path.join(DATA_DIR, "out")
CACHE_DIR = os.path.join(DATA_DIR, "cache")

PBFS = [os.path.join(OSM_DIR, "slovenia-latest.osm.pbf"),
        os.path.join(OSM_DIR, "croatia-latest.osm.pbf")]
CONTROLS = os.path.join(GPX_DIR, "EuroTrip2026 optimal controls.gpx")
DRAWN = os.path.join(GPX_DIR, "Final full eurotrip route 2026.gpx")

DEFAULT_BUFFER = {"free": 10.0, "refine": 1.5}


_drawn_dem = None  # drawn route resampled on the bare-earth DEM (cached per process)


def _drawn_on_dem():
    """Drawn route with elevation from the SAME DEM the optimizer uses, for a fair compare."""
    global _drawn_dem
    if _drawn_dem is None:
        pts = load_track(DRAWN)
        las = [la for la, _, _ in pts]
        los = [lo for _, lo, _ in pts]
        sampler = ensure_fabdem(min(las), min(los), max(las), max(los), DEM_DIR)
        ele = sampler.sample_many([(la, lo) for la, lo, _ in pts])
        sampler.close()
        _drawn_dem = [(la, lo, e if e is not None else 0.0) for (la, lo, _), e in zip(pts, ele)]
    return _drawn_dem


def _corridor(mode: str, buffer_km: float | None):
    cps = load_checkpoints(CONTROLS)
    if mode == "free":
        corridor_pts = [(c.lat, c.lon) for c in cps]
    elif mode == "refine":
        corridor_pts = [(lat, lon) for lat, lon, _ in load_track(DRAWN)]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    buf = buffer_km or DEFAULT_BUFFER[mode]
    return cps, corridor_pts, buf


def optimize_route(mode: str = "free", include_trails: bool = False,
                   params: CostParams = CostParams(), buffer_km: float | None = None) -> dict:
    """Compute the optimal route for the given settings. Returns stats + GeoJSON + GPX."""
    os.makedirs(OUT_DIR, exist_ok=True)
    cps, corridor_pts, buf = _corridor(mode, buffer_km)
    cp_tuples = [(c.name, c.lat, c.lon) for c in cps]

    key = f"{mode}_{'trails' if include_trails else 'roads'}_{buf:g}"
    base = get_or_build_base(
        CACHE_DIR, key,
        lambda: build_base_graph(PBFS, corridor_pts, buf, include_trails, DEM_DIR),
    )
    weight = weighted_csr(base, params)
    res = route_checkpoints(base, weight, cp_tuples, params)
    ds = analyze_polyline(_drawn_on_dem(), params)  # drawn route on the SAME DEM + params

    waypoints = [Waypoint(c.name, c.lat, c.lon, c.ele) for c in cps]
    name = f"EuroTrip optimized ({mode}{'+trails' if include_trails else ''})"
    gpx = build_gpx(res.points, waypoints, name=name)
    out_gpx = os.path.join(OUT_DIR, f"optimized_{key}.gpx")
    with open(out_gpx, "w", encoding="utf-8") as f:  # reuse the string we just built (no re-serialize)
        f.write(gpx)

    return {
        "mode": mode, "include_trails": include_trails, "buffer_km": buf,
        "stats": {
            "horizontal_km": round(res.horizontal_km, 1),
            "ascent_m": round(res.ascent_m), "descent_m": round(res.descent_m),
            "effective_km": round(res.effective_km, 1), "points": len(res.points),
            "surface_km": res.surface_km,
        },
        "drawn_stats": {
            "horizontal_km": round(ds["horizontal_km"], 1), "ascent_m": round(ds["ascent_m"]),
            "descent_m": round(ds["descent_m"]), "effective_km": round(ds["equivalent_km"], 1),
        },
        "legs": [{"leg": l.name, "horizontal_km": round(l.horizontal_km, 1),
                  "ascent_m": round(l.ascent_m), "effective_km": round(l.effective_km, 1)}
                 for l in res.legs],
        "route": {"type": "Feature", "properties": {},
                  "geometry": {"type": "LineString",
                               "coordinates": [[lon, lat, round(e, 1)] for lat, lon, e in res.points]}},
        "checkpoints": {"type": "FeatureCollection",
                        "features": [{"type": "Feature", "properties": {"name": c.name},
                                      "geometry": {"type": "Point", "coordinates": [c.lon, c.lat]}}
                                     for c in cps]},
        "gpx": gpx,
        "gpx_file": out_gpx,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="free", choices=["free", "refine"])
    ap.add_argument("--trails", action="store_true")
    ap.add_argument("--buffer", type=float, default=None)
    args = ap.parse_args()
    out = optimize_route(args.mode, args.trails, CostParams(), args.buffer)
    out_print = {k: v for k, v in out.items() if k not in ("route", "checkpoints", "gpx")}
    print(json.dumps(out_print, indent=2))
