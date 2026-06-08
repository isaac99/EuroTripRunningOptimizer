"""
Geometric 'shape' metrics for a routed polyline -- the layer that lets us test
for *weird-looking* routes, which the cost-model unit tests cannot.

A route can be perfectly cost-optimal yet look insane: a Manhattan staircase
through a grid of field tracks, or a big detour loop. Those are emergent
properties of the graph + snapping + Dijkstra tie-breaking, not of the cost
formula -- so we quantify the geometry itself and assert on it.

All metrics are pure-Python (math only, like cost.py): no numpy, so they run on
the host and in fast unit tests.

Metric meanings (per leg, points = list of (lat, lon, ...)):
  detour_ratio     path length / straight-line endpoint distance. 1.0 = straight.
                   A square grid corner-to-corner is ~1.41 by construction.
  turn_deg_per_km  total absolute heading change per km. A smooth road is small;
                   a sawtooth is huge. Density-style, so leg length doesn't bias it.
  sharp_kinks      count of vertices where heading changes by > SHARP_DEG.
  reversals        times the route crosses from one side of the straight line to
                   the other (the sawtooth signature).
  backtrack_frac   fraction of distance spent moving *away* from the destination.
"""
from __future__ import annotations

import math

from .cost import haversine_m

SHARP_DEG = 60.0   # a kink sharper than this is a "sharp turn"


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, in degrees [-180, 180]."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(x, y))


def _angle_diff(b1: float, b2: float) -> float:
    """Signed smallest difference b2 - b1, wrapped to [-180, 180]."""
    return (b2 - b1 + 180.0) % 360.0 - 180.0


def leg_geometry(points: list[tuple[float, float, ...]]) -> dict:
    """Geometric weirdness metrics for one leg's polyline (points = (lat, lon, ...))."""
    n = len(points)
    if n < 2:
        return {"n_points": n, "length_km": 0.0, "straight_km": 0.0,
                "detour_ratio": None, "turn_deg_per_km": 0.0,
                "sharp_kinks": 0, "reversals": 0, "backtrack_frac": 0.0}

    seglen = [haversine_m(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
              for i in range(n - 1)]
    length = sum(seglen)
    straight = haversine_m(points[0][0], points[0][1], points[-1][0], points[-1][1])
    detour = (length / straight) if straight > 1.0 else None

    bearings = [_bearing(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
                for i in range(n - 1)]
    turns = [abs(_angle_diff(bearings[i], bearings[i + 1])) for i in range(len(bearings) - 1)]
    total_turn = sum(turns)
    sharp = sum(1 for t in turns if t > SHARP_DEG)
    turn_per_km = total_turn / (length / 1000.0) if length > 0 else 0.0

    # Reversals: how many times the path crosses the straight A->B line, measured by
    # sign flips of each vertex's perpendicular offset from that line (with a deadband
    # so micro-wiggle near the line doesn't count). An L stays on one side (0); a
    # sawtooth weaves back and forth (many). This is the staircase detector.
    reversals = 0
    backtrack_m = 0.0
    if straight > 1.0:
        lat0, lon0 = points[0][0], points[0][1]
        kx = math.cos(math.radians(lat0))

        def _xy(p):  # local equirectangular metres relative to the start point
            return ((p[1] - lon0) * 111_320.0 * kx, (p[0] - lat0) * 110_540.0)

        bx, by = _xy(points[-1])
        dn = math.hypot(bx, by) or 1.0
        deadband = max(15.0, 0.02 * dn)
        last_sign = 0
        for p in points:
            px, py = _xy(p)
            off = (bx * py - by * px) / dn   # signed perpendicular distance to the A->B line
            if abs(off) < deadband:
                continue
            s = 1 if off > 0 else -1
            if last_sign and s != last_sign:
                reversals += 1
            last_sign = s

        dest = _bearing(lat0, lon0, points[-1][0], points[-1][1])
        backtrack_m = sum(seglen[i] for i in range(len(bearings))
                          if math.cos(math.radians(_angle_diff(dest, bearings[i]))) < 0)

    return {
        "n_points": n,
        "length_km": length / 1000.0,
        "straight_km": straight / 1000.0,
        "detour_ratio": detour,
        "turn_deg_per_km": turn_per_km,
        "sharp_kinks": sharp,
        "reversals": reversals,
        "backtrack_frac": (backtrack_m / length) if length > 0 else 0.0,
    }
