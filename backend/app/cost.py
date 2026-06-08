"""
Effort-based cost model for the EuroTrip route optimizer.

Core idea: turn each real-world segment (horizontal length + elevation change)
into an "equivalent flat distance" -- the flat-ground distance that would cost
the same running effort. The router then simply minimizes total equivalent
distance, so every routing decision honors the climb/descent trade-off exactly
as configured.

User's rule (locked default): 100 m of climb == 1 km of flat
    => uphill_factor = 10 equivalent metres added per metre climbed.

Downhill gives credit (configurable): moderate descents are faster, so they
subtract equivalent distance; very steep descents taper back to neutral
(no credit, no penalty) -- you can't bomb a cliff. Every segment cost stays
strictly positive, which keeps Dijkstra/A* valid (no negative edges/cycles).

All parameters are runtime-tunable and exposed as GUI sliders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class CostParams:
    """Tunable effort model. Defaults encode the user's stated rule."""

    uphill_factor: float = 10.0   # equiv m added per m ascent -- user's rule "100m climb = 1km".
                                  # Literature (Naismith/Scarf men ~8, Minetti energy 6.5-7.5); 10 per user. Slider 4-12.
    downhill_factor: float = 1.5  # equiv m credited per m descent at full scale. Strava GAP: real downhill
                                  # benefit peaks ~-9% at only ~12% faster -- so credit is small, NOT symmetric.
    gentle_grade: float = 0.10    # full descent credit up to ~-10% (Strava benefit peaks ~-9%)
    steep_grade: float = 0.20     # credit ramps linearly to 0 by here (~-18% Strava neutral point)
    descent_penalty_grade: float = 0.25  # steeper descents COST time (eccentric braking / quad damage)
    descent_penalty_factor: float = 1.5  # equiv m added per descent-m, per unit grade beyond the threshold
    min_factor: float = 0.25      # floor: equiv >= min_factor * horizontal (positivity / Dijkstra)
    smoothing_window: int = 5     # legacy point-window; superseded by smooth_m (kept for API compat)
    avoid_big_roads: float = 1.5  # >1 multiplies effort on primary/secondary roads. Default 1.5 keeps a
                                  # foot relay off main roads (199->45 km big-road km for ~+6% effort); slider-tunable.
    prefer_trails: float = 1.0    # <1 multiplies effort on tracks/paths (favor trails)
    # --- stats de-noising (distance-based, density-invariant) -------------------------
    # Tuned to the Copernicus/FABDEM 30 m posting per the research pass: a 30 m DEM only
    # resolves slope over ~60-90 m runs, so resample to 30 m then average over ~90 m; the
    # 5 m hysteresis sits just above GLO-30's ~2 m relative LE90. For barometric recon
    # traces (much lower noise) drop min_gain_m to ~2-3.
    resample_m: float = 30.0      # resample elevation to this fixed interval (>= DEM posting) before summing
    smooth_m: float = 90.0        # moving-average window in METRES over the resampled profile
    min_gain_m: float = 5.0       # hysteresis: only bank a climb/drop after this net change (Strava-style)


def _descent_credit_scale(steepness: float, p: CostParams) -> float:
    """1.0 for gentle descents, linearly to 0.0 between gentle_grade and steep_grade."""
    if steepness <= p.gentle_grade:
        return 1.0
    if steepness >= p.steep_grade:
        return 0.0
    return (p.steep_grade - steepness) / (p.steep_grade - p.gentle_grade)


def segment_equivalent_distance(horizontal_m: float, delta_ele_m: float, p: CostParams = CostParams()) -> float:
    """Equivalent flat distance (metres) for one segment. Always > 0.

    horizontal_m : great-circle length of the segment
    delta_ele_m  : signed elevation change (+ up, - down)
    """
    if horizontal_m <= 0:
        return 0.0
    if delta_ele_m >= 0:
        return horizontal_m + p.uphill_factor * delta_ele_m
    descent = -delta_ele_m
    steepness = descent / horizontal_m
    credit = p.downhill_factor * descent * _descent_credit_scale(steepness, p)
    penalty = p.descent_penalty_factor * descent * max(0.0, steepness - p.descent_penalty_grade)
    return max(horizontal_m - credit + penalty, p.min_factor * horizontal_m)


def segment_equivalent_distance_array(horizontal_m, delta_ele_m, p: CostParams = CostParams()):
    """Vectorized segment_equivalent_distance over numpy arrays (used to weight graph edges).

    Mirrors the scalar version exactly. numpy is imported lazily so the scalar API and
    host-side tests stay dependency-free.
    """
    import numpy as np

    h = np.asarray(horizontal_m, dtype=np.float64)
    dz = np.asarray(delta_ele_m, dtype=np.float64)
    safe_h = np.where(h > 0, h, 1.0)  # avoid /0; results where h<=0 are floored below

    descent = np.where(dz < 0, -dz, 0.0)
    steepness = descent / safe_h
    scale = np.clip((p.steep_grade - steepness) / (p.steep_grade - p.gentle_grade), 0.0, 1.0)
    credit = p.downhill_factor * descent * scale
    penalty = p.descent_penalty_factor * descent * np.maximum(0.0, steepness - p.descent_penalty_grade)
    down = h - credit + penalty
    equiv = np.where(dz >= 0, h + p.uphill_factor * dz, down)
    return np.where(h > 0, np.maximum(equiv, p.min_factor * h), 0.0)


def _moving_average(values: list[float], window: int) -> list[float]:
    """Centered moving average; passes values through unchanged if window <= 1."""
    n = len(values)
    if window <= 1 or n < 2:
        return list(values)
    half = window // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = values[lo:hi]
        out.append(sum(chunk) / len(chunk))
    return out


def _resample_profile(dists: list[float], eles: list[float], step: float) -> tuple[list[float], list[float]]:
    """Linear-interpolate elevation onto a fixed-distance grid [0, step, 2*step, ..., total].

    The exact endpoint is always included so the grid spans the full path length (keeps
    resampled effort/ascent consistent with the true horizontal distance). Spacing the
    grid by distance -- not by point index -- makes ascent density-invariant: the same
    line gives the same climb no matter how finely its vertices were drawn.
    """
    total = dists[-1]
    grid = []
    g = 0.0
    while g < total:
        grid.append(g)
        g += step
    grid.append(total)

    out = []
    j = 0
    for gd in grid:
        while j + 1 < len(dists) and dists[j + 1] < gd:
            j += 1
        if j + 1 >= len(dists):
            out.append(eles[-1])
        else:
            d0, d1 = dists[j], dists[j + 1]
            t = 0.0 if d1 == d0 else (gd - d0) / (d1 - d0)
            out.append(eles[j] + t * (eles[j + 1] - eles[j]))
    return grid, out


def _gain_loss(eles: list[float], threshold: float) -> tuple[float, float]:
    """Total ascent/descent with a hysteresis threshold: only bank a move once it exceeds
    ``threshold`` from the last banked elevation, so sub-threshold jitter is ignored while
    slow sustained climbs still accumulate fully."""
    if len(eles) < 2:
        return 0.0, 0.0
    ascent = descent = 0.0
    ref = eles[0]
    for e in eles[1:]:
        d = e - ref
        if d >= threshold:
            ascent += d
            ref = e
        elif -d >= threshold:
            descent += -d
            ref = e
    return ascent, descent


def analyze_polyline(points: list[tuple[float, float, float | None]], p: CostParams = CostParams()) -> dict:
    """Summarize a route (list of (lat, lon, ele)).

    Elevation is resampled to a fixed distance interval, smoothed in metres, and ascent
    is accumulated with a hysteresis threshold -- so the reported climb is density-invariant
    (independent of how finely the line was drawn) and not inflated by DEM/GPS jitter, which
    is the dominant error in raw point-to-point summation. Effort (equivalent_km) is computed
    on the same de-noised profile; horizontal_km is the true path length.
    """
    if len(points) < 2:
        return {
            "points": len(points),
            "horizontal_km": 0.0,
            "ascent_m": 0.0,
            "descent_m": 0.0,
            "equivalent_km": 0.0,
        }

    eles_raw = [e if e is not None else 0.0 for (_, _, e) in points]
    dists = [0.0]
    for i in range(len(points) - 1):
        dists.append(dists[-1] + haversine_m(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1]))
    horizontal = dists[-1]

    if horizontal < 2 * p.resample_m:
        grid_d, grid_e = dists, eles_raw  # too short to resample meaningfully
    else:
        grid_d, grid_e = _resample_profile(dists, eles_raw, p.resample_m)
        win = max(1, round(p.smooth_m / p.resample_m))
        grid_e = _moving_average(grid_e, win)  # uniform grid => point-window == distance-window

    ascent, descent = _gain_loss(grid_e, p.min_gain_m)
    equiv = sum(segment_equivalent_distance(grid_d[i + 1] - grid_d[i], grid_e[i + 1] - grid_e[i], p)
                for i in range(len(grid_d) - 1))

    return {
        "points": len(points),
        "horizontal_km": horizontal / 1000.0,
        "ascent_m": ascent,
        "descent_m": descent,
        "equivalent_km": equiv / 1000.0,
    }
