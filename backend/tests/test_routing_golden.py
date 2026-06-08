"""Golden / regression guard on the REAL route (integration).

Loads the on-disk base_free_roads_10 graph (no rebuild -- skips if it's absent),
routes the 11 real checkpoints with default params, and asserts the aggregate
stats and per-leg geometry stay within guardrails. This is the test that would
actually fire if a code change made the rendered route dramatically worse (or
better) -- the per-leg detour ceiling is the executable spec for "no leg should
wander more than ~1.6x its straight-line distance".

The numbers below are characterized from the current build (route = 400.9 km,
ascent 4990 m; worst leg detour 1.55). Tighten the ceiling as the route improves;
a failure here means "the route shape changed -- look at the map and re-bless".

Marked `integration` (touches the ~56 MB cache + local DEM tiles). Run just this:
  .venv/bin/python -m pytest backend/tests/test_routing_golden.py -q -m integration
Skip the slow suite:
  .venv/bin/python -m pytest -m "not integration"
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from app.cost import CostParams  # noqa: E402
from app.gpx_io import load_checkpoints  # noqa: E402
from app.osm_graph import weighted_csr  # noqa: E402
from app.route_metrics import leg_geometry  # noqa: E402
from app.router import route_checkpoints  # noqa: E402

pytestmark = pytest.mark.integration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(REPO_ROOT, "backend", "data", "cache", "base_free_roads_10_v2.pkl")
CONTROLS = os.path.join(REPO_ROOT, "gpx", "EuroTrip2026 optimal controls.gpx")

# Guardrails characterized from the current build. Loose enough not to be flaky,
# tight enough to catch a route that changed materially.
TOTAL_KM = (395.0, 407.0)
ASCENT_M = (4800, 5200)
DETOUR_CEILING = 1.65          # no single leg may wander more than this x straight-line
WEIRD_LEG_BUDGET = 4          # at most this many legs over 1.4 detour (currently 3)


@pytest.fixture(scope="module")
def real_route():
    if not (os.path.exists(CACHE) and os.path.exists(CONTROLS)):
        pytest.skip(f"cached base graph or controls absent ({CACHE})")
    with open(CACHE, "rb") as f:
        base = pickle.load(f)
    cps = load_checkpoints(CONTROLS)
    cp_tuples = [(c.name, c.lat, c.lon) for c in cps]
    p = CostParams()
    rr = route_checkpoints(base, weighted_csr(base, p), cp_tuples, p)
    return base, cp_tuples, rr


def test_total_distance_and_ascent_within_band(real_route):
    _, _, rr = real_route
    assert TOTAL_KM[0] <= rr.horizontal_km <= TOTAL_KM[1]
    assert ASCENT_M[0] <= rr.ascent_m <= ASCENT_M[1]


def test_no_leg_exceeds_detour_ceiling(real_route):
    _, _, rr = real_route
    offenders = [(leg.name, round(leg_geometry(leg.points)["detour_ratio"], 2))
                 for leg in rr.legs
                 if (leg_geometry(leg.points)["detour_ratio"] or 0) > DETOUR_CEILING]
    assert offenders == [], f"legs exceed detour ceiling {DETOUR_CEILING}: {offenders}"


def test_weird_leg_count_does_not_grow(real_route):
    # Characterization: how many legs wander > 1.4x straight-line. Currently 3
    # (the coastal-plain grid legs). If a change pushes this up, the route got worse.
    _, _, rr = real_route
    weird = [leg.name for leg in rr.legs
             if (leg_geometry(leg.points)["detour_ratio"] or 0) > 1.4]
    assert len(weird) <= WEIRD_LEG_BUDGET, f"more weird legs than budget: {weird}"


def test_real_route_is_deterministic(real_route):
    base, cp_tuples, rr = real_route
    p = CostParams()
    rr2 = route_checkpoints(base, weighted_csr(base, p), cp_tuples, p)
    assert rr2.points == rr.points
    assert rr2.horizontal_km == rr.horizontal_km


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q", "-m", "integration"]))
