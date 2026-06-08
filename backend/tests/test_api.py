"""Exhaustive tests for app.api (FastAPI surface).

Covers: GET /health, GET /defaults (slider keys + single-source-of-truth invariant),
GET / redirect, POST /optimize forwarding + CostParams construction, Params validation
(out-of-range -> 422, in-range boundaries -> 200), and the StaticFiles /gpx mount.

Run from the repo root:
    .venv/bin/python -m pytest backend/tests/test_api.py -q
"""
from __future__ import annotations

import os
import sys
from urllib.parse import quote

# Standalone-run shim (also relied on under pytest via repo-root conftest).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Provide absolute defaults for the StaticFiles mounts BEFORE importing app.api,
# so the import never fails regardless of CWD. (api.py reads FRONTEND_DIR; the
# gpx/out/data dirs are read from app.optimize, which uses repo-relative paths
# that already resolve from the repo root.)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("FRONTEND_DIR", os.path.join(_REPO_ROOT, "frontend"))
os.environ.setdefault("GPX_DIR", os.path.join(_REPO_ROOT, "gpx"))
os.environ.setdefault("DATA_DIR", os.path.join(_REPO_ROOT, "backend", "data"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402
from app.cost import CostParams  # noqa: E402


client = TestClient(api.app)


# --- the 8 tunable slider fields shared across /defaults and Params -----------------
SLIDER_FIELDS = [
    "uphill_factor",
    "downhill_factor",
    "gentle_grade",
    "steep_grade",
    "descent_penalty_grade",
    "descent_penalty_factor",
    "avoid_big_roads",
    "prefer_trails",
]

# A valid, in-range body (every field strictly inside its bounds, distinct from defaults).
VALID_PARAMS = {
    "uphill_factor": 8.0,
    "downhill_factor": 2.0,
    "gentle_grade": 0.08,
    "steep_grade": 0.22,
    "descent_penalty_grade": 0.30,
    "descent_penalty_factor": 2.0,
    "avoid_big_roads": 2.0,
    "prefer_trails": 0.6,
}


@pytest.fixture
def stub_optimize(monkeypatch):
    """Replace the optimize_route imported INTO app.api with an arg-recording stub."""
    calls = []
    sentinel = {"ok": True, "stub": "sentinel"}

    def _fake(mode, include_trails, params, buffer_km):
        calls.append(
            {
                "mode": mode,
                "include_trails": include_trails,
                "params": params,
                "buffer_km": buffer_km,
            }
        )
        return sentinel

    monkeypatch.setattr(api, "optimize_route", _fake)
    return calls, sentinel


# ============================== /health =====================================
def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ============================== /defaults ===================================
def test_defaults_status_and_keys():
    r = client.get("/defaults")
    assert r.status_code == 200
    body = r.json()
    # Exactly the 8 sliders + "modes" key, nothing else.
    assert set(body.keys()) == set(SLIDER_FIELDS) | {"modes"}


def test_defaults_modes_value():
    body = client.get("/defaults").json()
    assert body["modes"] == ["free", "refine"]


@pytest.mark.parametrize("field", SLIDER_FIELDS)
def test_defaults_slider_shape(field):
    body = client.get("/defaults").json()
    slider = body[field]
    assert set(slider.keys()) == {"default", "min", "max", "step"}
    # min < max, positive step, default within [min, max].
    assert slider["min"] < slider["max"]
    assert slider["step"] > 0
    assert slider["min"] <= slider["default"] <= slider["max"]


@pytest.mark.parametrize("field", SLIDER_FIELDS)
def test_defaults_single_source_of_truth(field):
    # Guards the "no drift" invariant: each slider default == CostParams() attribute.
    body = client.get("/defaults").json()
    assert body[field]["default"] == pytest.approx(getattr(CostParams(), field))


# ============================== GET / =======================================
def test_root_redirects_to_app():
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/app/"


def test_root_redirect_followed_eventually_serves_app():
    # Following the redirect lands on the /app/ static mount (index served, 200).
    r = client.get("/")
    assert r.status_code == 200


# ============================== POST /optimize ==============================
def test_optimize_default_body_forwarding(stub_optimize):
    calls, sentinel = stub_optimize
    r = client.post("/optimize", json={})
    assert r.status_code == 200
    assert r.json() == sentinel
    assert len(calls) == 1
    c = calls[0]
    assert c["mode"] == "free"
    assert c["include_trails"] is False
    assert c["buffer_km"] is None
    # A CostParams was constructed from Params defaults -> equals CostParams().
    assert isinstance(c["params"], CostParams)
    assert c["params"] == CostParams()


@pytest.mark.parametrize("field", SLIDER_FIELDS)
def test_optimize_default_params_match_costparams(stub_optimize, field):
    calls, _ = stub_optimize
    client.post("/optimize", json={})
    assert getattr(calls[0]["params"], field) == pytest.approx(getattr(CostParams(), field))


def test_optimize_custom_body_forwarding(stub_optimize):
    calls, sentinel = stub_optimize
    body = {
        "mode": "refine",
        "include_trails": True,
        "buffer_km": 2.0,
        "params": VALID_PARAMS,
    }
    r = client.post("/optimize", json=body)
    assert r.status_code == 200
    assert r.json() == sentinel
    c = calls[0]
    assert c["mode"] == "refine"
    assert c["include_trails"] is True
    assert c["buffer_km"] == pytest.approx(2.0)
    # CostParams built from params.model_dump(): the 8 tunables are forwarded...
    for field in SLIDER_FIELDS:
        assert getattr(c["params"], field) == pytest.approx(VALID_PARAMS[field])
    # ...and the non-tunable CostParams fields keep their class defaults (not overridden).
    assert c["params"].min_factor == pytest.approx(CostParams().min_factor)
    assert c["params"].resample_m == pytest.approx(CostParams().resample_m)
    assert c["params"].smooth_m == pytest.approx(CostParams().smooth_m)
    assert c["params"].min_gain_m == pytest.approx(CostParams().min_gain_m)


def test_optimize_partial_params_fill_defaults(stub_optimize):
    # Only one tunable given; the rest fall back to Params (== CostParams) defaults.
    calls, _ = stub_optimize
    client.post("/optimize", json={"params": {"uphill_factor": 5.0}})
    c = calls[0]
    assert c["params"].uphill_factor == pytest.approx(5.0)
    assert c["params"].downhill_factor == pytest.approx(CostParams().downhill_factor)


# ============================== Params validation: 422 ======================
# (field, value) pairs that MUST be rejected. Bounds from app.api.Params Field(ge/le).
OUT_OF_RANGE = [
    ("uphill_factor", 3.0),     # < 4.0
    ("uphill_factor", 12.5),    # > 12.0
    ("downhill_factor", -0.1),  # < 0.0
    ("downhill_factor", 4.1),   # > 4.0
    ("gentle_grade", 0.04),     # < 0.05
    ("gentle_grade", 0.16),     # > 0.15
    ("steep_grade", 0.15),      # < 0.16 (note ge=0.16, so 0.15 rejected)
    ("steep_grade", 0.31),      # > 0.30
    ("descent_penalty_grade", 0.15),  # < 0.16
    ("descent_penalty_grade", 0.41),  # > 0.40
    ("descent_penalty_factor", -0.1),  # < 0.0
    ("descent_penalty_factor", 4.1),   # > 4.0
    ("avoid_big_roads", 0.9),   # < 1.0
    ("avoid_big_roads", 4.1),   # > 4.0
    ("prefer_trails", 0.29),    # < 0.3
    ("prefer_trails", 1.01),    # > 1.0
]


@pytest.mark.parametrize("field,value", OUT_OF_RANGE)
def test_optimize_out_of_range_rejected(stub_optimize, field, value):
    # stub_optimize ensures that even if validation wrongly passed, we wouldn't hit
    # the real optimizer; but the expectation is a 422 before the handler runs.
    calls, _ = stub_optimize
    r = client.post("/optimize", json={"params": {field: value}})
    assert r.status_code == 422
    assert calls == []  # handler never invoked


# ============================== Params validation: in-range boundaries OK ===
# Each field's exact ge/le bounds -- all must be ACCEPTED (200) with the stub.
BOUNDARY_OK = [
    ("uphill_factor", 4.0),
    ("uphill_factor", 12.0),
    ("downhill_factor", 0.0),
    ("downhill_factor", 4.0),
    ("gentle_grade", 0.05),
    ("gentle_grade", 0.15),
    ("steep_grade", 0.16),
    ("steep_grade", 0.30),
    ("descent_penalty_grade", 0.16),
    ("descent_penalty_grade", 0.40),
    ("descent_penalty_factor", 0.0),
    ("descent_penalty_factor", 4.0),
    ("avoid_big_roads", 1.0),
    ("avoid_big_roads", 4.0),
    ("prefer_trails", 0.3),
    ("prefer_trails", 1.0),
]


@pytest.mark.parametrize("field,value", BOUNDARY_OK)
def test_optimize_boundary_values_accepted(stub_optimize, field, value):
    calls, sentinel = stub_optimize
    r = client.post("/optimize", json={"params": {field: value}})
    assert r.status_code == 200
    assert r.json() == sentinel
    assert getattr(calls[0]["params"], field) == pytest.approx(value)


def test_optimize_unknown_extra_param_ignored_or_rejected(stub_optimize):
    # Pydantic v2 default ignores unknown fields; this should still 200 with the stub.
    calls, _ = stub_optimize
    r = client.post("/optimize", json={"params": {"bogus_field": 1.0}})
    assert r.status_code == 200
    assert calls[0]["params"] == CostParams()


# ============================== Static /gpx mount ===========================
def test_gpx_existing_file_served():
    # The space in the filename must be URL-encoded.
    fname = "EuroTrip2026 optimal controls.gpx"
    r = client.get("/gpx/" + quote(fname))
    assert r.status_code == 200
    assert r.content  # non-empty body


def test_gpx_existing_file_with_space_served():
    fname = "Final full eurotrip route 2026.gpx"
    r = client.get("/gpx/" + quote(fname))
    assert r.status_code == 200
    assert b"<gpx" in r.content or b"<?xml" in r.content


def test_gpx_missing_file_404():
    r = client.get("/gpx/" + quote("does-not-exist.gpx"))
    assert r.status_code == 404
