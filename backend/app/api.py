"""
FastAPI app: serves the viewer + source GPX + outputs, and the live optimizer.

Everything is one origin so the phone needs only one URL and there is no CORS.
  GET  /                -> viewer
  GET  /gpx/...         -> source GPX files
  GET  /out/...         -> generated optimized GPX files
  GET  /defaults        -> cost-param defaults + slider ranges
  POST /optimize        -> optimal route (GeoJSON + stats + GPX) for the given settings
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cost import CostParams
from .optimize import GPX_DIR, OUT_DIR, optimize_route

FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "frontend")

app = FastAPI(title="EuroTrip Route Optimizer")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/defaults")
def defaults() -> dict:
    d = CostParams()  # single source of truth -- never hardcode defaults that can drift
    return {
        "uphill_factor": {"default": d.uphill_factor, "min": 4.0, "max": 12.0, "step": 0.5},
        "downhill_factor": {"default": d.downhill_factor, "min": 0.0, "max": 4.0, "step": 0.5},
        "gentle_grade": {"default": d.gentle_grade, "min": 0.05, "max": 0.15, "step": 0.01},
        "steep_grade": {"default": d.steep_grade, "min": 0.15, "max": 0.30, "step": 0.01},
        "descent_penalty_grade": {"default": d.descent_penalty_grade, "min": 0.20, "max": 0.40, "step": 0.01},
        "descent_penalty_factor": {"default": d.descent_penalty_factor, "min": 0.0, "max": 4.0, "step": 0.5},
        "avoid_big_roads": {"default": d.avoid_big_roads, "min": 1.0, "max": 4.0, "step": 0.25},
        "prefer_trails": {"default": d.prefer_trails, "min": 0.3, "max": 1.0, "step": 0.05},
        "modes": ["free", "refine"],
    }


# Defaults come straight from CostParams() so the API can never silently override the cost model.
_D = CostParams()


class Params(BaseModel):
    # Bounds matter for correctness, not just UX: the Dijkstra-positivity proof needs every
    # edge weight > 0, but the class multiplier is applied AFTER the cost floor -- so
    # prefer_trails <= 0 (or a huge avoid_big_roads with a downhill credit) could drive a
    # weight to <= 0 and invalidate the shortest-path. ge/le keep all multipliers positive
    # and all grades sane (steep_grade > gentle_grade so the credit ramp can't divide by ~0).
    uphill_factor: float = Field(_D.uphill_factor, ge=4.0, le=12.0)
    downhill_factor: float = Field(_D.downhill_factor, ge=0.0, le=4.0)
    gentle_grade: float = Field(_D.gentle_grade, ge=0.05, le=0.15)
    steep_grade: float = Field(_D.steep_grade, ge=0.16, le=0.30)
    descent_penalty_grade: float = Field(_D.descent_penalty_grade, ge=0.16, le=0.40)
    descent_penalty_factor: float = Field(_D.descent_penalty_factor, ge=0.0, le=4.0)
    avoid_big_roads: float = Field(_D.avoid_big_roads, ge=1.0, le=4.0)
    prefer_trails: float = Field(_D.prefer_trails, ge=0.3, le=1.0)


class OptimizeReq(BaseModel):
    mode: str = "free"
    include_trails: bool = False
    buffer_km: float | None = None
    params: Params = Field(default_factory=Params)


@app.post("/optimize")
def optimize(req: OptimizeReq) -> dict:
    p = CostParams(**req.params.model_dump())  # pass every tunable through; rest keep CostParams defaults
    return optimize_route(req.mode, req.include_trails, p, req.buffer_km)


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/app/")


# Static mounts (after routes so they don't shadow the API paths).
os.makedirs(OUT_DIR, exist_ok=True)
app.mount("/gpx", StaticFiles(directory=GPX_DIR), name="gpx")
app.mount("/out", StaticFiles(directory=OUT_DIR), name="out")
app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
