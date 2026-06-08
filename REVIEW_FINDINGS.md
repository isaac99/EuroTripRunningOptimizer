# Code-review findings — triage

From the 53-agent review (39 verified findings). Sorted by payoff. Status as of this pass.

## ✅ Done — correctness + highest-leverage
- **API silently overrode the cost model** — `Params` hardcoded OLD defaults so the corrected
  downhill model never reached the router. Now derives from `CostParams()` + `model_dump()`. *(api.py)*
- **#1 Input bounds** — `Field(ge/le)` on all tunables (`prefer_trails>=0.3`, `avoid_big_roads>=1.0`,
  `steep_grade>=0.16>gentle_grade`) preserve the Dijkstra-positivity guarantee. Verified: bad input → 422. *(api.py)*
- **#2 Highway-category single source** *(the silent-failure killer)* — one `ROAD_CATEGORY` map in
  osm_filters; `ROADS` derived from it; osm_graph `_hw_category` reads it; magic `cls==5` → named
  `CAT_*` constants. New invariant test (`test_roads_derived_from_categories`). A routable road can no
  longer fall through to footpath-cost. *(osm_filters.py, osm_graph.py, test_osm_filters.py)*
- **#3 Cost model duplicated in JS** — removed entirely from the frontend. The drawn-vs-optimized
  COMPARE numbers already come from the server's `drawn_stats` (same DEM+params); the JS now keeps only
  geometry/chart helpers. No more silent cross-language drift. *(frontend/index.html)*
- **#4 Cache versioning** — `BASEGRAPH_VERSION` token + try/except (the `deg`-field crash class).
  Plus an **in-process base-graph memo** so slider re-routes skip the ~100 MB pickle reload
  (re-route 0.91s cold → 0.59s warm) — this is what makes the "sub-second" claim actually true, and
  it makes the `emap`-per-request cost moot. *(osm_graph.py)*
- **#5 Docs** — `/defaults` includes the surface knobs + derives from `CostParams()`; README downhill
  + smoothing corrected; TECH_SPEC §3 de-noising rewritten to match (FABDEM + decimation + resample +
  hysteresis), §1 many-to-one → per-leg Dijkstra, requirements.txt savgol note removed.
- **Cheap cleanups** — GPX no longer serialized twice (build once, write the string); `optimize.corridor`
  made public (diag.py no longer reaches into a private name).

## 🟡 Medium (remaining — do when in the file)
- Split `optimize_route` compute vs. HTTP response-shaping (CLI filters response keys back out).
- `config.py` for paths/PBFS/DEFAULT_BUFFER scattered across optimize.py + api.py. *(tidiness)*
- Move one-off audit script `diag.py` out of `app/` into `tools/`.
- `emap` could still live on `BaseGraph` (minor now that the base is memoized in-process).

## 🟢 Defer to the React migration (structural)
- Frontend: dead `optCoords`, table-driven layer toggles, AbortController (slow first build can
  overwrite a newer request), make sliders `/defaults`-driven instead of hardcoded.

## 🧪 Testing
- Core pipeline (osm_graph/router/optimize) still untested — only pure functions covered.
- Move the hand-rolled `__main__` test runners to pytest (no body changes needed).
