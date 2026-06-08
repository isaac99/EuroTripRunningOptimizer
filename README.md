# EuroTrip 2026 Route Optimizer

Optimize a long-distance running-relay route over real terrain, where **climb costs
effort**: by the user's rule, **100 m of ascent ≈ 1 km of extra flat running**. The tool
finds the lowest-effort path that hits the checkpoints **in order**, avoids highways, and
lets you compare options on a map — then **export each route as GPX** to load on a phone.

Course: Ljubljana (START) → CP1…CP9 (fixed order) → Kolovar / Zadar coast (FINISH).
An 8-person vehicle-supported relay; change-over points are chosen by hand off the final route.

## The cost model — "equivalent flat distance"

Each segment becomes the flat distance that costs the same effort, then we minimize the total:

- **Uphill:** `+10 m` equivalent per metre climbed → 100 m climb = 1 km (locked default).
- **Downhill:** small credit of `−1.5 m` per metre descended, full up to ~10% grade, fading to
  **neutral** by ~20%, then a **penalty** beyond ~25% (steep descents cost time and trash quads
  for later relay legs — Strava GAP / Minetti). Floored so every segment stays `> 0`.
- Elevation is **resampled to a fixed distance, smoothed in metres, and accumulated with a ~5 m
  hysteresis** so the climb total is density-invariant and not inflated by DEM/GPS jitter.
- **All parameters are live GUI sliders** — dial them in and watch routes + stats recompute.

This is implemented and unit-tested in [`backend/app/cost.py`](backend/app/cost.py).

## What it produces (all exportable as GPX)

1. **Your original** drawn route (cleaned), for reference.
2. **Refined** — lowest-effort path inside a corridor around your drawn route.
3. **Free optimum** — lowest-effort path between checkpoints within a ~10 km corridor of the
   checkpoint chain (ignores your drawn line).

Shown side-by-side on the map with elevation profiles and a stats table
(horizontal km, ascent, descent, **effective km**). Each is downloadable as GPX 1.1
(track + checkpoint waypoints + elevation) for your phone/watch.

## Architecture

```
backend/   FastAPI (Python)
  app/
    cost.py        effort cost model            [done, tested]
    gpx_io.py      parse / clean / write GPX    [next]
    osm_graph.py   OSM network + DEM elevation  [next]
    router.py      Dijkstra/A* between CPs       [next]
    api.py         /routes /optimize /export    [next]
  data/            cached OSM extract + DEM (gitignored)
frontend/  React: map, layers, elevation, cost sliders, GPX download   [next]
docker-compose.yml   backend + frontend          [next]
```

Routing engine is custom (OSM foot/road network + Copernicus 30 m DEM + Dijkstra/A*) so the
exact effort rule is honored — off-the-shelf routers can only approximate it. Highways
(`motorway`/`trunk`) and `foot=no`/`access=private` ways are excluded; surface profile is
**roads + tracks + good paths** by default, with a checkbox to also allow **trails + footpaths**.

> Exact library versions, the no-auth DEM source, and OSM tag filters are being pinned by a
> background research pass and will be written to `TECH_SPEC.md`.

## Status

- [x] Data audit of the 3 source GPX files; baseline stats (425 km horiz / ~447 km effective)
- [x] Cost model + tests ([cost.py](backend/app/cost.py))
- [x] Pinned tech spec ([TECH_SPEC.md](TECH_SPEC.md)) — research-verified library/DEM/tag choices
- [x] GPX I/O incl. export ([gpx_io.py](backend/app/gpx_io.py))
- [x] DEM access — **bare-earth FABDEM** (Copernicus GLO-30 with forests/buildings removed; avoids the
      ~2× ascent inflation the DSM produces under canopy/over buildings) + tile logic ([dem.py](backend/app/dem.py))
- [x] OSM way filters (Profile A/B predicates) + tests ([osm_filters.py](backend/app/osm_filters.py))
- [x] OSM data downloaded (Slovenia + Croatia extracts, ~505 MB)
- [x] Graph builder ([osm_graph.py](backend/app/osm_graph.py)) + router ([router.py](backend/app/router.py)) + pipeline ([optimize.py](backend/app/optimize.py))
- [x] End-to-end optimization validated on bare-earth FABDEM, **all routes scored on the same DEM**:
      free+roads = 382 km / 4,194 m climb / 416 effective km, beating the drawn route
      (425 km / 4,921 m / 465) on distance, climb, **and** effective km. (Earlier "drawn looks flatter"
      was a CalTopo-vs-Copernicus source mismatch; on one DEM the optimizer wins on every metric.)
- [x] FastAPI API ([api.py](backend/app/api.py)): `/optimize`, `/defaults`, serves viewer + GPX, GPX export
- [x] Live web viewer ([frontend/index.html](frontend/index.html)): map, base layers, mode + **trails toggle**,
      cost sliders (re-route in <1s on cached graph), drawn-vs-optimized compare, elevation, GPX download
- [x] Base-graph disk cache (4 combos pre-warmed) so slider/toggle changes re-optimize sub-second
- [ ] Migrate viewer to the structured React/Vite app (current viewer is a single served page)

## Run it

```
docker compose up -d backend          # starts API + viewer on :8000
```
Open **http://localhost:8000/app/** (or `http://<LAN-IP>:8000/app/` from your phone).
CLI alternative: `docker compose run --rm backend python -m app.optimize --mode free`
Host-side unit tests: `for t in backend/tests/test_*.py; do python3 "$t"; done` (29 passing)
