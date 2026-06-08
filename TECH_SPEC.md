# Running-Route Optimizer — Tech Spec

Decisive build spec, synthesized from a research+verification pass (2026-06-08).
Target deploy: Docker Compose (FastAPI backend + React frontend).
Region of interest: Slovenia/Croatia box (lat 44.0–46.1, lon 14.4–15.7).

> **Deviation from research, by user decision:** research recommends `uphill_factor=8`
> (Naismith/Scarf consensus). The user's explicit rule is "100 m climb = 1 km flat" →
> `uphill_factor=10`. **We keep 10 as the default** and expose 8 as a slider point.
> All other research-recommended defaults are adopted.

---

## 1. Backend

**Pinned runtime: Python 3.12** (`python:3.12-slim`, Debian bookworm, glibc 2.36). 3.11 also works.
Every dependency resolves to a manylinux or pure-Python wheel — **no compiler toolchain in the
final image** (verifier-confirmed against the PyPI JSON API for cp311 + cp312).

| Concern | Library | Version | Notes |
|---|---|---|---|
| OSM read/extract (.pbf parse, attach node coords) | `osmium` (pyosmium) | `4.3.1` | manylinux_2_27/2_28 wheels. Primary reader for local `.pbf`. |
| OSM bbox/polygon pre-cut (C++ CLI) | `osmium-tool` (apt) | Debian bookworm 1.16+ | `osmium extract -b ...` or `-p polygon.geojson`. Fast C++ cut before Python parsing. |
| Graph build (CSR) + arrays | `scipy` | `1.17.1` | `scipy.sparse.csr_matrix` + `scipy.sparse.csgraph.dijkstra`. requires_python≥3.11. |
| Numeric backing | `numpy` | `>=2.1,<3` | CSR data/indices, vectorized grade math. |
| Geometry (corridor polygon) | `shapely` | `2.0.7` | buffer route/checkpoint chain → corridor polygon for the extract. |
| DEM access / COG sampling | `rasterio` | `>=1.3,<2` | Opens COG via GDAL `/vsicurl`; samples without full download. GDAL≥3.5 bundled. |
| DEM de-noise | (scipy) | 1.17.1 | `scipy.signal.savgol_filter` (primary), `scipy.ndimage.uniform_filter1d` (fallback). |
| GPX I/O | stdlib `xml.etree` | — | Zero-dep parse/write of GPX 1.1 (`<trk>/<trkpt>` and `<rte>/<rtept>`). |
| API | `fastapi` + `uvicorn[standard]` + `pydantic` | 0.115.* / 0.32.* / 2.* | |

**Shortest path: `scipy.sparse.csgraph`. Do NOT use networkx in the hot path** (1–2 orders of
magnitude slower). Custom per-edge weights go straight into the CSR `.data` array.
**As built:** checkpoints are hit in a fixed order, so the router runs **one single-source
Dijkstra per leg** (`dijkstra(W, directed=True, indices=src, return_predecessors=True)`) and
reconstructs src→dst. (The earlier many-to-one/transposed-graph idea is for many sources to one
target — not needed for a fixed ordered chain; per-leg is simpler and correct here.)

**REJECTED — do not pin `pyrosm`** (verifier-confirmed sdist-only on PyPI; `cykhash`/`pyrobuf`
force C/Cython source builds). Also avoid `elevation`/`eio` (NASA Earthdata 401) and `srtm.py`.

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends osmium-tool \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt
```
Wheels require glibc ≥2.28 — fine on bookworm; do NOT target buster / manylinux2014-only bases.

---

## 2. DEM

**Source: Copernicus DEM GLO-30 on AWS Open Data — `s3://copernicus-dem-30m` (eu-central-1).**
Verifier-confirmed genuinely no-auth via plain curl: HEAD→200, anonymous byte-range GET→206 with
valid TIFF magic, ListObjects→200, `tileList.txt`→200, all 6 box tiles→200. 30 m, Cloud Optimized
GeoTIFF, free license (commercial use + attribution).

Rejected: `elevation` pkg (Earthdata 401), OpenTopography API (needs key), EU-DEM 25 m (discontinued).

**Tile naming — CRITICAL:** GLO-30 uses filename code **`COG_10`** (10 arc-sec). The `30m` in the
bucket name is NOT the filename. `COG_30` → GLO-90 (90 m). Tiles 1°×1°; name = SW pixel center →
**floor each coordinate**.

```python
def cop_dem_url(lat, lon):
    ns = 'N' if lat >= 0 else 'S'; ew = 'E' if lon >= 0 else 'W'
    la = int(lat // 1); lo = int(lon // 1)
    name = f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"
```

**Tiles for the box — 6, all verified 200:** N44/E014, N44/E015, N45/E014, N45/E015, N46/E014, N46/E015.

**Method:** download the 6 tiles once → `gdalbuildvrt dem.vrt *.tif` → open once with rasterio,
batch-sample `next(ds.sample([(lon, lat)]))[0]` (EPSG:4326, x=lon/y=lat; check `ds.nodata`).
`/vsicurl` per-point is fine for one-offs but rate-limited for bulk. GDAL env for vsicurl:
`AWS_NO_SIGN_REQUEST=YES`, `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`.

**Datum:** orthometric (EGM2008 geoid), horizontal EPSG:4326. Fine for relative gain/grade.
**Attribution mandatory on redistribution:** `© DLR e.V. 2010-2014 and © Airbus Defence and Space
GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.`

---

## 3. Cost Model

Per edge: horizontal length `h` (m), elevation delta `dz` (smoothed), grade `g = dz/h`.

```
weight = max(equiv, 0.25 * h)                    # floor is load-bearing (positivity), NOT exposed
uphill   (dz >= 0):  equiv = h + UPHILL_FACTOR * dz
downhill (dz <  0):  equiv = h - DOWNHILL_FACTOR * |dz| * scale(|g|)
  scale = 1.0                       if |g| <= CREDIT_FULL_BELOW
  scale = linear 1.0 -> 0.0         between CREDIT_FULL_BELOW and CREDIT_ZERO_ABOVE
  scale = 0.0                       if |g| >= CREDIT_ZERO_ABOVE     (descent neutral)
```

| Parameter | Default | Range | Rationale |
|---|---|---|---|
| `UPHILL_FACTOR` | **10.0** (user rule) | 4.0–12.0 | "100 m climb = 1 km". 8 = Naismith/Scarf consensus (slider point). |
| `DOWNHILL_FACTOR` | **4.0** | 0.0–6.0 | Calibrated; avoids Langmuir over-credit. |
| `CREDIT_FULL_BELOW` | **12%** | 5–15% | Peak credit at gentle grades (≈Tobler). |
| `CREDIT_ZERO_ABOVE` | **30%** | 20–40% | UI enforces `> CREDIT_FULL_BELOW`. |
| `0.25*h` floor | fixed | not exposed | positivity guarantee. |

**De-noising (correctness requirement — DEM grade noise is the dominant error). As built:**
(0) **Elevation source = bare-earth FABDEM** (Copernicus GLO-30 with forests/buildings removed),
not the raw DSM, which inflated ascent ~2× under canopy/over buildings.
(1) **Graph build** (`osm_graph`): junction-preserving decimation so every edge spans ≥30 m (a 30 m
DEM only resolves slope over ~60–90 m runs; raw 5–15 m OSM vertices are sub-resolution noise), plus a
per-edge grade clip (`max_grade`=0.5) as a despike. (2) **Stats** (`cost.analyze_polyline`): resample
to a fixed 30 m step, moving-average over ~90 m, accumulate climb past a ~5 m hysteresis — so totals are
density-invariant. (Earlier spec said `savgol_filter`; the resample+MA+hysteresis is the chosen, simpler
equivalent. Research basis: GLO-30 ~1.7 m LE90 over Europe; slope error ~3.5% at 30 m → ~1.2% at 90 m.)

**Dijkstra-safety proof:** every edge weight `= max(equiv, 0.25*h)` and `h>0`, so `weight ≥ 0.25*h > 0`;
all-positive edge weights ⇒ no negative cycle ⇒ Dijkstra/A* valid.

**Known characteristic:** with credit ∝ descent, `equiv` dips to a min near `CREDIT_FULL_BELOW`
then rises — mildly non-monotonic. Valid for Dijkstra; a future "Tobler mode" could smooth it.

---

## 4. OSM Tag Filters (pyosmium predicates while parsing)

Over-fetch by omitting `motorway`/`trunk`/their links entirely (exclusion by construction); keep
`surface`, `sac_scale`, `foot`, `access`, `tracktype`; apply predicates per way.

```python
PAVED = {"paved","asphalt","concrete","concrete:plates","concrete:lanes",
         "paving_stones","sett","chipseal","bricks","metal","wood"}
GOOD_UNPAVED = {"unpaved","compacted","fine_gravel","gravel","ground",
                "dirt","earth","pebblestone","grass","woodchips"}
GOOD_SURFACE = PAVED | GOOD_UNPAVED
SOFT_SURFACE = {"sand","mud"}
SAC_RUNNABLE_A = {None,"","hiking","mountain_hiking"}                 # absent = acceptable
SAC_TRAIL_B    = {"demanding_mountain_hiking","alpine_hiking"}
SAC_FORBIDDEN  = {"demanding_alpine_hiking","difficult_alpine_hiking"}# hard ceiling, both profiles
ROADS = {"primary","secondary","tertiary","unclassified","residential",
         "service","living_street","primary_link","secondary_link","tertiary_link"}
FOOTPATHS_B = {"footway","steps","pedestrian","bridleway","cycleway"}
```

**Access gate (both profiles):** drop `foot=="no"`; drop `access∈{private,no}` UNLESS
`foot∈{yes,designated,permissive}`. Always drop `sac_scale∈SAC_FORBIDDEN`.

**Profile A (default "roads + tracks + good paths"):** `highway∈ROADS` | `highway=="track"` |
(`highway=="path"` AND `sac_scale∈SAC_RUNNABLE_A`(or absent) AND `surface∈GOOD_SURFACE`(or absent)).

**Profile B add-on (checkbox "trails + footpaths"):** `highway∈FOOTPATHS_B` | (`highway=="path"`
rejected by A: `sac_scale∈SAC_TRAIL_B` OR `surface∈SOFT_SURFACE`).

**Critical:** treat absent `surface`/`sac_scale` as acceptable (else A drops most good paths);
normalize stray `sac_scale` strings (e.g. `T2`). Product calls: `pedestrian`→B, `alpine_hiking`→B
(borderline), `service`→A — easy to flip.

---

## 5. Frontend

**Engine: MapLibre (not Leaflet)** — ~9,116-point track × 3 overlays + base-layer switching +
synced elevation = WebGL territory.

| Concern | Library | Version |
|---|---|---|
| Map engine | `maplibre-gl` | `5.24.0` |
| React wrapper | `react-map-gl` | `8.1.1` (import `react-map-gl/maplibre`) |
| GPX → GeoJSON | `@tmcw/togeojson` | `7.1.2` (handles trk + rte, preserves `<ele>` Z) |
| Geo math | `@turf/turf` | `7.3.5` |
| Elevation chart | `uplot` | `1.6.32` (canvas, fast 9k-point hover sync) |
| State | `zustand` | `5.0.14` |
| Async optimize | `@tanstack/react-query` | `5.101.0` (debounce + AbortSignal cancel) |
| Runtime / build | `react`/`react-dom` `19.2.7`, `vite` `8.0.16` | |

```
<App>
 ├─ <MapView>         react-map-gl: Source/Layer per visible track + base raster + hover cursor
 ├─ <ElevationPanel>  uPlot per track, x = cumulative km
 ├─ <LayerControls>   base-layer radio (OSM/Topo/Sat) + per-track checkboxes
 ├─ <CostSliders>     uphill/downhill/threshold sliders -> debounce(250ms) -> React Query
 ├─ <DownloadBar>     per-route "Download GPX" buttons  (hard requirement)
 └─ hooks: useGpxTracks · useApp(Zustand) · useQuery(optimize)
```
`hoverIndex` = single shared cursor key (chart↔map); precompute cumulative-distance array,
kd-tree/downsampled hit-testing for map→chart. Heavy optimization runs backend-side, never main thread.
**Don't** use `@maplibre/maplibre-gl-leaflet` bridge. Tile policies: don't ship prod traffic against
public OSM/OpenTopoMap; self-host or MapTiler/Stadia.

---

## 6. Build Order

1. `cost.py` (done, tested) → 2. `gpx_io.py` parse/clean/checkpoints/**export** (done, tested) →
3. `dem.py` (download 6 tiles, VRT, sample + de-noise) → 4. `osm_graph.py` (Geofabrik PBF → corridor
extract → pyosmium filters → CSR graph + DEM-weighted edges) → 5. `router.py` (snap CPs, Dijkstra
per leg, refine + free modes) → 6. `api.py` (FastAPI: routes, optimize, **export GPX**) →
7. `Dockerfile` + `docker-compose.yml` → 8. React frontend (map, layers, elevation, sliders, GPX download).
