# EuroTrip Optimizer — parked work (focus is ONE good route first)

Deferred until the single best route is locked in. Listed so nothing is lost.

## Recon plan (whole-route pre-run, used surgically)
- Only **2 of 10 legs are contested** (the optimal line changes with assumptions):
  - **START → CP1** — line changes when footpaths are allowed.
  - **CP3 → CP4** — the 916 m climb; line is sensitive to the 10× vs 8× uphill weight.
- The other **8 legs are robust** (identical under every setting) → just confirm surface/gates/car-access on foot; no route decision to make.
- TODO: **generate the two head-to-head recon GPX pairs** (both candidate lines for START→CP1 and for CP3→CP4) so a scout has both loaded on a watch.
- Feedback loop already built: `backend/app/recon.py`
  - `recon_report(route_leg, recon_track)` → how wrong the DEM was on that leg.
  - `reoptimize_with_recon(base, recon_track, checkpoints)` → overwrite elevation with the
    barometric trace and re-route, so the final line is decided on real ground truth.
  - TODO: wire these into an API endpoint + a "drop a recon GPX here" upload in the viewer.

## More options (after one route is right)
- Pareto view: distance vs climb trade-offs as a small menu.
- 8× vs 10× side-by-side (only matters on CP3→CP4).
- refine (corridor around drawn line) as a conservative alternative.

## Bigger levers (explicitly deferred earlier)
- Leg assignment / change-point placement matched to the 8 runners' strengths
  (climbers on the climb legs, road speed on the flats). Biggest time lever; needs runner data.

## Engine niceties
- Hampel despike in `analyze_polyline` (FABDEM is clean enough that resample+smooth+hysteresis
  already suffices; add only if a noisy leg shows up).
- Migrate the single-page viewer to the structured React/Vite app.
