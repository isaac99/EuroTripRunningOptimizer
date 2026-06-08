"""Diagnostic: how much trail network does OSM actually have in the corridor, and how
much does the trails toggle add? Run: docker compose run --rm backend python -m app.diag free"""
from __future__ import annotations

import collections
import os
import tempfile

import osmium

from .cost import haversine_m
from .optimize import PBFS, _corridor
from .osm_filters import way_allowed
from .osm_graph import corridor_polygon, extract_corridor


def main(mode: str = "free") -> None:
    cps, corridor_pts, buf = _corridor(mode, None)
    poly = corridor_polygon(corridor_pts, buf)
    cnt = collections.Counter(); length = collections.Counter()
    incA = collections.Counter(); lenA = collections.Counter()
    incB = collections.Counter(); lenB = collections.Counter()
    excluded = collections.Counter(); lenX = collections.Counter()

    with tempfile.TemporaryDirectory() as td:
        pbf = os.path.join(td, "c.osm.pbf")
        extract_corridor(PBFS, poly, pbf)

        class H(osmium.SimpleHandler):
            def way(self, w):
                tags = {t.k: t.v for t in w.tags}
                hw = tags.get("highway")
                if hw is None:
                    return
                pts = [(nr.location.lat, nr.location.lon) for nr in w.nodes if nr.location.valid()]
                L = sum(haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:]))
                cnt[hw] += 1; length[hw] += L
                a_ok = way_allowed(tags, False)
                b_ok = way_allowed(tags, True)
                if a_ok:
                    incA[hw] += 1; lenA[hw] += L
                elif b_ok:
                    incB[hw] += 1; lenB[hw] += L
                else:
                    excluded[hw] += 1; lenX[hw] += L

        H().apply_file(pbf, locations=True)

    def block(title, c, l):
        print(f"\n=== {title} ===")
        tot = 0.0
        for hw, km in sorted(l.items(), key=lambda x: -x[1]):
            print(f"  {hw:16} {c[hw]:7} ways  {km/1000:8.1f} km")
            tot += km
        print(f"  {'TOTAL':16} {'':7}       {tot/1000:8.1f} km")
        return tot

    print(f"\nMODE={mode}  corridor buffer={buf} km")
    block("ALL highway ways in corridor", cnt, length)
    tA = block("Profile A — roads+tracks+good paths (default)", incA, lenA)
    tB = block("ADDED by trails toggle (footway/path/steps/...)", incB, lenB)
    block("EXCLUDED entirely (motorway/trunk, foot=no, too rough)", excluded, lenX)
    if tA + tB > 0:
        print(f"\nTrails toggle adds {tB/1000:.0f} km of paths "
              f"({100*tB/(tA+tB):.1f}% of the routable network).")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "free")
