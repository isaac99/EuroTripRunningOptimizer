"""
OSM way-filtering predicates: which ways count as "runnable".

Pure functions over an OSM tag dict -- no dependencies, fully testable. This is the
load-bearing logic (see TECH_SPEC.md S4): library filters can't express negation,
cross-key OR, or sac_scale ranges, so we decide per way here.

Two profiles:
  A (default)         -- roads + tracks + good paths
  B (add-on checkbox) -- + trails + footpaths

Both apply an access gate and a hard sac_scale ceiling. motorway/trunk are excluded
by predicate (they match no include rule).
"""
from __future__ import annotations

PAVED = {"paved", "asphalt", "concrete", "concrete:plates", "concrete:lanes",
         "paving_stones", "sett", "chipseal", "bricks", "metal", "wood"}
GOOD_UNPAVED = {"unpaved", "compacted", "fine_gravel", "gravel", "ground",
                "dirt", "earth", "pebblestone", "grass", "woodchips"}
GOOD_SURFACE = PAVED | GOOD_UNPAVED
SOFT_SURFACE = {"sand", "mud"}

# sac_scale is ordinal: hiking < mountain_hiking < demanding_mountain_hiking
#                     < alpine_hiking < demanding_alpine_hiking < difficult_alpine_hiking
SAC_RUNNABLE_A = {None, "hiking", "mountain_hiking"}            # None = tag absent = acceptable
SAC_TRAIL_B = {"demanding_mountain_hiking", "alpine_hiking"}
SAC_FORBIDDEN = {"demanding_alpine_hiking", "difficult_alpine_hiking"}  # needs hands/ropes

# Canonical highway= -> cost category (SINGLE SOURCE OF TRUTH). osm_graph derives each edge's
# `cls` from this map, and ROADS is derived from it -- so a routable road can never silently lack
# a category (which would fall through to 0 and be mis-costed as a footpath). Categories:
# 5 primary/busy, 4 secondary, 3 tertiary, 2 minor road a support car can follow.
ROAD_CATEGORY = {
    "primary": 5, "primary_link": 5,
    "secondary": 4, "secondary_link": 4,
    "tertiary": 3, "tertiary_link": 3,
    "residential": 2, "unclassified": 2, "living_street": 2, "service": 2,
}
ROADS = frozenset(ROAD_CATEGORY)  # routable road highway= values (derived; cannot drift)
FOOTPATHS_B = {"footway", "steps", "pedestrian", "bridleway", "cycleway"}

# Some mappers use the T1..T6 shorthand instead of the canonical strings.
_SAC_CANON = {
    "t1": "hiking", "t2": "mountain_hiking", "t3": "demanding_mountain_hiking",
    "t4": "alpine_hiking", "t5": "demanding_alpine_hiking", "t6": "difficult_alpine_hiking",
}


def normalize_sac(value: str | None) -> str | None:
    if not value:
        return None
    s = value.strip().lower()
    return _SAC_CANON.get(s, s)


def _access_ok(tags: dict) -> bool:
    foot = tags.get("foot")
    acc = tags.get("access")
    if foot == "no":
        return False
    foot_override = foot in ("yes", "designated", "permissive")
    if acc in ("private", "no") and not foot_override:
        return False
    return True


def _profile_a(tags: dict) -> bool:
    """roads + tracks + good paths."""
    hw = tags.get("highway")
    if hw in ROADS or hw == "track":
        return True
    if hw == "path":
        sac = normalize_sac(tags.get("sac_scale"))
        surf = tags.get("surface")
        sac_ok = sac in SAC_RUNNABLE_A
        surf_ok = surf is None or surf in GOOD_SURFACE
        return sac_ok and surf_ok
    return False


def _profile_b_addon(tags: dict) -> bool:
    """trails + footpaths (the rough paths Profile A rejected)."""
    hw = tags.get("highway")
    if hw in FOOTPATHS_B:
        return True
    if hw == "path":
        sac = normalize_sac(tags.get("sac_scale"))
        surf = tags.get("surface")
        return sac in SAC_TRAIL_B or surf in SOFT_SURFACE
    return False


def way_allowed(tags: dict, include_trails: bool = False) -> bool:
    """True if a way is runnable under the chosen profile.

    include_trails=False -> Profile A only (default).
    include_trails=True  -> Profile A plus the B add-on.
    """
    if tags.get("highway") is None:
        return False
    if not _access_ok(tags):
        return False
    if normalize_sac(tags.get("sac_scale")) in SAC_FORBIDDEN:
        return False
    if _profile_a(tags):
        return True
    if include_trails and _profile_b_addon(tags):
        return True
    return False
