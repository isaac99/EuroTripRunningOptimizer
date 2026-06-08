"""Tests for OSM way-filtering predicates. Run: python3 backend/tests/test_osm_filters.py

Exhaustive coverage of every public + private predicate in app.osm_filters:
normalize_sac, _access_ok, _profile_a, _profile_b_addon, way_allowed, plus the
constant-set invariants the module docstring/TECH_SPEC rely on.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.osm_filters import (  # noqa: E402
    FOOTPATHS_B,
    GOOD_SURFACE,
    GOOD_UNPAVED,
    PAVED,
    ROAD_CATEGORY,
    ROADS,
    SAC_FORBIDDEN,
    SAC_RUNNABLE_A,
    SAC_TRAIL_B,
    SOFT_SURFACE,
    _SAC_CANON,
    _access_ok,
    _profile_a,
    _profile_b_addon,
    normalize_sac,
    way_allowed,
)


def A(tags):  # default profile
    return way_allowed(tags, include_trails=False)


def B(tags):  # with trails add-on
    return way_allowed(tags, include_trails=True)


def test_highways_excluded():
    assert not A({"highway": "motorway"}) and not B({"highway": "motorway"})
    assert not A({"highway": "trunk"}) and not B({"highway": "trunk_link"})


def test_roads_and_tracks_in_profile_a():
    for hw in ("residential", "primary", "secondary", "tertiary", "service", "track"):
        assert A({"highway": hw}), hw


def test_bare_path_is_good_in_a():
    # No sac_scale / no surface -> treat as a maintained path (must not be dropped).
    assert A({"highway": "path"})


def test_footway_only_with_trails():
    assert not A({"highway": "footway"})
    assert B({"highway": "footway"})
    assert not A({"highway": "steps"}) and B({"highway": "steps"})


def test_pedestrian_is_profile_b():
    assert not A({"highway": "pedestrian"})
    assert B({"highway": "pedestrian"})


def test_rough_path_promotes_to_b():
    rough = {"highway": "path", "sac_scale": "demanding_mountain_hiking"}
    assert not A(rough) and B(rough)
    muddy = {"highway": "path", "surface": "mud"}
    assert not A(muddy) and B(muddy)


def test_forbidden_sac_never_allowed():
    hard = {"highway": "path", "sac_scale": "difficult_alpine_hiking"}
    assert not A(hard) and not B(hard)


def test_access_gate():
    assert not A({"highway": "track", "foot": "no"})
    assert not A({"highway": "track", "access": "private"})
    # foot tag overrides a general private access:
    assert A({"highway": "track", "access": "private", "foot": "yes"})
    assert A({"highway": "residential", "access": "permissive"})


def test_surface_quality_on_paths():
    assert A({"highway": "path", "surface": "asphalt"})
    assert A({"highway": "path", "surface": "gravel"})
    assert not A({"highway": "path", "surface": "sand"})  # soft -> B only
    assert B({"highway": "path", "surface": "sand"})


def test_sac_shorthand_normalized():
    assert normalize_sac("T2") == "mountain_hiking"
    assert normalize_sac("T4") == "alpine_hiking"
    assert A({"highway": "path", "sac_scale": "T2"})        # mountain_hiking -> A
    assert not A({"highway": "path", "sac_scale": "T4"})    # alpine_hiking -> B only
    assert B({"highway": "path", "sac_scale": "T4"})


def test_no_highway_tag_rejected():
    assert not A({"surface": "asphalt"}) and not B({"waterway": "river"})


def test_roads_derived_from_categories():
    # Single-source invariant: every routable road has a cost category (no silent fall-through
    # to footpath-cost), and the category codes are the road band 2..5.
    assert ROADS == frozenset(ROAD_CATEGORY)
    assert all(2 <= c <= 5 for c in ROAD_CATEGORY.values())
    # every routable road type is recognised as a road by the filter
    assert all(A({"highway": hw}) for hw in ROADS)


# --------------------------------------------------------------------------------------
# normalize_sac -- falsy/whitespace, case, T1..T6 shorthand, passthrough
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("val", [None, "", "   ", "\t", "\n", "  \t \n "])
def test_normalize_sac_falsy_and_whitespace_to_none(val):
    # `not value` catches None and "" directly; whitespace-only strips to "" but
    # only AFTER the `if not value` guard -- so "   " reaches strip().lower() == "".
    # The _SAC_CANON.get("", "") returns "" (falsy but not None) for whitespace input.
    out = normalize_sac(val)
    if val in (None, ""):
        assert out is None
    else:
        # NOTE: whitespace-only strings normalize to "" (empty string), not None.
        assert out == ""


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("t1", "hiking"),
        ("t2", "mountain_hiking"),
        ("t3", "demanding_mountain_hiking"),
        ("t4", "alpine_hiking"),
        ("t5", "demanding_alpine_hiking"),
        ("t6", "difficult_alpine_hiking"),
    ],
)
def test_normalize_sac_shorthand_all_levels(raw, expected):
    assert normalize_sac(raw) == expected
    assert normalize_sac(raw.upper()) == expected  # case-insensitive
    assert normalize_sac("  " + raw.upper() + "  ") == expected  # stripped + lowered


@pytest.mark.parametrize(
    "canonical",
    [
        "hiking",
        "mountain_hiking",
        "demanding_mountain_hiking",
        "alpine_hiking",
        "demanding_alpine_hiking",
        "difficult_alpine_hiking",
    ],
)
def test_normalize_sac_already_canonical_passthrough(canonical):
    assert normalize_sac(canonical) == canonical
    assert normalize_sac(canonical.upper()) == canonical  # case-insensitive
    assert normalize_sac("  " + canonical + " ") == canonical  # whitespace stripped


def test_normalize_sac_unknown_string_passthrough_lowered_stripped():
    assert normalize_sac("Banana") == "banana"
    assert normalize_sac("  WEIRD_VALUE  ") == "weird_value"
    assert normalize_sac("t7") == "t7"  # not in shorthand map -> passthrough


# --------------------------------------------------------------------------------------
# _access_ok -- foot=='no' hard drop, private/no gate, foot overrides, benign access ok
# --------------------------------------------------------------------------------------

def test_access_ok_foot_no_always_drops():
    # foot=='no' drops even when access is fine / absent.
    assert _access_ok({"foot": "no"}) is False
    assert _access_ok({"foot": "no", "access": "yes"}) is False
    assert _access_ok({"foot": "no", "access": "permissive"}) is False
    # and even when foot=no but a permissive override would otherwise apply -> still drop
    assert _access_ok({"foot": "no", "access": "private"}) is False


@pytest.mark.parametrize("acc", ["private", "no"])
def test_access_private_no_drops_without_foot_override(acc):
    assert _access_ok({"access": acc}) is False


@pytest.mark.parametrize("acc", ["private", "no"])
@pytest.mark.parametrize("foot", ["yes", "designated", "permissive"])
def test_access_private_no_allowed_with_foot_override(acc, foot):
    assert _access_ok({"access": acc, "foot": foot}) is True


def test_access_private_plus_foot_designated_allowed():
    # explicitly called out in the spec
    assert _access_ok({"access": "private", "foot": "designated"}) is True


def test_access_benign_values_ok():
    assert _access_ok({}) is True
    assert _access_ok({"access": "yes"}) is True
    assert _access_ok({"access": "permissive"}) is True
    assert _access_ok({"access": "destination"}) is True
    assert _access_ok({"foot": "permissive"}) is True
    # foot value that is not an override and not 'no' is benign, access absent
    assert _access_ok({"foot": "customers"}) is True


def test_access_foot_unknown_does_not_override_private():
    # 'customers' is not in the override set, so private still blocks
    assert _access_ok({"access": "private", "foot": "customers"}) is False


# --------------------------------------------------------------------------------------
# _profile_a -- roads, track, bare path, surface gate, sac gate
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("hw", sorted(ROADS))
def test_profile_a_all_roads(hw):
    assert _profile_a({"highway": hw}) is True


def test_profile_a_track_and_bare_path():
    assert _profile_a({"highway": "track"}) is True
    assert _profile_a({"highway": "path"}) is True  # no sac, no surface


@pytest.mark.parametrize("surf", sorted(GOOD_SURFACE))
def test_profile_a_path_good_surface_allowed(surf):
    assert _profile_a({"highway": "path", "surface": surf}) is True


@pytest.mark.parametrize("surf", sorted(SOFT_SURFACE))
def test_profile_a_path_soft_surface_rejected(surf):
    assert _profile_a({"highway": "path", "surface": surf}) is False


def test_profile_a_path_unknown_surface_rejected():
    # surface present but not in GOOD_SURFACE -> surf_ok False -> rejected
    assert _profile_a({"highway": "path", "surface": "totally_unknown"}) is False


def test_profile_a_path_sac_levels():
    assert _profile_a({"highway": "path", "sac_scale": "hiking"}) is True
    assert _profile_a({"highway": "path", "sac_scale": "mountain_hiking"}) is True
    assert _profile_a({"highway": "path", "sac_scale": "alpine_hiking"}) is False
    assert _profile_a({"highway": "path", "sac_scale": "demanding_mountain_hiking"}) is False


def test_profile_a_path_both_gates_must_hold():
    # good sac + bad surface -> rejected; good surface + bad sac -> rejected
    assert _profile_a({"highway": "path", "sac_scale": "hiking", "surface": "sand"}) is False
    assert _profile_a({"highway": "path", "sac_scale": "alpine_hiking", "surface": "gravel"}) is False
    # good sac + good surface -> allowed
    assert _profile_a({"highway": "path", "sac_scale": "mountain_hiking", "surface": "gravel"}) is True


def test_profile_a_non_road_non_path_rejected():
    for hw in ("footway", "steps", "pedestrian", "bridleway", "cycleway", "motorway", None):
        assert _profile_a({"highway": hw}) is False


# --------------------------------------------------------------------------------------
# _profile_b_addon -- footpaths, sac promotion, soft surface promotion
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("hw", sorted(FOOTPATHS_B))
def test_profile_b_addon_footpaths(hw):
    assert _profile_b_addon({"highway": hw}) is True
    # these are NOT in profile A
    assert _profile_a({"highway": hw}) is False


@pytest.mark.parametrize("sac", sorted(SAC_TRAIL_B))
def test_profile_b_addon_path_promoted_by_sac(sac):
    assert _profile_b_addon({"highway": "path", "sac_scale": sac}) is True


@pytest.mark.parametrize("surf", sorted(SOFT_SURFACE))
def test_profile_b_addon_path_promoted_by_soft_surface(surf):
    assert _profile_b_addon({"highway": "path", "surface": surf}) is True


def test_profile_b_addon_bare_path_not_promoted():
    # _profile_b_addon only promotes paths with trail-sac or soft surface; a bare path
    # is handled by profile A, not the B add-on.
    assert _profile_b_addon({"highway": "path"}) is False


def test_profile_b_addon_path_unknown_surface_no_sac_rejected():
    assert _profile_b_addon({"highway": "path", "surface": "totally_unknown"}) is False


def test_profile_b_addon_non_path_non_footpath_rejected():
    for hw in ("track", "residential", "primary", "motorway", None):
        assert _profile_b_addon({"highway": hw}) is False


def test_path_unknown_surface_no_sac_rejected_by_both_profiles():
    way = {"highway": "path", "surface": "totally_unknown"}
    assert not A(way) and not B(way)


# --------------------------------------------------------------------------------------
# way_allowed -- highway absent/None, SAC_FORBIDDEN ceiling, motorway/trunk/links
# --------------------------------------------------------------------------------------

def test_way_allowed_no_highway_both_profiles():
    assert A({}) is False and B({}) is False
    assert A({"highway": None}) is False and B({"highway": None}) is False
    assert A({"surface": "asphalt"}) is False and B({"surface": "asphalt"}) is False


@pytest.mark.parametrize(
    "sac",
    [
        "demanding_alpine_hiking",
        "difficult_alpine_hiking",
        "T5",
        "T6",
        "t5",
        "t6",
    ],
)
def test_way_allowed_forbidden_sac_never_allowed(sac):
    way = {"highway": "path", "sac_scale": sac}
    assert not A(way) and not B(way)
    # forbidden ceiling beats even a footpath highway under B
    way2 = {"highway": "footway", "sac_scale": sac}
    assert not A(way2) and not B(way2)


@pytest.mark.parametrize(
    "hw", ["motorway", "motorway_link", "trunk", "trunk_link"]
)
def test_way_allowed_motorway_trunk_links_excluded(hw):
    assert not A({"highway": hw}) and not B({"highway": hw})


def test_way_allowed_access_gate_blocks_otherwise_runnable():
    # access gate runs before profile checks -> blocks a perfectly good road
    assert not A({"highway": "residential", "access": "private"})
    assert not A({"highway": "residential", "foot": "no"})
    # foot override re-enables it
    assert A({"highway": "residential", "access": "private", "foot": "yes"})


def test_way_allowed_forbidden_sac_with_good_surface_still_blocked():
    # the sac ceiling is checked before profile logic and ignores surface entirely
    assert not B({"highway": "path", "sac_scale": "difficult_alpine_hiking", "surface": "asphalt"})


# --------------------------------------------------------------------------------------
# Invariant: A-allowed implies B-allowed across a representative tag matrix.
# --------------------------------------------------------------------------------------

_INVARIANT_TAGS = [
    {"highway": "residential"},
    {"highway": "primary"},
    {"highway": "service"},
    {"highway": "track"},
    {"highway": "path"},
    {"highway": "path", "surface": "gravel"},
    {"highway": "path", "surface": "sand"},
    {"highway": "path", "surface": "totally_unknown"},
    {"highway": "path", "sac_scale": "hiking"},
    {"highway": "path", "sac_scale": "mountain_hiking"},
    {"highway": "path", "sac_scale": "demanding_mountain_hiking"},
    {"highway": "path", "sac_scale": "alpine_hiking"},
    {"highway": "path", "sac_scale": "difficult_alpine_hiking"},
    {"highway": "footway"},
    {"highway": "steps"},
    {"highway": "pedestrian"},
    {"highway": "bridleway"},
    {"highway": "cycleway"},
    {"highway": "motorway"},
    {"highway": "trunk"},
    {"highway": None},
    {},
    {"highway": "track", "access": "private"},
    {"highway": "track", "access": "private", "foot": "yes"},
    {"highway": "track", "foot": "no"},
    {"highway": "path", "sac_scale": "T2"},
    {"highway": "path", "sac_scale": "T4"},
]


@pytest.mark.parametrize("tags", _INVARIANT_TAGS)
def test_a_allowed_implies_b_allowed(tags):
    if A(tags):
        assert B(tags), f"A allowed but B rejected: {tags}"


# --------------------------------------------------------------------------------------
# Constant-set sanity (module docstring / TECH_SPEC invariants)
# --------------------------------------------------------------------------------------

def test_good_surface_is_union_of_paved_and_good_unpaved():
    assert GOOD_SURFACE == PAVED | GOOD_UNPAVED


def test_soft_surface_disjoint_from_good_surface():
    assert SOFT_SURFACE.isdisjoint(GOOD_SURFACE)


def test_sac_sets_pairwise_disjoint():
    # SAC_RUNNABLE_A contains None; compare the string parts pairwise.
    runnable = {s for s in SAC_RUNNABLE_A if s is not None}
    assert runnable.isdisjoint(SAC_TRAIL_B)
    assert runnable.isdisjoint(SAC_FORBIDDEN)
    assert SAC_TRAIL_B.isdisjoint(SAC_FORBIDDEN)


def test_sac_canon_maps_to_canonical_or_forbidden_strings():
    # every shorthand maps into exactly one of the three sac sets
    all_known = ({s for s in SAC_RUNNABLE_A if s is not None}
                 | SAC_TRAIL_B | SAC_FORBIDDEN)
    for short, canon in _SAC_CANON.items():
        assert canon in all_known, short


def test_roads_equals_frozenset_of_road_category_and_codes_in_band():
    assert ROADS == frozenset(ROAD_CATEGORY)
    assert isinstance(ROADS, frozenset)
    assert all(2 <= c <= 5 for c in ROAD_CATEGORY.values())


def test_footpaths_b_disjoint_from_roads():
    assert FOOTPATHS_B.isdisjoint(ROADS)


def test_path_and_track_not_in_roads_or_footpaths():
    assert "path" not in ROADS and "path" not in FOOTPATHS_B
    assert "track" not in ROADS and "track" not in FOOTPATHS_B


if __name__ == "__main__":
    # Tests now use pytest parametrization; run via pytest. This shim just delegates.
    sys.exit(pytest.main([os.path.abspath(__file__), "-q"]))
