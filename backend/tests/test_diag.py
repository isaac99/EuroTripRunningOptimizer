"""Tests for app.diag — the print-only corridor-network diagnostic CLI.

diag.main() needs the osmium CLI + the big .pbf (neither available here), so we drive
it with the heavy parts mocked:
  * diag._corridor     -> a tiny synthetic ([cps], [(lat,lon)...], buffer) tuple,
  * diag.extract_corridor -> no-op (never shell out to the osmium binary),
  * diag.osmium.SimpleHandler -> a fake base class whose apply_file is a no-op OR
    replays a handful of synthetic ways so the incA/incB/excluded counters + the
    percentage line are exercised.
corridor_polygon is left REAL (its synthetic input is valid) so its wiring is checked too.

We also assert the import-level wiring (PBFS / way_allowed / osmium etc. referenced).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app.diag as diag  # noqa: E402
from app.osm_filters import way_allowed  # noqa: E402


# --------------------------------------------------------------------------- fakes

class _Tag:
    def __init__(self, k, v):
        self.k = k
        self.v = v


class _Loc:
    def __init__(self, lat, lon, valid=True):
        self.lat = lat
        self.lon = lon
        self._valid = valid

    def valid(self):
        return self._valid


class _NodeRef:
    def __init__(self, lat, lon, valid=True):
        self.location = _Loc(lat, lon, valid)


class _Way:
    """Minimal stand-in for an osmium way object."""
    def __init__(self, tags: dict, node_coords):
        self.tags = [_Tag(k, v) for k, v in tags.items()]
        # node_coords: list of (lat, lon) or (lat, lon, valid)
        self.nodes = [
            _NodeRef(c[0], c[1], c[2] if len(c) > 2 else True) for c in node_coords
        ]


def _make_fake_simplehandler(ways):
    """Return a fake SimpleHandler base class whose apply_file replays `ways`
    through the subclass's overridden .way() method (mirrors osmium's dispatch)."""
    class FakeSimpleHandler:
        def __init__(self, *a, **k):
            pass

        def apply_file(self, path, locations=False, **k):
            # record what diag passed us so tests can assert it
            FakeSimpleHandler.last_path = path
            FakeSimpleHandler.last_locations = locations
            for w in ways:
                self.way(w)

    FakeSimpleHandler.last_path = None
    FakeSimpleHandler.last_locations = None
    return FakeSimpleHandler


def _tiny_corridor():
    """A valid ([cps], [(lat,lon)...], buffer) tuple for diag._corridor's contract.
    corridor_polygon only needs the (lat,lon) list + buffer, so cps can be a stub."""
    cps = [object(), object()]
    pts = [(45.0, 14.0), (45.1, 14.1), (45.2, 14.05)]
    buf = 2.5
    return cps, pts, buf


@pytest.fixture
def patch_heavy(monkeypatch):
    """Patch corridor + extract_corridor; leave corridor_polygon real. Returns a
    helper that installs a fake SimpleHandler replaying the given ways."""
    monkeypatch.setattr(diag, "_corridor", lambda mode, buf: _tiny_corridor())
    monkeypatch.setattr(diag, "extract_corridor",
                        lambda pbfs, poly, out: out)  # no-op, no osmium shell-out

    def install(ways):
        Fake = _make_fake_simplehandler(ways)
        monkeypatch.setattr(diag.osmium, "SimpleHandler", Fake)
        return Fake
    return install


# --------------------------------------------------------------------------- import wiring

def test_module_imports_cleanly():
    # importing at top of file already exercised this; re-import is a no-op but explicit.
    import importlib
    importlib.import_module("app.diag")


def test_main_is_callable_with_default_mode_signature():
    assert callable(diag.main)
    # default arg is "free"
    import inspect
    assert inspect.signature(diag.main).parameters["mode"].default == "free"


def test_wiring_references_expected_symbols():
    # diag re-exports/uses these from its sibling modules.
    assert diag.PBFS is not None and isinstance(diag.PBFS, list)
    assert diag.way_allowed is way_allowed
    assert callable(diag._corridor)
    assert callable(diag.corridor_polygon)
    assert callable(diag.extract_corridor)
    assert callable(diag.haversine_m)
    assert hasattr(diag.osmium, "SimpleHandler")


# --------------------------------------------------------------------------- smoke (no ways)

def test_main_smoke_no_ways(patch_heavy, capsys):
    patch_heavy([])  # apply_file is effectively a no-op (replays zero ways)
    diag.main("free")  # must not raise
    out = capsys.readouterr().out
    # All five report sections + the MODE header are present.
    assert "MODE=free" in out
    assert "corridor buffer=2.5 km" in out
    assert "ALL highway ways in corridor" in out
    assert "Profile A" in out
    assert "ADDED by trails toggle" in out
    assert "EXCLUDED" in out
    # Every block prints its TOTAL line.
    assert out.count("TOTAL") == 4
    # With zero ways the routable network is empty -> percentage line is suppressed.
    assert "Trails toggle adds" not in out


def test_main_smoke_default_mode_arg(patch_heavy, capsys):
    # corridor is patched to ignore mode, but main()'s default arg path must work.
    patch_heavy([])
    diag.main()
    out = capsys.readouterr().out
    assert "MODE=free" in out  # default mode threaded into the header


# --------------------------------------------------------------------------- handler plumbing

def test_apply_file_receives_locations_true(patch_heavy):
    Fake = patch_heavy([])
    diag.main("free")
    # diag calls H().apply_file(pbf, locations=True)
    assert Fake.last_locations is True
    assert Fake.last_path is not None


def test_way_without_highway_is_skipped(patch_heavy, capsys):
    # A way with no highway tag must hit the early `return` and not be counted.
    ways = [_Way({"name": "river"}, [(45.0, 14.0), (45.01, 14.01)])]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    # still no routable network -> no percentage line, all blocks empty.
    assert "Trails toggle adds" not in out
    assert "MODE=free" in out


# --------------------------------------------------------------------------- counter exercise

def _coords_for_len():
    # ~1.5 km apart so blocks print a non-trivial km figure (deterministic).
    return [(45.0, 14.0), (45.0, 14.02)]


def test_profile_a_way_counted_in_incA(patch_heavy, capsys):
    # primary road: way_allowed(False)=True -> goes to incA, NOT incB/excluded.
    assert way_allowed({"highway": "primary"}, False) is True
    ways = [_Way({"highway": "primary"}, _coords_for_len())]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    # Appears under the ALL block and the Profile A block.
    assert "primary" in out
    # tA>0, tB==0 -> percentage line present, 0.0% added.
    assert "Trails toggle adds 0 km of paths (0.0% of the routable network)." in out


def test_profile_b_way_counted_in_incB(patch_heavy, capsys):
    # footway: rejected by A (allowed False) but accepted with trails (allowed True).
    assert way_allowed({"highway": "footway"}, False) is False
    assert way_allowed({"highway": "footway"}, True) is True
    ways = [_Way({"highway": "footway"}, _coords_for_len())]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    assert "footway" in out
    # tA==0, tB>0 -> 100% of routable network is trails.
    assert "100.0% of the routable network" in out


def test_excluded_way_counted_in_excluded(patch_heavy, capsys):
    # motorway: rejected by BOTH profiles -> excluded; routable network empty.
    assert way_allowed({"highway": "motorway"}, False) is False
    assert way_allowed({"highway": "motorway"}, True) is False
    ways = [_Way({"highway": "motorway"}, _coords_for_len())]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    assert "motorway" in out
    # No routable network -> percentage line suppressed.
    assert "Trails toggle adds" not in out


def test_mixed_ways_exercise_all_three_buckets_and_percentage(patch_heavy, capsys):
    ways = [
        _Way({"highway": "primary"}, _coords_for_len()),    # -> incA
        _Way({"highway": "primary"}, _coords_for_len()),    # -> incA (same hw aggregates)
        _Way({"highway": "footway"}, _coords_for_len()),    # -> incB
        _Way({"highway": "motorway"}, _coords_for_len()),   # -> excluded
        _Way({"name": "x"}, _coords_for_len()),             # no highway -> skipped
    ]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    for hw in ("primary", "footway", "motorway"):
        assert hw in out
    # Both tA and tB > 0 -> percentage line present with a finite %.
    assert "Trails toggle adds" in out
    assert "% of the routable network" in out


def test_way_with_no_valid_nodes_has_zero_length(patch_heavy, capsys):
    # All node locations invalid -> pts empty -> L=0; way still counted (hw present).
    ways = [_Way({"highway": "primary"},
                 [(45.0, 14.0, False), (45.0, 14.02, False)])]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    assert "primary" in out
    # length 0 -> tA==0 and tB==0 -> percentage line suppressed.
    assert "Trails toggle adds" not in out


def test_single_node_way_has_zero_length(patch_heavy, capsys):
    # One valid node -> zip(pts, pts[1:]) empty -> L=0, no crash.
    ways = [_Way({"highway": "primary"}, [(45.0, 14.0)])]
    patch_heavy(ways)
    diag.main("free")
    out = capsys.readouterr().out
    assert "primary" in out
    assert "Trails toggle adds" not in out  # zero length -> suppressed
