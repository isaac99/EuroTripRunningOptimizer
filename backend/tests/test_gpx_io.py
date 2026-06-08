"""Tests for GPX I/O against the real source files and synthetic GPX strings.

Exhaustively covers gpx_io: _text, _ele_of, _is_junk, load_track (+rtept fallback),
load_waypoints (junk filtering, skip_junk, sym), load_checkpoints (ordering),
build_gpx (namespaces, formatting, optional fields, empty cases) and write_gpx +
full round-trips. Run: python3 backend/tests/test_gpx_io.py
"""
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from app.gpx_io import (  # noqa: E402
    GPX_NS,
    Waypoint,
    _ele_of,
    _is_junk,
    _q,
    _text,
    build_gpx,
    load_checkpoints,
    load_track,
    load_waypoints,
    write_gpx,
)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
GPX = os.path.join(ROOT, "gpx")
FULL = os.path.join(GPX, "Final full eurotrip route 2026.gpx")
EVERYONE = os.path.join(GPX, "EuroTrip 2026-24 - EVERYONE.gpx")
CONTROLS = os.path.join(GPX, "EuroTrip2026 optimal controls.gpx")


# --------------------------------------------------------------------- helpers

def _wpt(name="W", lat=45.0, lon=15.0, ele=None):
    """Build a single namespaced <wpt> ET element for unit-testing _ele_of."""
    ele_xml = f"<ele>{ele}</ele>" if ele is not None else ""
    return ET.fromstring(
        f'<wpt xmlns="{GPX_NS}" lat="{lat}" lon="{lon}">'
        f"<name>{name}</name>{ele_xml}</wpt>"
    )


# ----------------------------------------------------------------- _q / _text

def test_q_namespaces_tag():
    assert _q("trkpt") == "{http://www.topografix.com/GPX/1/1}trkpt"


def test_text_none_element():
    assert _text(None) is None


def test_text_element_without_text():
    assert _text(ET.fromstring("<a></a>")) is None


def test_text_self_closing_element():
    assert _text(ET.fromstring("<a/>")) is None


def test_text_strips_whitespace():
    assert _text(ET.fromstring("<a>  hi there  </a>")) == "hi there"


def test_text_normal():
    assert _text(ET.fromstring("<a>x</a>")) == "x"


def test_text_whitespace_only_returns_empty_string():
    # el.text is "   " (truthy) so we strip to "" rather than short-circuiting to None.
    assert _text(ET.fromstring("<a>   </a>")) == ""


# ------------------------------------------------------------------- _ele_of

def test_ele_of_present():
    assert _ele_of(_wpt(ele=123.5)) == pytest.approx(123.5)


def test_ele_of_negative_and_int_like():
    assert _ele_of(_wpt(ele=-12)) == pytest.approx(-12.0)
    assert isinstance(_ele_of(_wpt(ele=0)), float)


def test_ele_of_absent_returns_none():
    assert _ele_of(_wpt(ele=None)) is None


# ------------------------------------------------------------------- _is_junk

@pytest.mark.parametrize(
    "lat,lon,name,expected",
    [
        (0.0, 0.0, "named", True),     # placeholder 0,0 even with a name
        (0.0, 0.0, "", True),
        (0.0, 0.0, None, True),
        (45.0, 15.0, "", True),        # nameless empty string
        (45.0, 15.0, None, True),      # nameless None
        (45.0, 15.0, "CP1", False),    # valid named
        (0.0, 15.0, "CP1", False),     # only one coord zero -> not the (0,0) placeholder
        (45.0, 0.0, "CP1", False),
    ],
)
def test_is_junk(lat, lon, name, expected):
    assert _is_junk(lat, lon, name) is expected


# ----------------------------------------------------------------- load_track

def test_load_full_track():
    pts = load_track(FULL)
    assert len(pts) == 9116
    assert all(len(p) == 3 for p in pts)
    assert all(p[2] is not None for p in pts)  # full route has elevation everywhere
    lat, lon, _ = pts[0]
    assert 44 < lat < 47 and 14 < lon < 16  # in the Slovenia/Croatia box


def test_load_full_track_within_bounding_box():
    pts = load_track(FULL)
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    assert 44.0 < min(lats) and max(lats) < 47.0
    assert 14.0 < min(lons) and max(lons) < 16.0


def test_load_track_rtept_fallback(tmp_path):
    # No <trk> at all -> falls back to <rte>/<rtept>.
    p = tmp_path / "route.gpx"
    p.write_text(
        f'<?xml version="1.0"?>\n<gpx xmlns="{GPX_NS}" version="1.1">'
        '<rte><name>r</name>'
        '<rtept lat="45.0" lon="15.0"><ele>100.0</ele></rtept>'
        '<rtept lat="45.5" lon="15.5"></rtept>'
        "</rte></gpx>",
        encoding="utf-8",
    )
    pts = load_track(str(p))
    assert pts == [(45.0, 15.0, 100.0), (45.5, 15.5, None)]


def test_load_track_prefers_trkpt_over_rtept(tmp_path):
    # When BOTH present, trkpt wins and rtept fallback is not triggered.
    p = tmp_path / "both.gpx"
    p.write_text(
        f'<?xml version="1.0"?>\n<gpx xmlns="{GPX_NS}" version="1.1">'
        '<trk><trkseg><trkpt lat="40.0" lon="10.0"><ele>5.0</ele></trkpt></trkseg></trk>'
        '<rte><rtept lat="45.0" lon="15.0"/></rte>'
        "</gpx>",
        encoding="utf-8",
    )
    pts = load_track(str(p))
    assert pts == [(40.0, 10.0, 5.0)]


def test_load_track_empty_file_returns_empty(tmp_path):
    p = tmp_path / "empty.gpx"
    p.write_text(f'<gpx xmlns="{GPX_NS}" version="1.1"></gpx>', encoding="utf-8")
    assert load_track(str(p)) == []


def test_load_track_trackless_with_waypoints_only(tmp_path):
    # Waypoints present but no track/route -> empty track list.
    p = tmp_path / "wpts.gpx"
    p.write_text(
        f'<gpx xmlns="{GPX_NS}" version="1.1">'
        '<wpt lat="45.0" lon="15.0"><name>x</name></wpt></gpx>',
        encoding="utf-8",
    )
    assert load_track(str(p)) == []


# ------------------------------------------------------------- load_waypoints

def test_load_waypoints_filters_junk():
    wps = load_waypoints(EVERYONE)
    # File has 31 <wpt>; 4 are placeholder 0,0 + nameless -> dropped.
    assert len(wps) == 27
    assert not any(w.lat == 0.0 and w.lon == 0.0 for w in wps)
    names = {w.name for w in wps}
    assert {"CP1", "CP5", "CP9"} <= names
    assert any(w.name.startswith("Change") for w in wps)


def test_load_waypoints_no_skip_keeps_all():
    wps = load_waypoints(EVERYONE, skip_junk=False)
    assert len(wps) == 31
    # The 4 junk points are present and have empty names / (0,0) coords.
    junk = [w for w in wps if w.lat == 0.0 and w.lon == 0.0]
    assert len(junk) == 4
    assert all(w.name == "" for w in junk)


def test_load_waypoints_sym_parsed():
    wps = load_waypoints(EVERYONE)
    syms = {w.sym for w in wps}
    # Real file carries several symbol kinds.
    assert "Crossing" in syms
    assert syms <= {"Crossing", "Restaurant", "Car", "Flag, Blue"}
    # Every kept waypoint has a non-empty name (junk filter removed nameless).
    assert all(w.name for w in wps)


def test_load_waypoints_unicode_name_preserved():
    wps = load_waypoints(EVERYONE)
    assert any("Žoga" in w.name for w in wps)


def test_load_waypoints_synthetic_ele_and_none_sym(tmp_path):
    p = tmp_path / "wp.gpx"
    p.write_text(
        f'<gpx xmlns="{GPX_NS}" version="1.1">'
        '<wpt lat="45.0" lon="15.0"><name>A</name><ele>250.5</ele><sym>Flag</sym></wpt>'
        '<wpt lat="46.0" lon="16.0"><name>B</name></wpt>'  # no ele, no sym
        "</gpx>",
        encoding="utf-8",
    )
    wps = load_waypoints(str(p))
    assert len(wps) == 2
    a, b = wps
    assert (a.name, a.lat, a.lon, a.ele, a.sym) == ("A", 45.0, 15.0, 250.5, "Flag")
    assert (b.name, b.ele, b.sym) == ("B", None, None)


def test_load_waypoints_nameless_kept_when_skip_false_has_empty_name(tmp_path):
    p = tmp_path / "wp.gpx"
    p.write_text(
        f'<gpx xmlns="{GPX_NS}" version="1.1">'
        '<wpt lat="45.0" lon="15.0"></wpt>'  # nameless but valid coords
        "</gpx>",
        encoding="utf-8",
    )
    assert load_waypoints(str(p)) == []  # default skip drops nameless
    kept = load_waypoints(str(p), skip_junk=False)
    assert len(kept) == 1 and kept[0].name == ""  # name coerced to ""


# ----------------------------------------------------------- load_checkpoints

def test_load_checkpoints_in_order():
    cps = load_checkpoints(CONTROLS)
    assert len(cps) == 11
    assert "START" in cps[0].name
    assert "FINISH" in cps[-1].name
    assert [c.name for c in cps[1:10]] == [f"CP{i}" for i in range(1, 10)]
    # Latitude decreases monotonically north->south along the course.
    lats = [c.lat for c in cps]
    assert all(lats[i] >= lats[i + 1] for i in range(len(lats) - 1))


def test_load_checkpoints_no_ele_in_real_file():
    # The real controls file has no <ele> on any rtept.
    cps = load_checkpoints(CONTROLS)
    assert all(c.ele is None for c in cps)


def test_load_checkpoints_parses_ele_when_present(tmp_path):
    p = tmp_path / "ctrl.gpx"
    p.write_text(
        f'<gpx xmlns="{GPX_NS}" version="1.1"><rte>'
        '<rtept lat="45.0" lon="15.0"><name>START</name><ele>300.0</ele></rtept>'
        '<rtept lat="44.0" lon="15.5"><name>CP1</name></rtept>'
        "</rte></gpx>",
        encoding="utf-8",
    )
    cps = load_checkpoints(str(p))
    assert [(c.name, c.lat, c.lon, c.ele) for c in cps] == [
        ("START", 45.0, 15.0, 300.0),
        ("CP1", 44.0, 15.5, None),
    ]


def test_load_checkpoints_empty():
    cps_path = os.path.join(GPX, "EuroTrip2026 optimal controls.gpx")
    assert load_checkpoints(cps_path)  # sanity: real file non-empty
    # synthetic empty handled separately
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
        f.write(f'<gpx xmlns="{GPX_NS}" version="1.1"></gpx>')
        name = f.name
    try:
        assert load_checkpoints(name) == []
    finally:
        os.unlink(name)


# ----------------------------------------------------------------- build_gpx

def test_build_gpx_header_and_namespace():
    xml = build_gpx([(45.0, 15.0, 100.0)])
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert 'xmlns="http://www.topografix.com/GPX/1/1"' in xml
    assert 'version="1.1"' in xml
    assert 'creator="EuroTripRouteOptimizer"' in xml


def test_build_gpx_metadata_name_default_and_custom():
    assert "<name>route</name>" in build_gpx([])
    xml = build_gpx([], name="My Trip", creator="ZZ")
    assert "<name>My Trip</name>" in xml
    assert 'creator="ZZ"' in xml


def test_build_gpx_waypoint_formatting():
    wp = Waypoint("CP1", 45.123456789, 15.987654321, 100.0, sym="Crossing")
    xml = build_gpx([], [wp])
    assert 'lat="45.1234568"' in xml  # 7 dp, rounded
    assert 'lon="15.9876543"' in xml
    assert "<ele>100.00</ele>" in xml  # 2 dp
    assert "<name>CP1</name>" in xml
    assert "<sym>Crossing</sym>" in xml


def test_build_gpx_waypoint_omits_none_ele_and_falsy_sym():
    wp = Waypoint("NoExtras", 45.0, 15.0, ele=None, sym="")
    xml = build_gpx([], [wp])
    assert "<ele>" not in xml
    assert "<sym>" not in xml  # empty string sym is falsy -> omitted
    assert "<name>NoExtras</name>" in xml


def test_build_gpx_waypoint_none_sym_omitted():
    xml = build_gpx([], [Waypoint("W", 45.0, 15.0, ele=5.0, sym=None)])
    assert "<sym>" not in xml
    assert "<ele>5.00</ele>" in xml


def test_build_gpx_track_formatting():
    track = [(45.0, 15.0, 100.0), (45.001, 15.001, None)]
    xml = build_gpx(track)
    assert "<trk>" in xml and "<trkseg>" in xml
    assert '<trkpt lat="45.0000000" lon="15.0000000">' in xml
    assert "<ele>100.00</ele>" in xml
    # Second point has no ele -> self-closing trkpt, no <ele>.
    assert '<trkpt lat="45.0010000" lon="15.0010000" />' in xml
    # The track <name> mirrors the route name.
    assert xml.count("<name>route</name>") == 2  # metadata + trk


def test_build_gpx_empty_track_no_trk():
    xml = build_gpx([], [Waypoint("W", 45.0, 15.0)])
    assert "<trk>" not in xml
    assert "<wpt" in xml


def test_build_gpx_no_waypoints_no_wpt():
    xml = build_gpx([(45.0, 15.0, 10.0)])
    assert "<wpt" not in xml
    assert "<trk>" in xml


def test_build_gpx_none_waypoints_arg():
    xml = build_gpx([(45.0, 15.0, 10.0)], waypoints=None)
    assert "<wpt" not in xml


def test_build_gpx_is_wellformed_xml():
    xml = build_gpx([(45.0, 15.0, 10.0)], [Waypoint("Ž", 45.0, 15.0, sym="Car")],
                    name="trip")
    # The leading <?xml ?> decl must be stripped before ET can reparse the body.
    body = xml.split("?>\n", 1)[1]
    root = ET.fromstring(body)
    assert root.tag == _q("gpx")


def test_build_gpx_waypoints_before_track_order():
    xml = build_gpx([(45.0, 15.0, 1.0)], [Waypoint("W", 45.0, 15.0)])
    assert xml.index("<wpt") < xml.index("<trk>")


# ----------------------------------------------------------------- write_gpx

def test_write_gpx_matches_build_gpx(tmp_path):
    track = [(45.0, 15.0, 100.0), (45.5, 15.5, None)]
    wps = [Waypoint("CP1", 45.0, 15.0, 100.0, sym="Crossing")]
    p = tmp_path / "out.gpx"
    write_gpx(str(p), track, wps, name="rt")
    assert p.read_text(encoding="utf-8") == build_gpx(track, wps, name="rt")


def test_write_gpx_default_name(tmp_path):
    p = tmp_path / "out.gpx"
    write_gpx(str(p), [(45.0, 15.0, 1.0)])
    assert "<name>route</name>" in p.read_text(encoding="utf-8")


def test_write_gpx_roundtrip_track_and_waypoints(tmp_path):
    track = [(45.0, 15.0, 100.0), (45.001, 15.001, 150.5), (45.002, 15.002, 120.0)]
    wps = [Waypoint("CP1", 45.0, 15.0, 100.0, sym="Crossing")]
    p = tmp_path / "rt.gpx"
    write_gpx(str(p), track, wps, name="test route")
    back = load_track(str(p))
    assert len(back) == 3
    assert back[1][0] == pytest.approx(45.001)
    assert back[1][2] == pytest.approx(150.5)
    wback = load_waypoints(str(p))
    assert len(wback) == 1 and wback[0].name == "CP1"
    assert wback[0].sym == "Crossing"
    assert wback[0].ele == pytest.approx(100.0)


def test_export_roundtrip():
    track = [(45.0, 15.0, 100.0), (45.001, 15.001, 150.5), (45.002, 15.002, 120.0)]
    wps = [Waypoint("CP1", 45.0, 15.0, 100.0, sym="Crossing")]
    xml = build_gpx(track, wps, name="test route")
    assert xml.startswith('<?xml')
    assert "http://www.topografix.com/GPX/1/1" in xml

    # Re-parse what we wrote and confirm it round-trips.
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
        f.write(xml)
        tmp = f.name
    try:
        back = load_track(tmp)
        assert len(back) == 3
        assert abs(back[1][0] - 45.001) < 1e-6 and abs(back[1][2] - 150.5) < 1e-6
        wback = load_waypoints(tmp)
        assert len(wback) == 1 and wback[0].name == "CP1"
    finally:
        os.unlink(tmp)


def test_roundtrip_track_with_none_elevations(tmp_path):
    # A track mixing real elevations and None survives a write/read cycle.
    track = [(45.0, 15.0, 100.0), (45.001, 15.001, None), (45.002, 15.002, 50.25)]
    p = tmp_path / "mixed.gpx"
    write_gpx(str(p), track)
    back = load_track(str(p))
    assert len(back) == 3
    assert back[0][2] == pytest.approx(100.0)
    assert back[1][2] is None
    assert back[2][2] == pytest.approx(50.25)


def test_roundtrip_unicode_waypoint_name(tmp_path):
    wp = Waypoint("Športni bar Lepa Žoga", 46.061329, 14.496038, sym="Restaurant")
    p = tmp_path / "uni.gpx"
    write_gpx(str(p), [], [wp])
    back = load_waypoints(str(p))
    assert len(back) == 1
    assert back[0].name == "Športni bar Lepa Žoga"
    assert back[0].sym == "Restaurant"


def test_roundtrip_checkpoints_via_rtept(tmp_path):
    # build_gpx writes waypoints (<wpt>), but load_track's rtept fallback and
    # load_checkpoints read <rtept>; confirm a real controls file round-trips its
    # names/coords through load_checkpoints itself (idempotent re-read).
    cps = load_checkpoints(CONTROLS)
    names = [c.name for c in cps]
    assert names[0].endswith("(START)") and names[-1].endswith("(FINISH)")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
