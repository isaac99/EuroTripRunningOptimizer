"""
GPX read/write for the EuroTrip route optimizer (stdlib only -- zero deps).

Handles the three source files in gpx/:
  - track files  (<trk>/<trkpt> with <ele>)         -> load_track
  - waypoint set (<wpt>, with junk 0,0 points)       -> load_waypoints
  - control route(<rte>/<rtept>, checkpoints in order) -> load_checkpoints

and writes phone-loadable GPX 1.1 (track line + checkpoint waypoints, elevation
included) for export -- a hard output requirement.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

GPX_NS = "http://www.topografix.com/GPX/1/1"
_NS = {"g": GPX_NS}

# (lat, lon, ele|None) -- same shape the cost model consumes.
Point = tuple[float, float, "float | None"]


@dataclass
class Waypoint:
    name: str
    lat: float
    lon: float
    ele: float | None = None
    sym: str | None = None


def _q(tag: str) -> str:
    return f"{{{GPX_NS}}}{tag}"


def _text(el: ET.Element | None) -> str | None:
    return el.text.strip() if el is not None and el.text else None


def _ele_of(el: ET.Element) -> float | None:
    t = _text(el.find("g:ele", _NS))
    return float(t) if t is not None else None


def _is_junk(lat: float, lon: float, name: str | None) -> bool:
    """Drop the placeholder 0,0 waypoints and nameless markers."""
    if lat == 0.0 and lon == 0.0:
        return True
    return not name


# --------------------------------------------------------------------------- read

def load_track(path: str) -> list[Point]:
    """All trackpoints (in order). Falls back to <rte>/<rtept> if no track present."""
    root = ET.parse(path).getroot()
    pts: list[Point] = []
    for tp in root.iter(_q("trkpt")):
        pts.append((float(tp.get("lat")), float(tp.get("lon")), _ele_of(tp)))
    if not pts:
        for rp in root.iter(_q("rtept")):
            pts.append((float(rp.get("lat")), float(rp.get("lon")), _ele_of(rp)))
    return pts


def load_waypoints(path: str, skip_junk: bool = True) -> list[Waypoint]:
    """All <wpt> entries, dropping placeholder 0,0 / nameless points by default."""
    root = ET.parse(path).getroot()
    out: list[Waypoint] = []
    for wp in root.iter(_q("wpt")):
        lat, lon = float(wp.get("lat")), float(wp.get("lon"))
        name = _text(wp.find("g:name", _NS))
        if skip_junk and _is_junk(lat, lon, name):
            continue
        out.append(Waypoint(name=name or "", lat=lat, lon=lon,
                            ele=_ele_of(wp), sym=_text(wp.find("g:sym", _NS))))
    return out


def load_checkpoints(path: str) -> list[Waypoint]:
    """Ordered checkpoint list from the control-route file (<rtept> in document order)."""
    root = ET.parse(path).getroot()
    out: list[Waypoint] = []
    for rp in root.iter(_q("rtept")):
        out.append(Waypoint(
            name=_text(rp.find("g:name", _NS)) or "",
            lat=float(rp.get("lat")), lon=float(rp.get("lon")), ele=_ele_of(rp),
        ))
    return out


# -------------------------------------------------------------------------- write

def build_gpx(track: list[Point], waypoints: list[Waypoint] | None = None,
              name: str = "route", creator: str = "EuroTripRouteOptimizer") -> str:
    """Serialize a track + checkpoint waypoints to a GPX 1.1 string (phone-loadable)."""
    ET.register_namespace("", GPX_NS)
    gpx = ET.Element(_q("gpx"), {"version": "1.1", "creator": creator})
    md = ET.SubElement(gpx, _q("metadata"))
    ET.SubElement(md, _q("name")).text = name

    for wp in waypoints or []:
        w = ET.SubElement(gpx, _q("wpt"), {"lat": f"{wp.lat:.7f}", "lon": f"{wp.lon:.7f}"})
        if wp.ele is not None:
            ET.SubElement(w, _q("ele")).text = f"{wp.ele:.2f}"
        ET.SubElement(w, _q("name")).text = wp.name
        if wp.sym:
            ET.SubElement(w, _q("sym")).text = wp.sym

    if track:
        trk = ET.SubElement(gpx, _q("trk"))
        ET.SubElement(trk, _q("name")).text = name
        seg = ET.SubElement(trk, _q("trkseg"))
        for lat, lon, ele in track:
            tp = ET.SubElement(seg, _q("trkpt"), {"lat": f"{lat:.7f}", "lon": f"{lon:.7f}"})
            if ele is not None:
                ET.SubElement(tp, _q("ele")).text = f"{ele:.2f}"

    ET.indent(gpx)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(gpx, encoding="unicode")


def write_gpx(path: str, track: list[Point], waypoints: list[Waypoint] | None = None,
              name: str = "route") -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_gpx(track, waypoints, name=name))
