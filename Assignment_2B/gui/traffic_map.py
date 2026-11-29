"""Data for the TBRGS map (the Streamlit component in gui/map_component/index.html draws and animates it).

map_data: the predicted traffic, every directed road A -> B as its own lane (the map draws it a fixed distance on
screen to the left of its direction of travel, as Australia drives on the left, with arrows showing the direction). Each lane is coloured by
the speed the predicted traffic gives it and carries moving dots: a lane holds flow x length / speed vehicles, one
dot per 10. Routes, A and B, and the intersections (with their predicted counts) go on top.
search_data: an Assignment A search replayed step by step (no traffic): the road network, the intersections the
search expanded in order with the roads it looked at from each, and the path it returned.
"""
import math

GREEN, AMBER, RED = [52, 168, 83], [245, 166, 35], [234, 67, 53]
DOTS_PER_VEHICLE = 0.1      # one moving dot per 10 vehicles on the road (1-8 dots per lane)
# Esri's light grey basemap and its street names (raster tiles, no API key, drawn by deck.gl)
TILES = ["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
         "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"]


def speed_colour(kmh, limit):
    return GREEN if kmh >= 0.9 * limit else AMBER if kmh >= 0.75 * limit else RED


def _local(path):
    lat0 = math.radians(sum(p[1] for p in path) / len(path))
    kx, ky = 111_320 * math.cos(lat0), 110_574
    return [(x * kx, y * ky) for x, y in path], kx, ky


def cumulative_m(path):
    pts, _, _ = _local(path)
    acc = [0.0]
    for p, q in zip(pts, pts[1:]):
        acc.append(acc[-1] + math.dist(p, q))
    return [round(v, 1) for v in acc]


def along(path, frac):
    """The point at a fraction of a polyline's length."""
    seg = [math.dist(p, q) for p, q in zip(path, path[1:])]
    target, acc = frac * (sum(seg) or 1.0), 0.0
    for (p, q), length in zip(zip(path, path[1:]), seg):
        if acc + length >= target:
            t = (target - acc) / length if length else 0.0
            return [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]
        acc += length
    return list(path[-1])


def label_spots(paths, selected):
    """One point per route for its time label, apart from the other labels (selected route first)."""
    spots = {}
    for i in [selected] + [i for i in range(len(paths)) if i != selected]:
        for frac in (0.5, 0.35, 0.65, 0.25, 0.75, 0.15, 0.85):
            spot = along(paths[i], frac)
            if all(math.dist(spot, other) > 0.007 for other in spots.values()):
                break
        spots[i] = spot
    return spots


def direction_labels(coords, forward, back, gap_px=22):
    """The two time labels of a route, at its middle, each beside its own lane: "A -> B" on the left of the
    A -> B direction (Australia drives on the left), "B -> A" on the other side. Offsets are screen pixels
    (x right, y down); each label is anchored on its own side so the two never overlap."""
    mid, a, b = along(coords, .5), along(coords, .45), along(coords, .55)
    dx, dy = (b[0] - a[0]) * math.cos(math.radians(mid[1])), b[1] - a[1]
    norm = math.hypot(dx, dy) or 1.0
    left = [round(-dy / norm * gap_px, 1), round(-dx / norm * gap_px, 1)]
    def label(text, offset, forward):
        x, y = offset
        return {"position": mid, "text": text, "offset": offset, "forward": forward,
                "anchor": "end" if x < -4 else "start" if x > 4 else "middle",
                "baseline": "bottom" if y < -4 else "top" if y > 4 else "center"}
    return [label(forward, left, True), label(back, [-left[0], -left[1]], False)]


def map_data(sites, origin=None, destination=None, routes=(), selected=0, links=None, shortest=None, speed_limit=60.0,
             basemap=True, focus=None, site_flows=None, kind="map"):
    """routes: [{coords, minutes, km}]; links: {(a, b): {path, kmh, veh_h, minutes, km, label}};
    shortest: {coords, minutes, km} or None. Without an origin no A/B markers are drawn; `focus` rings one site
    and `site_flows` (site -> predicted vehicles per 15 min) goes into the site tooltips.
    Returns the JSON-ready map description."""
    pos = sites.set_index("site_id")
    point = lambda s: [float(pos.at[s, "lon"]), float(pos.at[s, "lat"])]
    lanes = []
    for (a, b), link in (links or {}).items():
        path = link["path"]                   # the road's centre line: the map draws each direction on its own side
        cum = cumulative_m(path)
        on_road = link["veh_h"] * cum[-1] / 1000 / max(link["kmh"], 1.0)        # vehicles on the road right now
        lanes.append({"a": int(a), "b": int(b), "path": path, "cum": cum, "kmh": round(link["kmh"], 1),
                      "dots": max(1, min(8, round(on_road * DOTS_PER_VEHICLE))),
                      "colour": speed_colour(link["kmh"], speed_limit), "label": link["label"]})
    shown = list(routes) + ([shortest] if shortest else [])
    ends = [e for e in (origin, destination) if e is not None]
    pts = [point(e) for e in ends] + [c for r in shown for c in r["coords"]]
    if not shown:                       # nothing to fit yet: the whole network
        pts = sites[["lon", "lat"]].values.tolist()
    spots = label_spots([r["coords"] for r in routes], selected) if routes else {}
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    lat0 = (min(lats) + max(lats)) / 2
    span = max(max(lons) - min(lons), (max(lats) - min(lats)) / math.cos(math.radians(lat0)), 0.004)
    return {
        "kind": kind,
        "view": {"longitude": (min(lons) + max(lons)) / 2, "latitude": lat0, "zoom": math.log2(260 / span)},
        "basemap": TILES if basemap else [], "speedLimit": speed_limit, "selected": int(selected),
        "sites": [{"site": int(s), "position": point(s), "flow": (round(float(site_flows[s]), 1) if site_flows else None),
                   "label": f"{s} · {n}" + (f"\n{site_flows[s]:.0f} vehicles / 15 min predicted" if site_flows else "")}
                  for s, n in zip(sites.site_id, sites["name"])],
        "ends": ([{"position": point(origin), "tag": "A" if origin != destination else "A/B", "colour": GREEN}]
                 if origin is not None else []) + ([{"position": point(destination), "tag": "B", "colour": RED}]
                                                   if destination is not None and destination != origin else []),
        "focus": ({"site": int(focus), "position": point(focus), "tag": str(focus)} if focus is not None else None),
        "routes": [{"path": r["coords"], "route": i, "time": f"{r['minutes']:.1f} min", "spot": spots[i],
                    "label": f"Route {i + 1}: {r['minutes']:.1f} min, {r['km']:.2f} km"} for i, r in enumerate(routes)],
        "shortest": ({"path": shortest["coords"], "label": f"Shortest distance: {shortest['km']:.2f} km, "
                      f"{shortest['minutes']:.1f} min in this traffic"} if shortest else None),
        "lanes": lanes,
    }


# ---------------------------------------------------------------- search replay (no traffic)
def search_data(sites, graph, trace, origin, destination, basemap=True):
    """The JSON for search_map: the road network, the intersections the search expanded in order (with the roads
    it looked at from each), and the path it returned. graph: {(a, b): (km, geometry)}; trace: search_trace()."""
    pos = sites.set_index("site_id")
    names = dict(zip(sites.site_id, sites["name"]))
    point = lambda s: [float(pos.at[s, "lon"]), float(pos.at[s, "lat"])]
    roads, neighbours = [], {}
    for (a, b), (km, geometry) in graph.items():
        neighbours.setdefault(a, []).append(b)
        if a < b or (b, a) not in graph:
            roads.append({"a": int(a), "b": int(b), "path": geometry or [point(a), point(b)],
                          "label": f"{a} - {b}: {km:.2f} km"})
    path = list(trace["path"] or [])
    line = [p for a, b in zip(path, path[1:]) for p in (graph[a, b][1] or [point(a), point(b)])]
    data = map_data(sites, origin, destination, basemap=basemap)
    data.update(kind="search", roads=roads, algorithm=trace["algorithm"],
                steps=[{"site": int(s), "children": sorted(int(c) for c in neighbours.get(s, []))} for s in trace["expanded"]],
                names={int(s): str(n) for s, n in names.items()}, path=[int(s) for s in path], pathLine=line,
                distance=trace["distance_km"], created=trace["created"], truncated=trace["truncated"])
    return data
