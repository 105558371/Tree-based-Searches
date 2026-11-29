"""Animated traffic map for the Route Guidance page (deck.gl in an iframe, no API key).

Every directed road A -> B is drawn as its own lane, offset to the left of its direction of travel (Australia
drives on the left), so the two directions of a road sit side by side. Each lane is coloured by the speed the
predicted traffic gives it, and dots move along it: more dots = more predicted vehicles, faster dots = faster
traffic (a lane shows the vehicles on it at one moment: flow x length / speed). The route options are drawn as wide bands under the lanes (blue = selected, grey = others) and the
shortest-distance route (what the Part A search finds on distance alone) as a dashed purple line.
The data goes into a JSON block (id "tbrgs-data"), which the page script and the tests read.
"""
import json
import math

GREEN, AMBER, RED = [52, 168, 83], [245, 166, 35], [234, 67, 53]
LANE_OFFSET_M = 16          # each direction's lane is drawn this far left of the road's centre line
DOTS_PER_VEHICLE = 0.1      # one moving dot per 10 vehicles on the road (1-8 dots per lane)
# Esri's light grey basemap and its street names (raster tiles, no API key; drawn by deck.gl itself, because
# a vector basemap's web workers do not start in Streamlit's inline iframe)
TILES = ["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
         "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"]


def speed_colour(kmh, limit):
    return GREEN if kmh >= 0.9 * limit else AMBER if kmh >= 0.75 * limit else RED


def _local(path):
    lat0 = math.radians(sum(p[1] for p in path) / len(path))
    kx, ky = 111_320 * math.cos(lat0), 110_574
    return [(x * kx, y * ky) for x, y in path], kx, ky


def offset_left(path, metres=LANE_OFFSET_M):
    """The polyline moved `metres` to the left of its direction of travel."""
    pts, kx, ky = _local(path)
    out = []
    for i, (x, y) in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = math.hypot(dx, dy) or 1.0
        out.append([round((x - dy / norm * metres) / kx, 6), round((y + dx / norm * metres) / ky, 6)])
    return out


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
        path = offset_left(link["path"])
        cum = cumulative_m(path)
        on_road = link["veh_h"] * cum[-1] / 1000 / max(link["kmh"], 1.0)        # vehicles on the road right now
        lanes.append({"a": int(a), "b": int(b), "path": path, "cum": cum, "kmh": round(link["kmh"], 1),
                      "dots": max(1, min(8, round(on_road * DOTS_PER_VEHICLE))),
                      "colour": speed_colour(link["kmh"], speed_limit), "label": link["label"]})
    shown = list(routes) + ([shortest] if shortest else [])
    pts = ([point(origin), point(destination)] if origin is not None else []) + [c for r in shown for c in r["coords"]]
    if not shown:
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
        "ends": ([{"position": point(origin), "tag": "A" if origin != destination else "A/B", "colour": GREEN},
                  {"position": point(destination), "tag": "B", "colour": RED}] if origin is not None else []),
        "focus": ({"site": int(focus), "position": point(focus), "tag": str(focus)} if focus is not None else None),
        "routes": [{"path": r["coords"], "route": i, "time": f"{r['minutes']:.1f} min", "spot": spots[i],
                    "label": f"Route {i + 1}: {r['minutes']:.1f} min, {r['km']:.2f} km"} for i, r in enumerate(routes)],
        "shortest": ({"path": shortest["coords"], "label": f"Shortest distance: {shortest['km']:.2f} km, "
                      f"{shortest['minutes']:.1f} min in this traffic"} if shortest else None),
        "lanes": lanes,
    }


def traffic_map(*args, height=600, **kwargs):
    """The animated map as a self-contained HTML page (for st.iframe)."""
    data = json.dumps(map_data(*args, **kwargs)).replace("</", "<\\/")
    return PAGE.replace("__HEIGHT__", str(height)).replace("__DATA__", data)


def read_data(html):
    """The map description embedded in a traffic_map page (used by the tests)."""
    start = html.index('<script id="tbrgs-data" type="application/json">') + len('<script id="tbrgs-data" type="application/json">')
    return json.loads(html[start:html.index("</script>", start)].replace("<\\/", "</"))


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<script src="https://unpkg.com/deck.gl@9.1.14/dist.min.js"></script>
<style>
 html,body{margin:0;height:100%;font-family:"Source Sans Pro",Roboto,Arial,sans-serif;font-size:13px;color:#31333f}
 #map{position:relative;height:__HEIGHT__px;border-radius:12px;overflow:hidden;background:#eef0f2}
 .panel{position:absolute;z-index:5;background:rgba(255,255,255,.94);border-radius:10px;padding:8px 11px;
        box-shadow:0 1px 4px rgba(0,0,0,.18);line-height:1.55}
 #controls{top:10px;left:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;max-width:calc(100% - 40px)}
 #legend{bottom:22px;left:10px;max-width:330px}
 .credit{position:absolute;right:6px;bottom:3px;z-index:5;font-size:10px;color:#555;background:rgba(255,255,255,.75);padding:0 4px}
 button{border:1px solid #c7cad1;background:#fff;border-radius:8px;padding:3px 10px;cursor:pointer;font:inherit}
 .sw{display:inline-block;width:18px;height:6px;border-radius:3px;vertical-align:middle;margin-right:4px}
 .credit{position:absolute;right:6px;bottom:3px;z-index:2;font-size:10px;color:#666;background:rgba(255,255,255,.7)}
</style></head><body>
<div id="map">
 <div id="controls" class="panel">
  <button id="play">&#10073;&#10073; Pause traffic</button>
  <label>Speed-up <input id="rate" type="range" min="10" max="150" value="60" style="width:90px;vertical-align:middle"></label>
  <label><input id="show-traffic" type="checkbox" checked> Traffic</label>
  <label id="routes-toggle"><input id="show-routes" type="checkbox" checked> Other routes</label>
 </div>
 <div class="credit">Basemap &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors</div>
 <div id="legend" class="panel">
  <div id="legend-traffic"><b>Predicted traffic</b> (moving dots, both directions, each on its own side)<br>
  more dots = more cars &middot; faster dots = faster traffic<br>
  <span class="sw" style="background:#34a853"></span>free-flowing
  <span class="sw" style="background:#f5a623"></span>busy
  <span class="sw" style="background:#ea4335"></span>slow</div>
  <div id="legend-routes"><span class="sw" style="background:#4285f4;height:9px"></span>your route
  <span class="sw" style="background:#9aa0a6;height:9px"></span>other options<br>
  <span class="sw" style="background:repeating-linear-gradient(90deg,#8e24aa 0 6px,transparent 6px 10px)"></span>shortest distance (no traffic)</div>
  <div id="legend-sites">White dots = SCATS intersections (hover for names)</div>
 </div>
</div>
<script id="tbrgs-data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('tbrgs-data').textContent);
const hide = id => { document.getElementById(id).style.display = 'none'; };
if (!D.routes.length) { hide('routes-toggle'); hide('legend-routes'); }
if (!D.lanes.length) { hide('controls'); hide('legend-traffic'); } else { hide('legend-sites'); }
const BLUE = [66, 133, 244], DARK = [26, 86, 196];
let playing = !(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches), clock = 0, last = null;
const dots = [];
D.lanes.forEach((lane, li) => { for (let j = 0; j < lane.dots; j++) dots.push({lane: li, phase: (j + 0.37 * (li % 7) / 7) / lane.dots}); });
function along(lane, s) {             // [lon, lat] at s metres along a lane
  const c = lane.cum, p = lane.path; let i = 1;
  while (i < c.length - 1 && c[i] < s) i++;
  const t = (s - c[i - 1]) / ((c[i] - c[i - 1]) || 1);
  return [p[i - 1][0] + t * (p[i][0] - p[i - 1][0]), p[i - 1][1] + t * (p[i][1] - p[i - 1][1])];
}
function dotPosition(d) {
  const lane = D.lanes[d.lane], len = lane.cum[lane.cum.length - 1] || 1;
  const s = (d.phase * len + clock * lane.kmh / 3.6) % len;
  return along(lane, s);
}
function staticLayers(showRoutes) {
  const others = D.routes.filter(r => r.route !== D.selected), sel = D.routes.filter(r => r.route === D.selected);
  return [
    new deck.PathLayer({id: 'others', data: showRoutes ? others : [], getPath: r => r.path, getColor: [120, 126, 134, 120],
      getWidth: 12, widthUnits: 'pixels', capRounded: true, jointRounded: true, pickable: true}),
    new deck.PathLayer({id: 'selected-edge', data: sel, getPath: r => r.path, getColor: DARK.concat([200]), getWidth: 17,
      widthUnits: 'pixels', capRounded: true, jointRounded: true}),
    new deck.PathLayer({id: 'selected', data: sel, getPath: r => r.path, getColor: BLUE.concat([150]), getWidth: 14,
      widthUnits: 'pixels', capRounded: true, jointRounded: true, pickable: true}),
    new deck.PathLayer({id: 'lanes', data: D.lanes, getPath: l => l.path, getColor: l => l.colour.concat([230]), getWidth: 3.5,
      widthUnits: 'pixels', capRounded: true, pickable: true, autoHighlight: true, highlightColor: [0, 0, 0, 90]}),
    new deck.PathLayer({id: 'shortest', data: D.shortest ? [D.shortest] : [], getPath: r => r.path, getColor: [142, 36, 170],
      getWidth: 4, widthUnits: 'pixels', getDashArray: [3, 2], dashJustified: true, pickable: true,
      extensions: [new deck.PathStyleExtension({dash: true})]}),
    new deck.ScatterplotLayer({id: 'sites', data: D.sites, getPosition: s => s.position, getRadius: 4, radiusUnits: 'pixels',
      getFillColor: [255, 255, 255], stroked: true, getLineColor: [95, 99, 104], lineWidthMinPixels: 1.5, pickable: true}),
  ];
}
function topLayers(showRoutes) {
  const sel = D.routes.filter(r => r.route === D.selected);
  return [
    new deck.TextLayer({id: 'times', data: showRoutes ? D.routes : sel, getPosition: r => r.spot,
      getText: r => r.time, getSize: 13, fontWeight: 700, fontFamily: 'Source Sans Pro, Roboto, Arial, sans-serif', getColor: r => r.route === D.selected ? [255, 255, 255] : [60, 64, 67],
      background: true, getBackgroundColor: r => r.route === D.selected ? BLUE.concat([255]) : [255, 255, 255, 240],
      backgroundPadding: [7, 4], getTextAnchor: 'middle', getAlignmentBaseline: 'center'}),
    new deck.ScatterplotLayer({id: 'ends', data: D.ends, getPosition: e => e.position, getRadius: 13,
      radiusUnits: 'pixels', getFillColor: e => e.colour, stroked: true,
      getLineColor: [255, 255, 255], lineWidthMinPixels: 3}),
    new deck.ScatterplotLayer({id: 'focus', data: D.focus ? [D.focus] : [], getPosition: e => e.position, getRadius: 16,
      radiusUnits: 'pixels', filled: false, stroked: true, getLineColor: [26, 86, 196], lineWidthMinPixels: 4}),
    new deck.TextLayer({id: 'focus-tag', data: D.focus ? [D.focus] : [], getPosition: e => e.position, getText: e => e.tag,
      getPixelOffset: [0, -28], getSize: 13, fontWeight: 700, fontFamily: 'Source Sans Pro, Roboto, Arial, sans-serif',
      getColor: [255, 255, 255], background: true, getBackgroundColor: [26, 86, 196, 255], backgroundPadding: [6, 3]}),
    new deck.TextLayer({id: 'end-tags', data: D.ends, getPosition: e => e.position, getText: e => e.tag,
      getSize: 15, fontWeight: 800, fontFamily: 'Source Sans Pro, Roboto, Arial, sans-serif', getColor: [255, 255, 255], getTextAnchor: 'middle', getAlignmentBaseline: 'center'}),
  ];
}
let showTraffic = true, showRoutes = true, layers = staticLayers(true), labels = topLayers(true);
function dotLayer() {
  return new deck.ScatterplotLayer({id: 'traffic', data: showTraffic ? dots : [], getPosition: dotPosition, getRadius: 2.2,
    radiusUnits: 'pixels', getFillColor: [40, 44, 52, 210], updateTriggers: {getPosition: clock}});
}
const tooltip = ({object}) => object && (object.label || null);
const base = D.basemap.map((url, i) => new deck.TileLayer({id: 'base-' + i, data: url, minZoom: 0, maxZoom: 16,
  tileSize: 256, renderSubLayers: p => new deck.BitmapLayer(p, {data: null, image: p.data,
    bounds: [p.tile.boundingBox[0][0], p.tile.boundingBox[0][1], p.tile.boundingBox[1][0], p.tile.boundingBox[1][1]]})}));
const map = new deck.Deck({parent: document.getElementById('map'), initialViewState: D.view, controller: true,
  layers: base.concat(layers, [dotLayer()], labels), getTooltip: tooltip});
function frame(now) {
  if (last !== null && playing) clock += (now - last) / 1000 * Number(document.getElementById('rate').value);
  last = now;
  map.setProps({layers: base.concat(layers, [dotLayer()], labels)});
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
const play = document.getElementById('play');
play.innerHTML = playing ? '&#10073;&#10073; Pause traffic' : '&#9654; Play traffic';
play.onclick = () => { playing = !playing; play.innerHTML = playing ? '&#10073;&#10073; Pause traffic' : '&#9654; Play traffic'; };
document.getElementById('show-traffic').onchange = e => { showTraffic = e.target.checked; };
document.getElementById('show-routes').onchange = e => { showRoutes = e.target.checked; layers = staticLayers(showRoutes); labels = topLayers(showRoutes); };
</script></body></html>"""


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


def search_map(*args, height=560, **kwargs):
    """Step-by-step replay of a Part A search as a self-contained HTML page (for st.iframe)."""
    data = json.dumps(search_data(*args, **kwargs)).replace("</", "<\\/")
    return SEARCH_PAGE.replace("__HEIGHT__", str(height)).replace("__DATA__", data)


SEARCH_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<script src="https://unpkg.com/deck.gl@9.1.14/dist.min.js"></script>
<style>
 html,body{margin:0;height:100%;font-family:"Source Sans Pro",Roboto,Arial,sans-serif;font-size:13px;color:#31333f}
 #map{position:relative;height:__HEIGHT__px;border-radius:12px;overflow:hidden;background:#eef0f2}
 .panel{position:absolute;z-index:5;background:rgba(255,255,255,.95);border-radius:10px;padding:8px 11px;
        box-shadow:0 1px 4px rgba(0,0,0,.18);line-height:1.55}
 #controls{top:10px;left:10px;right:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 #status{bottom:22px;left:10px;right:10px;font-size:14px}
 #legend{top:62px;right:10px;max-width:250px}
 button{border:1px solid #c7cad1;background:#fff;border-radius:8px;padding:3px 10px;cursor:pointer;font:inherit}
 .dot{display:inline-block;width:11px;height:11px;border-radius:6px;vertical-align:middle;margin-right:4px}
 .credit{position:absolute;right:6px;bottom:3px;z-index:5;font-size:10px;color:#555;background:rgba(255,255,255,.75);padding:0 4px}
</style></head><body>
<div id="map">
 <div id="controls" class="panel">
  <button id="play">&#9654; Play search</button><button id="back">&#9664; Step</button><button id="next">Step &#9654;</button>
  <button id="restart">&#8634; Restart</button>
  <input id="step" type="range" min="0" value="0" style="flex:1;min-width:120px">
  <label>Speed <select id="speed"><option value="1">1</option><option value="3">3</option><option value="8">8</option>
   <option value="25">25</option><option value="80">80</option></select> steps/s</label>
 </div>
 <div id="legend" class="panel">
  <span class="dot" style="background:#ff8f00"></span>expanded (number = order)<br>
  <span class="dot" style="border:3px solid #6a1b9a;width:7px;height:7px"></span>expanding now<br>
  <span class="dot" style="background:#ffcc80;border-radius:2px;height:4px"></span>roads it looked at<br>
  <span class="dot" style="background:#1a73e8;border-radius:2px;height:5px"></span>path it returns
 </div>
 <div id="status" class="panel"></div>
 <div class="credit">Basemap &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors</div>
</div>
<script id="tbrgs-data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('tbrgs-data').textContent);
const FONT = 'Source Sans Pro, Roboto, Arial, sans-serif';
const where = {}; D.sites.forEach(s => { where[s.site] = s.position; });
const road = {}; D.roads.forEach(r => { road[r.a + ',' + r.b] = r.path; road[r.b + ',' + r.a] = r.path; });
const N = D.steps.length, last = N + 1;                 // step N + 1 = the returned path
const slider = document.getElementById('step'); slider.max = last;
const name = s => s + ' · ' + (D.names[s] || '').replace(/_/g, ' ').toLowerCase().replace(/\\b\\w/g, c => c.toUpperCase());
const base = D.basemap.map((url, i) => new deck.TileLayer({id: 'base-' + i, data: url, minZoom: 0, maxZoom: 16, tileSize: 256,
  renderSubLayers: p => new deck.BitmapLayer(p, {data: null, image: p.data,
    bounds: [p.tile.boundingBox[0][0], p.tile.boundingBox[0][1], p.tile.boundingBox[1][0], p.tile.boundingBox[1][1]]})}));
function layers(k) {
  const done = D.steps.slice(0, Math.min(k, N)), order = {}, looked = [];
  done.forEach((s, i) => { if (!(s.site in order)) order[s.site] = i + 1;
                           s.children.forEach(c => road[s.site + ',' + c] && looked.push({path: road[s.site + ',' + c]})); });
  const now = k >= 1 && k <= N ? D.steps[k - 1] : null;
  const expanded = Object.keys(order).map(s => ({position: where[s], n: String(order[s]), label: name(s)}));
  return base.concat([
    new deck.PathLayer({id: 'roads', data: D.roads, getPath: r => r.path, getColor: [120, 126, 134, 150], getWidth: 2.5,
      widthUnits: 'pixels', pickable: true}),
    new deck.PathLayer({id: 'looked', data: looked, getPath: r => r.path, getColor: [255, 167, 38, 200], getWidth: 5,
      widthUnits: 'pixels', capRounded: true}),
    new deck.PathLayer({id: 'path', data: k >= last && D.pathLine.length ? [{path: D.pathLine}] : [], getPath: r => r.path,
      getColor: [26, 115, 232], getWidth: 8, widthUnits: 'pixels', capRounded: true, jointRounded: true}),
    new deck.ScatterplotLayer({id: 'sites', data: D.sites, getPosition: s => s.position, getRadius: 5, radiusUnits: 'pixels',
      getFillColor: [255, 255, 255], stroked: true, getLineColor: [95, 99, 104], lineWidthMinPixels: 1.5, pickable: true}),
    new deck.ScatterplotLayer({id: 'expanded', data: expanded, getPosition: e => e.position, getRadius: 10,
      radiusUnits: 'pixels', getFillColor: [255, 143, 0], stroked: true, getLineColor: [255, 255, 255], lineWidthMinPixels: 1.5,
      pickable: true}),
    new deck.TextLayer({id: 'order', data: expanded, getPosition: e => e.position, getText: e => e.n, getSize: 11,
      fontWeight: 700, fontFamily: FONT, getColor: [255, 255, 255], getTextAnchor: 'middle', getAlignmentBaseline: 'center'}),
    new deck.ScatterplotLayer({id: 'now', data: now ? [{position: where[now.site]}] : [], getPosition: e => e.position,
      getRadius: 17, radiusUnits: 'pixels', filled: false, stroked: true, getLineColor: [106, 27, 154], lineWidthMinPixels: 4}),
    new deck.ScatterplotLayer({id: 'ends', data: D.ends, getPosition: e => e.position, getRadius: 13, radiusUnits: 'pixels',
      getFillColor: e => e.colour, stroked: true, getLineColor: [255, 255, 255], lineWidthMinPixels: 3}),
    new deck.TextLayer({id: 'end-tags', data: D.ends, getPosition: e => e.position, getText: e => e.tag, getSize: 15,
      fontWeight: 800, fontFamily: FONT, getColor: [255, 255, 255], getTextAnchor: 'middle', getAlignmentBaseline: 'center'}),
  ]);
}
function status(k) {
  if (k === 0) return '<b>' + D.algorithm + '</b> starts at A. Press Play, or step through it, to watch which intersections it ' +
    'expands (looks at the roads leaving them) and in what order. It only knows road lengths, no traffic.';
  if (k <= N) { const s = D.steps[k - 1];
    return 'Step <b>' + k + '</b> of ' + N + ': expanding <b>' + name(s.site) + '</b>, looking at ' + s.children.length +
      ' road' + (s.children.length === 1 ? '' : 's') + ' to ' + s.children.join(', '); }
  if (!D.path.length) return 'No path found.';
  return '<b>Path found</b> after ' + N + ' expansions' + (D.truncated ? ' (replay shows the first ' + N + ')' : '') + ' and ' +
    D.created + ' search nodes: ' + D.path.join(' &rarr; ') + ' &middot; <b>' + D.distance.toFixed(2) + ' km</b>';
}
const map = new deck.Deck({parent: document.getElementById('map'), initialViewState: D.view, controller: true,
  layers: layers(0), getTooltip: ({object}) => object && (object.label || null)});
let k = 0, timer = null;
function show(step) {
  k = Math.max(0, Math.min(last, step)); slider.value = k;
  map.setProps({layers: layers(k)}); document.getElementById('status').innerHTML = status(k);
  if (k >= last) stop();
}
function stop() { clearInterval(timer); timer = null; document.getElementById('play').innerHTML = '&#9654; Play search'; }
function play() {
  if (timer) return stop();
  if (k >= last) show(0);
  document.getElementById('play').innerHTML = '&#10073;&#10073; Pause';
  timer = setInterval(() => show(k + 1), 1000 / Number(document.getElementById('speed').value));
}
const speed = document.getElementById('speed');
speed.value = String([1, 3, 8, 25, 80].find(v => N / v <= 20) || 80);      // a replay of about 20 s or less
speed.onchange = () => { if (timer) { stop(); play(); } };
document.getElementById('play').onclick = play;
document.getElementById('next').onclick = () => { stop(); show(k + 1); };
document.getElementById('back').onclick = () => { stop(); show(k - 1); };
document.getElementById('restart').onclick = () => { stop(); show(0); };
slider.oninput = () => { stop(); show(Number(slider.value)); };
show(0);
</script></body></html>"""
