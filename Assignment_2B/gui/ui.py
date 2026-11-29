"""The TBRGS app: three tabs anyone can use.

1. Fastest route: the traffic predicted for a chosen day and time, live on a map; pick A and B for the fastest route.
2. Shortest-path search: an Assignment A search method on road length alone (no traffic), animated step by step.
3. Model accuracy: how close each model's predictions came to the traffic that was really counted.

Everything technical (prediction model, number of routes, search method used for routing, travel-time settings)
sits in a collapsed Settings box; defaults come from config.json and replay.json.
"""
import hashlib
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import traffic_map
from services import data_service as ds, metrics_service as metrics, model_service as models, routing_service as routing

TIMES = [f"{h:02}:{m:02}" for h in range(24) for m in range(0, 60, 15)]
# The map stays loaded between clicks and animates changes (gui/map_component/index.html, a Streamlit component)
MAP = components.declare_component("tbrgs_map", path=str(Path(__file__).resolve().parent / "map_component"))
EXPECTED_ERRORS = (ValueError, KeyError, OSError, ImportError)
METHOD_HELP = {
    "AS": "Looks at the closest-looking roads first, using the straight-line distance to B as a guide. "
          "Always finds the shortest path, and quickly.",
    "CUS1": "Uniform-cost search: always continues from the place closest to A, like ripples in water. Always finds "
            "the shortest path, but looks at much more of the map.",
    "GBFS": "Greedy best-first: always heads for whatever looks closest to B. Very quick, but the path is not always "
            "the shortest.",
    "BFS": "Breadth-first: tries all paths with 1 road, then 2 roads, and so on. Finds the path with the fewest "
           "roads, which is not always the shortest.",
    "DFS": "Depth-first: follows one road after another as far as it can before backing up. Finds a path, often "
           "a long one.",
    "CUS2": "IDA*: like A*, but counts roads instead of kilometres, and repeats with a larger limit until it "
            "reaches B. Finds the path with the fewest roads.",
}
CSS = """<style>
.block-container{padding-top:1.6rem;max-width:1500px}
[data-testid=stMetricValue]{font-size:1.7rem}
.card{background:#f6f8fb;border:1px solid #e3e8ef;border-radius:12px;padding:14px 16px;margin-bottom:10px}
.big{font-size:2.1rem;font-weight:700;line-height:1.1}
.muted{color:#5f6368;font-size:0.92rem}
</style>"""


def pretty(name):
    """'WARRIGAL_RD/TOORAK_RD' -> 'Warrigal Rd / Toorak Rd'."""
    return " / ".join(part.replace("_", " ").title() for part in str(name).split("/")) if name else ""


def labeller(sites):
    names = dict(zip(sites.site_id, sites["name"]))
    return lambda s: f"{pretty(names[s])} ({s})" if names.get(s) else str(s)


def speed_word(kmh, limit):
    return "🟢 free-flowing" if kmh >= 0.9 * limit else "🟠 busy" if kmh >= 0.75 * limit else "🔴 slow"


def method_name(code):
    return routing.ALGORITHMS[code][0]


def show_map(data, key, origin=None, destination=None, height=600):
    """Send the map data to the (persistent) map component. `fit` changes only with the trip, so the map flies
    to a new trip but keeps the view while other settings change; `version` lets it skip unchanged data."""
    data["fit"] = f"{origin}>{destination}"
    data["version"] = hashlib.md5(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
    MAP(data=data, key=key, height=height, default=None)


# ---------------------------------------------------------------- settings and data
def settings(cfg, dataset):
    """The collapsed Settings box; returns the chosen values. Defaults from the configuration files."""
    runs = list(models.model_choices(dataset))
    preferred = cfg.get(f"model_{dataset}", cfg.get("model"))
    codes = list(routing.ALGORITHMS)
    with st.expander("⚙️ Settings"):
        a, b, c = st.columns(3)
        model = a.selectbox("Prediction model", runs, key="model", format_func=metrics.label,
                            index=runs.index(preferred) if preferred in runs else len(runs) - 1,
                            help="The model that predicts the traffic. STAEformer was the most accurate in testing.")
        k = b.slider("Route options to show", 1, 5, int(cfg["k_routes"]), key="k")
        method = c.selectbox("Search method for the route", codes, key="route_method", format_func=method_name,
                             index=codes.index(cfg.get("search_algorithm", "AS")),
                             help="Any Assignment A method; A* and uniform-cost always return the fastest route.")
        a, b, c = st.columns(3)
        speed = float(a.number_input("Speed limit (km/h)", 10, 130, int(cfg["speed_limit_kmh"]), step=5, key="speed"))
        delay = float(b.number_input("Delay at each intersection (s)", 0, 300, int(cfg["intersection_delay_s"]), step=5,
                                     key="delay"))
        sides = list(routing.FLOW_SITES)
        flow_site = c.selectbox("Traffic that sets a road's speed", sides, key="flow_site",
                                index=sides.index(cfg.get("edge_flow", "end")),
                                format_func=lambda s: routing.FLOW_SITES[s][0],
                                help="A road A→B is slowed by the predicted traffic at its end B (the assignment "
                                     "brief), at its start A (the conversion guide), or the average of both.")
        per_approach = st.checkbox("Count traffic per road into an intersection (not the whole intersection)",
                                   bool(cfg.get("flow_per_approach", True)), key="per_approach",
                                   help="An intersection's count covers all roads into it; the speed formula is for "
                                        "one road, so the count is divided by the number of roads.")
        values = dict(model=model, k=k, method=method, speed=speed, delay=delay, flow_site=flow_site,
                      per_approach=per_approach)
        if st.button("Save these settings as defaults", help="Writes gui/config.json and gui/replay.json"):
            save_defaults(dataset, values, st.session_state.get("day"), st.session_state.get("clock"))
            st.success("Saved.")
    return values


def save_defaults(dataset, values, day, clock):
    """Write the current choices to config.json / replay.json (the configuration files for the defaults)."""
    main, replay = ds.GUI / "config.json", ds.GUI / "replay.json"
    a, b = json.loads(main.read_text()), json.loads(replay.read_text())
    a.update({"k_routes": int(values["k"]), "search_algorithm": values["method"], "speed_limit_kmh": values["speed"],
              "intersection_delay_s": values["delay"], "edge_flow": values["flow_site"],
              "flow_per_approach": values["per_approach"]})
    b.update({f"model_{dataset}": values["model"]})
    if clock:
        b["time"] = clock
    if day:
        b[f"date_{dataset}"] = str(day)
    main.write_text(json.dumps(a, indent=2) + "\n")
    replay.write_text(json.dumps(b, indent=2) + "\n")


def forecast(dataset, model, when, cfg):
    """The model's prediction for one time, kept for the session (the map updates without re-running the model)."""
    key = ("forecast", dataset, model, str(when))
    if key not in st.session_state:
        st.session_state[key] = models.forecast(dataset, model, when, cfg)
    return st.session_state[key]


def traffic_links(graph, sites, prediction, values, horizon=15):
    """Road -> what the map draws (path, predicted vehicles/h and speed, time), plus costs and table rows."""
    approaches = ds.approaches() if values["per_approach"] else None
    costs, details, traffic = routing.link_costs(graph, prediction, horizon, approaches, values["speed"],
                                                 values["delay"], values["flow_site"])
    label = labeller(sites)
    pos = sites.set_index("site_id")[["lon", "lat"]]
    links = {e: {"path": graph[e][1] or pos.loc[list(e)].values.tolist(), "kmh": traffic[e][1],
                 "veh_h": 4 * traffic[e][0], "km": graph[e][0], "minutes": costs[e] / 60,
                 "label": f"{label(e[0])} → {label(e[1])}\n{4 * traffic[e][0]:.0f} cars/h → {traffic[e][1]:.0f} km/h"
                          f" · {graph[e][0]:.2f} km in {costs[e] / 60:.1f} min"}
             for e in graph}
    return costs, details, links


# ---------------------------------------------------------------- tab 1: fastest route
def fastest_tab(cfg, dataset, sites, days, graph):
    ids = list(sites.site_id)
    label = labeller(sites)
    test_days = ds.held_out(dataset, days)
    preferred = pd.Timestamp(cfg.get(f"date_{dataset}", test_days[0])).date()
    def swap():
        st.session_state["from"], st.session_state["to"] = st.session_state.get("to"), st.session_state.get("from")
    c1, c2, c3, c4, c5 = st.columns([1.25, 1.7, 2.2, 0.32, 2.2], vertical_alignment="bottom")
    day = c1.selectbox("Day", test_days, key="day", format_func=lambda d: f"{d:%a %d %b %Y}",
                       index=test_days.index(preferred) if preferred in test_days else 0,
                       help="Days the models never saw in training, so the prediction can be checked against "
                            "the recorded traffic.")
    clock = c2.select_slider("Time", TIMES, value=cfg["time"], key="clock")
    origin = c3.selectbox("From (A)", ids, index=None, key="from", placeholder="Choose where you start",
                          format_func=label)
    c4.button("⇄", key="swap", on_click=swap, help="Swap A and B")
    destination = c5.selectbox("To (B)", ids, index=None, key="to", placeholder="Choose where you are going",
                               format_func=label)
    values = settings(cfg, dataset)
    when = pd.Timestamp(f"{day} {clock}")
    reason = models.availability(dataset, values["model"], cfg) or ("" if graph else "The road network is unavailable.")
    if reason:
        st.warning(f"No prediction for this choice. {reason}")
        show_map(traffic_map.map_data(sites, origin, destination, kind="fastest"), "fastest_map", origin, destination)
        return
    try:
        prediction = forecast(dataset, values["model"], when, cfg)
        costs, details, links = traffic_links(graph, sites, prediction, values)
    except EXPECTED_ERRORS as exc:
        st.warning(str(exc))
        return
    routes, shortest = [], None
    if origin is not None and destination is not None and origin != destination:
        positions = {int(r.site_id): (float(r.lat), float(r.lon)) for r in sites.itertuples()}
        approaches = ds.approaches() if values["per_approach"] else None
        routes = routing.routes(graph, prediction, origin, destination, values["k"], approaches=approaches,
                                algorithm=values["method"], positions=positions, speed_limit=values["speed"],
                                delay=values["delay"], flow_site=values["flow_site"])
        path = routing.shortest_distance(graph, origin, destination, "AS", positions)
        shortest = routing.describe(graph, path, costs, details, values["speed"], values["delay"]) if path else None

    left, right = st.columns([2.55, 1], gap="medium")
    picked, back = 0, None
    with right:
        if origin is None or destination is None:
            st.markdown(f"#### Traffic at {clock}")
            st.markdown(f"<div class='muted'>{day:%A %d %B %Y} · predicted by {metrics.label(values['model'])}</div>",
                        unsafe_allow_html=True)
            st.markdown("The map shows the traffic our model predicts for this time. **Moving dots are cars**, "
                        "each road shows both directions, and the colour is how fast traffic can go: "
                        "🟢 free-flowing, 🟠 busy, 🔴 slow.\n\n**Choose A and B above** to get the fastest route.")
            busiest = sorted(links.values(), key=lambda v: v["kmh"])[:5]
            st.markdown("**Slowest roads right now**\n" + "\n".join(
                f"- {v['label'].splitlines()[0]}: {v['kmh']:.0f} km/h" for v in busiest))
        elif origin == destination:
            st.info("A and B are the same place: no travel needed.")
        elif not routes:
            st.info("There is no road route from A to B in this direction.")
        else:
            picked, back = route_card(routes, shortest, when, values,
                                      lambda path: way_back(graph, prediction, costs, details, path, values))
    with left:
        # only the chosen route is drawn: its roads light up in both directions, everything else dims, and two
        # numbers give the time A -> B and back B -> A, each beside its own lane
        lines = [dict(coords=r["geometry"] or sites.set_index("site_id").loc[list(r["site_ids"]), ["lon", "lat"]]
                      .values.tolist(), minutes=r["travel_time_seconds"] / 60, km=r["distance_km"]) for r in routes[picked:picked + 1]]
        data = traffic_map.map_data(sites, origin, destination, lines, 0, links, speed_limit=values["speed"],
                                    site_flows=prediction.snapshot(15), kind="fastest")
        if routes:
            path = routes[picked]["site_ids"]
            data["highlight"] = [f"{a},{b}" for x, y in zip(path, path[1:]) for a, b in ((x, y), (y, x))]
            data["routeKey"] = f"{origin}>{destination}:{picked}:{'-'.join(map(str, path))}"
            data["labels"] = traffic_map.direction_labels(
                lines[0]["coords"], f"A → B · {routes[picked]['travel_time_seconds'] / 60:.1f} min",
                f"B → A · {back['travel_time_seconds'] / 60:.1f} min" if back else "B → A · no road back")
        show_map(data, "fastest_map", origin, destination)
    if routes:
        row = routes[picked]
        with st.expander(f"Turn-by-turn directions for route {picked + 1}"):
            st.markdown("\n".join(
                f"{i}. {label(e['From'])} → **{label(e['To'])}**: {e['Road km']:.2f} km, {e['Seconds'] / 60:.1f} min, "
                f"{speed_word(e['Speed (km/h)'], values['speed'])} ({e['Speed (km/h)']:.0f} km/h)"
                for i, e in enumerate(row["edge_details"], 1)))
        with st.expander("How is the travel time worked out?"):
            st.markdown(
                f"1. **Predict:** {metrics.label(values['model'])} predicts how many cars will pass each intersection "
                f"in the 15 minutes after {clock}.\n"
                "2. **Speed:** more cars on a road means a lower speed (the flow-speed curve of the conversion guide), "
                f"never above {values['speed']:.0f} km/h.\n"
                f"3. **Time:** road length ÷ speed, plus {values['delay']:.0f} s at each intersection.\n"
                f"4. **Search:** {method_name(values['method'])} (from Assignment A) finds the route with the smallest "
                "total time; the next-best routes are found with Yen's method.")
            st.dataframe(pd.DataFrame(row["edge_details"]), hide_index=True)


def way_back(graph, prediction, costs, details, path, values):
    """The trip back from B to A: along the same roads when every one of them runs both ways (the map lights both
    directions of the route), otherwise the fastest way back. None when there is no road back."""
    back = tuple(reversed(path))
    if all(e in graph for e in zip(back, back[1:])):
        return routing.describe(graph, back, costs, details, values["speed"], values["delay"]) | {"same_roads": True}
    approaches = ds.approaches() if values["per_approach"] else None
    fastest = routing.routes(graph, prediction, path[-1], path[0], 1, approaches=approaches, algorithm=values["method"],
                             speed_limit=values["speed"], delay=values["delay"], flow_site=values["flow_site"])
    return fastest[0] | {"same_roads": False} if fastest else None


def route_card(routes, shortest, when, values, back_of):
    """The result next to the map: time there and back, arrival, distance, route options.
    Returns the chosen route and the trip back."""
    best = routes[0]
    def option(i):
        r = routes[i]
        extra = "fastest" if i == 0 else f"+{(r['travel_time_seconds'] - best['travel_time_seconds']) / 60:.1f} min"
        return f"{r['travel_time_seconds'] / 60:.1f} min · {r['distance_km']:.1f} km · {extra}"
    picked = st.radio("Route options", list(range(len(routes))), format_func=option, key="route_choice") \
        if len(routes) > 1 else 0
    row = routes[picked]
    back = back_of(row["site_ids"])
    minutes = row["travel_time_seconds"] / 60
    arrive = when + pd.Timedelta(seconds=row["travel_time_seconds"])
    back_text = (f"B → A: {back['travel_time_seconds'] / 60:.1f} min" + ("" if back["same_roads"] else " (other roads)")
                 if back else "B → A: no road back")
    st.markdown(f"<div class='card'><div class='muted'>{'Fastest route' if picked == 0 else f'Route {picked + 1}'}"
                f" · A → B</div><div class='big'>{minutes:.1f} min</div><div class='muted'>{row['distance_km']:.2f} km · "
                f"leave {when:%H:%M}, arrive about {arrive:%H:%M}<br>{back_text}</div></div>", unsafe_allow_html=True)
    delay = (row["travel_time_seconds"] - row["free_flow_seconds"]) / 60
    st.caption(f"Traffic adds {delay:.1f} min compared with empty roads.")
    if picked == 0 and shortest and tuple(shortest["site_ids"]) != tuple(best["site_ids"]):
        st.success(f"Avoids traffic: the shortest road path ({shortest['distance_km']:.2f} km) would take "
                   f"{shortest['travel_time_seconds'] / 60:.1f} min right now, "
                   f"{(shortest['travel_time_seconds'] - best['travel_time_seconds']) / 60:.1f} min longer.")
    return picked, back


# ---------------------------------------------------------------- tab 2: shortest-path search
def search_tab(cfg, sites, graph):
    ids = list(sites.site_id)
    label = labeller(sites)
    codes = list(routing.ALGORITHMS)
    st.markdown("Pick two places and a search method from Assignment A, and watch how it finds the **shortest path "
                "by distance**. There is **no traffic** here: the search only knows the roads and how long they are.")
    c1, c2, c3 = st.columns([2.2, 2.2, 2])
    origin = c1.selectbox("From (A)", ids, index=None, key="search_from", placeholder="Choose a start", format_func=label)
    destination = c2.selectbox("To (B)", ids, index=None, key="search_to", placeholder="Choose a destination",
                               format_func=label)
    method = c3.selectbox("Search method", codes, key="search_method", format_func=method_name,
                          index=codes.index(cfg.get("search_algorithm", "AS")))
    st.caption(METHOD_HELP[method])
    if graph is None:
        st.warning("The road network is unavailable.")
        return
    left, right = st.columns([2.55, 1], gap="medium")
    if origin is None or destination is None or origin == destination:
        with left:
            show_map(traffic_map.map_data(sites, origin, destination, kind="search-start"), "search_map", origin, destination)
        with right:
            st.info("A and B are the same place." if origin is not None and origin == destination else
                    "Choose **A** and **B** above, and the search starts by itself.")
        return
    positions = {int(r.site_id): (float(r.lat), float(r.lon)) for r in sites.itertuples()}
    trace = routing.search_trace(graph, origin, destination, method, positions)
    with left:
        show_map(traffic_map.search_data(sites, graph, trace, origin, destination), "search_map", origin, destination)
    with right:
        if trace["path"]:
            st.markdown(f"<div class='card'><div class='muted'>{method_name(method)} found</div>"
                        f"<div class='big'>{trace['distance_km']:.2f} km</div><div class='muted'>"
                        f"{len(trace['path']) - 1} roads · explored {len(trace['expanded'])} intersections</div></div>",
                        unsafe_allow_html=True)
            st.markdown("**Path:** " + " → ".join(str(s) for s in trace["path"]))
        else:
            st.info("No path from A to B.")
        st.caption("The replay starts by itself: orange numbers are the order in which the search explored the "
                   "intersections, and the blue line is the path it returns. Use the controls on the map to pause, "
                   "scrub back and forth or change the speed.")
    with st.expander("Compare all six methods on this trip"):
        rows = []
        for code in codes:
            t = trace if code == method else routing.search_trace(graph, origin, destination, code, positions)
            rows.append({"Method": method_name(code), "Path length (km)": round(t["distance_km"], 2) if t["path"] else None,
                         "Roads": len(t["path"]) - 1 if t["path"] else None,
                         "Intersections explored": len(t["expanded"]), "Search steps (nodes created)": t["created"],
                         "Time (ms)": round(t["ms"], 2),
                         "Path found (SCATS sites)": " → ".join(map(str, t["path"])) if t["path"] else "none"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("A* and uniform-cost search always find the shortest path; A* explores far less because the "
                   "straight-line distance to B guides it. Breadth-first and IDA* find the path with the fewest roads. "
                   "These are tree searches, so an intersection can be explored more than once.")


# ---------------------------------------------------------------- tab 3: model accuracy
def accuracy_tab(cfg, dataset):
    st.markdown("How close are the predictions? Each model predicted the traffic at all 40 intersections on days it "
                "never saw in training, and the prediction is compared with what was really counted. The numbers are "
                "the **average error in cars per 15 minutes** at an intersection: **lower is better**.")
    if dataset == ds.MERGED:
        key = st.radio("Test days", list(metrics.TEST_PERIODS), format_func=metrics.TEST_PERIODS.get, horizontal=True,
                       key="test_period")
        main = metrics.MAIN_MERGED
        alone = {"test_oct2006": metrics.MAIN_2006, "test_2025_2026": metrics.MAIN}.get(key, ())
    else:
        key = ds.TEST_KEYS[dataset]
        main, alone = (metrics.MAIN if dataset == ds.RESEARCH else metrics.MAIN_2006), ()
    docs = metrics.records(dataset, key=key)
    runs = [r for r in main if r in docs]
    if not runs:
        st.info("No recorded test results for these models.")
        return
    table = metrics.scores(docs, runs, "MAE", key)
    wide = table.pivot(index="Model", columns="Horizon (min)", values="MAE")
    wide.columns = [f"{c} min ahead" for c in wide.columns]
    wide["Average"] = wide.mean(axis=1)
    wide = wide.sort_values("Average", kind="stable").round(2)
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        chart = (alt.Chart(wide.reset_index()).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Average:Q", title="Average error (cars per 15 min, lower is better)"),
            y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Model:N", legend=None), tooltip=["Model", alt.Tooltip("Average:Q", format=".2f")])
            .properties(height=60 * len(wide) + 40))
        st.altair_chart(chart, width="stretch")
    with right:
        best = wide.index[0]
        st.markdown(f"**{best}** is the most accurate on these days: on average its prediction is off by "
                    f"**{wide.loc[best, 'Average']:.1f} cars** per 15 minutes at an intersection.")
        st.caption("Predictions further ahead are harder: the error grows from 15 to 60 minutes ahead.")
    st.dataframe(wide, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in wide.columns})
    others = [r for r in alone if r in docs]
    if others:
        with st.expander("Compared with the same models trained on one period only"):
            other = metrics.scores(docs, others, "MAE", key).groupby("Model")["MAE"].mean().round(2)
            st.dataframe(other.rename("Average error").to_frame())
            st.caption("Training on October 2006 and 2014-2026 together beats training on one period alone.")


# ---------------------------------------------------------------- the app
def render():
    st.set_page_config(page_title="TBRGS · traffic and routes", page_icon="🚦", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("## 🚦 TBRGS · traffic and routes in Boroondara, Melbourne")
    try:
        cfg = ds.config()
        dataset = cfg["dataset"]
        sites, days = ds.catalog(dataset)
    except EXPECTED_ERRORS as exc:
        st.error(f"The data could not be loaded: {exc}")
        return
    try:
        graph = routing.road_graph(cfg, sites)
    except EXPECTED_ERRORS:
        graph = None
    fastest, search, accuracy = st.tabs(["🚗 Fastest route", "🔍 Shortest-path search", "📊 Model accuracy"])
    with fastest:
        fastest_tab(cfg, dataset, sites, days, graph)
    with search:
        search_tab(cfg, sites, graph)
    with accuracy:
        accuracy_tab(cfg, dataset)
