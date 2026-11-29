"""Three Streamlit views over the same replay services."""
import json

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from services import data_service as ds, metrics_service as metrics, model_service as models, routing_service as routing

PAGES = ("Route Guidance", "Traffic Forecast", "Model Evaluation")
TIMES = [f"{h:02}:{m:02}" for h in range(24) for m in range(0, 60, 15)]
UNITS = "vehicles/15 min/site"
DATASET_LABELS = {"merged": "October 2006 + 2014–2026 (one dataset)",
                  "assignment_2006": "October 2006 only", "research_2014_2026": "2014–2026 only"}
EXPECTED_ERRORS = (ValueError, KeyError, OSError, ImportError)


def time_controls(days, dataset, cfg):
    eligible = ds.held_out(dataset, days)       # held-out test days only
    if not eligible:
        raise ds.Unavailable("No held-out dates available.")
    preferred = pd.Timestamp(cfg.get(f"date_{dataset}", eligible[0])).date()
    day = st.sidebar.selectbox("Date (held-out test days)", eligible, key=f"day_{dataset}",
                               index=eligible.index(preferred) if preferred in eligible else 0,
                               format_func=lambda x: f"{x:%a %d %b %Y}")
    def preset():
        choice = st.session_state.preset
        if choice in cfg["presets"]:
            st.session_state.clock = cfg["presets"][choice]
    st.sidebar.segmented_control("Quick time", list(cfg["presets"]), key="preset", on_change=preset)
    clock = st.sidebar.select_slider("Time of day", TIMES, value=cfg["time"], key="clock")
    st.sidebar.caption("Australia/Melbourne (dataset local time) · 15-minute slots")
    return pd.Timestamp(f"{day} {clock}")


def replay_controls(dataset, cfg, days):
    when = time_controls(days, dataset, cfg)
    advanced = st.sidebar.checkbox("More models", help="Also other architectures and the individual seeds")
    runs = models.model_choices(dataset, advanced)
    preferred = [cfg.get(f"model_{dataset}"), cfg["model"]]
    default = next((r for r in [*preferred, *runs] if r in runs and not models.availability(dataset, r, cfg)), runs[0])
    run = st.sidebar.selectbox("Prediction model", runs, index=runs.index(default), format_func=metrics.label,
                               key=f"model_{dataset}")
    return when, run, runs


def action(name, signature, reason, compute, *, button_area=None):
    """Only an explicit submit runs inference. Re-rendering a site/horizon uses the submitted result."""
    state = f"submitted_{name}"
    previous = st.session_state.get(state)
    if reason or (previous is not None and previous[0] != signature):
        st.session_state.pop(state, None)
    controls = st.sidebar if button_area is None else button_area
    clicked = controls.button(name, disabled=bool(reason), type="primary")
    if reason:
        st.warning(reason)
    if clicked and not reason:
        st.session_state.pop(state, None)
        try:
            with st.spinner(name + "…"):
                st.session_state[state] = signature, compute()
        except EXPECTED_ERRORS as exc:
            st.warning(str(exc))
    submitted = st.session_state.get(state)
    return submitted[1] if submitted is not None else None


def interval_text(bounds):
    a, b = bounds
    return f"{a:%Y-%m-%d %H:%M} – {b:%H:%M}"


def site_label(sites):
    """'2000 · WARRIGAL_RD/TOORAK_RD' for site selectors (number only if the name is unknown)."""
    names = dict(zip(sites.site_id, sites["name"]))
    return lambda s: f"{s} · {names[s]}" if names.get(s) else str(s)


def travel_settings(cfg):
    """Parameter settings for the travel-time model; defaults from config.json."""
    with st.sidebar.expander("Travel-time settings"):
        speed = st.number_input("Speed limit (km/h)", 10, 130, int(cfg["speed_limit_kmh"]), step=5, key="speed_limit")
        delay = st.number_input("Delay per intersection (s)", 0, 300, int(cfg["intersection_delay_s"]), step=5,
                                key="intersection_delay")
        codes = list(routing.FLOW_SITES)
        flow_site = st.radio("Flow that sets the time of road A→B", codes, key="edge_flow",
                             index=codes.index(cfg.get("edge_flow", "end")),
                             format_func=lambda c: routing.FLOW_SITES[c][0],
                             help="The assignment brief uses the predicted flow at the end site B, the travel-time "
                                  "conversion guide the flow at the start site A; or use the average of both.")
        per_approach = st.checkbox("Use flow per approach", bool(cfg.get("flow_per_approach", True)),
                                   key="per_approach", help="Divide a site's predicted total by its number of "
                                   "approaches (roads into it): the flow-speed curve describes one road.")
        basemap = st.checkbox("Street map background", bool(cfg.get("street_map", True)), key="street_map")
    return float(speed), float(delay), flow_site, per_approach, basemap


def save_defaults(values):
    """Write the current choices to config.json / replay.json (the configuration file for the defaults)."""
    main, replay = ds.GUI / "config.json", ds.GUI / "replay.json"
    a, b = json.loads(main.read_text()), json.loads(replay.read_text())
    a.update({k: v for k, v in values.items() if k in ("default_origin", "default_destination", "k_routes",
              "speed_limit_kmh", "intersection_delay_s", "edge_flow", "flow_per_approach", "search_algorithm",
              "street_map")})
    b.update({k: v for k, v in values.items() if k in ("dataset", "time") or k.startswith("model_")})
    main.write_text(json.dumps(a, indent=2) + "\n")
    replay.write_text(json.dumps(b, indent=2) + "\n")


def predicted_speeds(forecast, per_approach, speed_limit):
    """Site -> (speed km/h on a road into it, flow veh/h used) for the departure slot, as the router computes it."""
    approaches = ds.approaches() if per_approach else {}
    out = {}
    for site, flow in forecast.snapshot(15).items():
        hourly = 4 * float(flow) / approaches.get(site, 1)
        out[site] = (routing.flow_to_speed(hourly, speed_limit), hourly)
    return out


def road_page(cfg, dataset, sites, days, build_deck):
    ids = list(sites.site_id)
    label = site_label(sites)
    def swap():
        st.session_state.start_site, st.session_state.end_site = st.session_state.end_site, st.session_state.start_site
    for key, default in [("start_site", cfg["default_origin"]), ("end_site", cfg["default_destination"])]:
        if st.session_state.get(key) not in ids:
            st.session_state[key] = default if default in ids else ids[0]
    st.sidebar.subheader("Trip")
    o = st.sidebar.selectbox("Origin (SCATS site)", ids, key="start_site", format_func=label)
    d = st.sidebar.selectbox("Destination (SCATS site)", ids, key="end_site", format_func=label)
    st.sidebar.button("Swap origin and destination", on_click=swap)
    st.sidebar.subheader("Departure and prediction")
    when, model, runs = replay_controls(dataset, cfg, days)
    st.sidebar.subheader("Route search")
    codes = list(routing.ALGORITHMS)
    algorithm = st.sidebar.selectbox("Search algorithm (Part A)", codes, key="algorithm",
                                     index=codes.index(cfg.get("search_algorithm", "AS")),
                                     format_func=lambda c: f"{routing.ALGORITHMS[c][0]} ({c})")
    k = st.sidebar.slider("Number of routes", 1, 5, cfg["k_routes"])
    compare = st.sidebar.multiselect("Also compare models", [r for r in runs if r != model], format_func=metrics.label)
    speed, delay, flow_site, per_approach, basemap = travel_settings(cfg)
    if st.sidebar.button("Save these settings as defaults", help="Writes gui/config.json and gui/replay.json"):
        save_defaults({"default_origin": int(o), "default_destination": int(d), "k_routes": int(k),
                       "speed_limit_kmh": speed, "intersection_delay_s": delay, "edge_flow": flow_site,
                       "flow_per_approach": per_approach,
                       "search_algorithm": algorithm, "street_map": basemap, "dataset": dataset,
                       "time": f"{when:%H:%M}", f"model_{dataset}": model})
        st.sidebar.success("Saved to config.json and replay.json")

    st.markdown(f"**{label(o)}** → **{label(d)}**  \n"
                f"Departing {when:%A %d %B %Y, %H:%M} · {metrics.label(model)} · {routing.ALGORITHMS[algorithm][0]}")
    reasons = [models.availability(dataset, r, cfg) for r in [model, *compare]]
    try:
        graph = routing.road_graph(cfg, sites)
    except EXPECTED_ERRORS as exc:
        reasons.append(f"Directed road graph unavailable. {exc}")
        graph = None
    positions = {int(r.site_id): (float(r.lat), float(r.lon)) for r in sites.itertuples()}
    def calculate():
        approaches = ds.approaches() if per_approach else None
        out = {}
        for r in [model, *compare]:
            f = models.forecast(dataset, r, when, cfg)
            out[r] = (f, routing.routes(graph, f, o, d, k, approaches=approaches, algorithm=algorithm,
                                        positions=positions, speed_limit=speed, delay=delay,
                                        flow_site=flow_site))
        return out
    result = action("Find Routes", (dataset, when, model, tuple(compare), o, d, k, algorithm, speed, delay, flow_site,
                     per_approach),
                    " ".join(dict.fromkeys(r for r in reasons if r)), calculate, button_area=st)
    left, center, right = st.columns([1.15, 2.6, 1.15])
    left.subheader("Routes")
    right.subheader("Summary")
    if result is None:
        center.pydeck_chart(build_deck(sites, o, d, [], basemap=basemap), height=560)
        center.caption("Grey dots = SCATS sites (hover for names) · A = origin · B = destination. "
                       "Choose the trip and settings on the left, then Find Routes.")
        return
    if not result[model][1]:
        center.info("No directed path between these sites.")
        return
    shown = left.radio("Model", list(result), format_func=metrics.label, horizontal=True) if compare else model
    forecast, routes = result[shown]
    best = routes[0]["travel_time_seconds"]
    def route_label(i):
        row = routes[i]
        suffix = "Fastest" if i == 0 else f"+{(row['travel_time_seconds'] - best) / 60:.1f} min"
        return f"{row['travel_time_seconds']/60:.1f} min ({row['distance_km']:.2f} km) · {suffix}"
    picked = left.radio("Route", list(range(len(routes))), format_func=route_label)
    row = routes[picked]
    pos = sites.set_index("site_id")[["lon", "lat"]]
    lines = [dict(coords=r["geometry"] or pos.loc[list(r["site_ids"])].values.tolist(),
                  minutes=r["travel_time_seconds"]/60, km=r["distance_km"], schematic=r["geometry"] is None)
             for r in routes]
    with center:
        st.pydeck_chart(build_deck(sites, o, d, lines, picked, basemap=basemap,
                                   speeds=predicted_speeds(forecast, per_approach, speed)), height=560)
        st.caption("A = origin · B = destination · Blue = selected route · Grey = alternatives · Each site is coloured by "
                   f"the speed its predicted flow gives: green ≥ {0.9*speed:.0f} km/h, amber "
                   f"{0.75*speed:.0f}–{0.9*speed:.0f}, red < {0.75*speed:.0f} (hover for flow and speed).")
    with right:
        st.metric("Est. travel time", f"{row['travel_time_seconds']/60:.1f} min")
        st.metric("Distance", f"{row['distance_km']:.2f} km")
        st.metric("SCATS sites on route", len(row["site_ids"]))
        st.caption(f"{metrics.label(shown)} · {row['algorithm']} · {interval_text(row['target_interval'])}")
        if o == d:
            st.info("Origin equals destination. No travel required.")
        if compare:
            st.dataframe([{"Model": metrics.label(r), "Fastest (min)": round(group[1][0]["travel_time_seconds"]/60, 1)}
                          for r, group in result.items() if group[1]], hide_index=True)
    st.subheader(f"All {len(routes)} routes")
    st.dataframe(pd.DataFrame([{
        "Route": i + 1, "Travel time (min)": round(r["travel_time_seconds"] / 60, 1),
        "Distance (km)": round(r["distance_km"], 2), "Intersections": len(r["site_ids"]) - 1,
        "Path (SCATS sites)": " → ".join(map(str, r["site_ids"]))} for i, r in enumerate(routes)]), hide_index=True)
    with st.expander(f"Route {picked + 1}: travel time of each road"):
        st.write(" → ".join(label(s) for s in row["site_ids"]))
        st.dataframe(pd.DataFrame(row["edge_details"]), hide_index=True)
        st.write(f"Total {row['travel_time_seconds']:.1f} s")
    which = {"end": "B's predicted flow", "start": "A's predicted flow",
             "average": "the average of A's and B's predicted flows"}[flow_site]
    st.caption(f"Each road A→B uses {which}{' per approach' if per_approach else ''} for the departure slot, "
               "×4 for veh/h. " + f"Speed from the flow-speed curve (capped at {speed:.0f} km/h), time = road distance / speed + "
               f"{delay:.0f} s per intersection. One flow snapshot is used for the whole trip.")


def forecast_map(sites, forecast, horizon, selected):
    values = forecast.snapshot(horizon)
    rows = sites.assign(flow=sites.site_id.map(values))
    rows["color"] = [[52, 168, 83] if v < 150 else [245, 166, 35] if v < 375 else [211, 74, 64] for v in rows.flow]
    rows["radius"] = np.where(rows.site_id == selected, 115, 75)
    rows["label"] = [f"SCATS {s} · {v:.1f} {UNITS}" for s, v in zip(rows.site_id, rows.flow)]
    layer = pdk.Layer("ScatterplotLayer", rows, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="radius", radius_min_pixels=5, pickable=True)
    view = pdk.ViewState(latitude=sites.lat.mean(), longitude=sites.lon.mean(), zoom=11)
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style=None, map_provider=None, tooltip={"text": "{label}"})


def site_chart(f, site):
    col = f.ids.index(site)
    slots = [f.interval(h)[0] for h in f.horizons]
    history = f.history[site].rename("Observed").to_frame()
    targets = pd.DataFrame({"Observed": f.actual[:, col], "Predicted": f.flows[:, col]}, index=slots)
    series = pd.concat([history, targets]).rename_axis("Interval start")
    st.line_chart(series, y_label=UNITS, x_label="Melbourne interval start", color=["#60666d", "#1a73e8"])
    st.dataframe(targets.rename_axis("Interval start"), column_config={
        "Predicted": st.column_config.NumberColumn(format="%.2f"),
        "Observed": st.column_config.NumberColumn(format="%.2f")})
    if targets.Observed.isna().all():
        st.info("No observed targets for this site in the selected window.")


def forecast_page(cfg, dataset, sites, days):
    when, model, _ = replay_controls(dataset, cfg, days)
    reason = models.availability(dataset, model, cfg)
    site = st.sidebar.selectbox("SCATS site", list(sites.site_id), key=f"site_{dataset}", format_func=site_label(sites))
    horizons = models.horizons(dataset, model, cfg)
    default = horizons.index(cfg["horizon"]) if cfg["horizon"] in horizons else 0
    h = st.sidebar.selectbox("Horizon (minutes)", horizons, index=default if horizons else None,
                             disabled=not horizons)
    if not reason:
        st.caption(f"{metrics.label(model)} · {when:%Y-%m-%d %H:%M} Melbourne · {len(sites)} SCATS sites")
        st.write("Select Forecast to show the traffic map and site predictions for this time.")
    f = action("Forecast", (dataset, model, when), reason,
               lambda: models.forecast(dataset, model, when, cfg), button_area=st)
    if f is None:
        return
    if model in (*models.RECIPE_RUNS, models.ENSEMBLE):
        st.caption("This retrospective recipe includes archived weather and recorded AFL attendance.")
    if h not in f.horizons:
        st.warning("Selected horizon unavailable for this model.")
        return
    st.caption(f"{metrics.label(model)} · {interval_text(f.interval(h))} · {len(f.ids)} SCATS sites")
    st.pydeck_chart(forecast_map(sites, f, h, site), height=440)
    st.caption("Predicted flow in vehicles/15 min/site · Green: Low (<150) · Amber: Moderate (150–<375) · Red: High (≥375)")
    st.metric(f"SCATS {site} · {UNITS}", f"{f.snapshot(h)[site]:.1f}")
    site_chart(f, site)


def evaluation_page(cfg, dataset, sites, days):
    st.subheader("Recorded evaluation results")
    docs = metrics.records(dataset)
    if not docs and dataset != ds.MERGED:     # the merged dataset chooses its test period first (below)
        st.info("No verified evaluation for this dataset. Supply October 2006 model and evaluation provenance.")
        legacy = ds.GUI / "results/metrics.csv"
        if dataset == ds.ASSIGNMENT and legacy.is_file():
            with st.expander("Prototype experiment results · dataset provenance unverified"):
                st.caption("Saved GUI grid runs use a separate split and preprocessed approach averages. "
                           "The CSV does not record its source dataset.")
                st.dataframe(pd.read_csv(legacy), hide_index=True)
        return
    metric = st.sidebar.selectbox("Metric", ["MAE", "RMSE", "MAPE"])
    h = st.sidebar.selectbox("Evaluation horizon (minutes)", ds.HORIZONS, index=ds.HORIZONS.index(cfg["horizon"]))
    key = ds.TEST_KEYS[dataset]
    if dataset == ds.MERGED:
        # the merged models on either test period, next to the same models trained on that period's data only
        key = st.sidebar.radio("Test period", list(metrics.TEST_PERIODS), format_func=metrics.TEST_PERIODS.get)
        docs = metrics.records(dataset, key=key)
        alone = {"test_oct2006": metrics.MAIN_2006, "test_2025_2026": metrics.MAIN}.get(key, ())
        defaults = [r for r in (*metrics.MAIN_MERGED, *alone) if r in docs]
        basic = defaults + [r for r in metrics.MERGED_SEEDS if r in docs]
    # selected by default: the three assignment models, plus LSTM/GRU on flow + time only (the effect of the features)
    elif dataset == ds.RESEARCH:
        defaults = [r for r in (*metrics.MAIN, "lstm", "gru") if r in docs]
        basic = defaults + [r for r in ("gwn",) if r in docs]
    else:
        defaults = basic = [r for r in metrics.MAIN_2006 if r in docs]
    if not docs:
        st.info("No recorded test scores for this period yet.")
        return
    runs = list(docs) if st.sidebar.checkbox("Advanced experiments") else basic
    chosen = st.sidebar.multiselect("Compare recorded models", runs, default=defaults, format_func=metrics.label)
    if not chosen:
        st.info("Choose a recorded model.")
        return
    unit = "%" if metric == "MAPE" else UNITS
    held_out = ds.held_out(dataset, days)
    period = metrics.TEST_PERIODS.get(key, f"{held_out[0]} – {held_out[-1]}") if dataset == ds.MERGED \
        else f"{held_out[0]} – {held_out[-1]}"
    st.caption(f"Test days: {period} · {metric} ({unit}) · Lower is better. "
               "Observed targets only. MAPE uses observed counts ≥10. Fold scores are excluded.")
    table = metrics.scores(docs, chosen, metric, key)
    selected = table[table["Horizon (min)"] == h]
    st.dataframe(selected, hide_index=True)
    left, right = st.columns(2)
    if selected[metric].notna().any():
        bars = (alt.Chart(selected).mark_bar().encode(
            x=alt.X(f"{metric}:Q", title=f"{metric} ({unit}), {h} min ahead"),
            y=alt.Y("Model:N", sort="x", title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Model:N", legend=None),
            tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".2f")]).properties(height=40 * len(selected) + 40))
        left.altair_chart(bars, use_container_width=True)
    lines = (alt.Chart(table).mark_line(point=True).encode(
        x=alt.X("Horizon (min):O", title="Minutes ahead"), y=alt.Y(f"{metric}:Q", title=f"{metric} ({unit})",
        scale=alt.Scale(zero=False)), color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2, labelLimit=320)),
        tooltip=["Model", "Horizon (min)", alt.Tooltip(f"{metric}:Q", format=".2f")]))
    right.altair_chart(lines, use_container_width=True)
    wide = table.pivot(index="Model", columns="Horizon (min)", values=metric)
    wide.columns = [f"{c} min" for c in wide.columns]
    wide["Mean"] = wide.mean(axis=1)
    st.caption(f"{metric} by horizon (each row: one model)")
    st.dataframe(wide.sort_values("Mean").round(2))
    run = st.selectbox("Inspect model", chosen, format_func=metrics.label)
    history_runs = docs[run].get("runs", [run])
    for member in history_runs:
        history = pd.DataFrame(docs.get(member, {}).get("history", []))
        if {"epoch", "train_mae", "val_mae"} <= set(history):
            st.caption(f"{metrics.label(member)} · Training and validation MAE")
            st.line_chart(history.set_index("epoch")[["train_mae", "val_mae"]], y_label=UNITS)
        else:
            st.caption(f"{metrics.label(member)} · Training history N/A")
    st.subheader("Actual vs predicted")
    reason = models.availability(dataset, run, cfg)
    when = time_controls(days, dataset, cfg)
    site = st.selectbox("Sample SCATS site", list(sites.site_id), format_func=site_label(sites))
    f = action("Load sample", (dataset, run, when), reason, lambda: models.forecast(dataset, run, when, cfg))
    if f is not None:
        st.caption(f"Single historical window · {metrics.label(run)} · {when} · observed targets shown where available")
        site_chart(f, site)


def render(build_deck):
    st.set_page_config(page_title="TBRGS", layout="wide")
    st.markdown("<style>.block-container{padding-top:2rem} [data-testid=stMetricValue]{font-size:1.9rem}</style>",
                unsafe_allow_html=True)
    st.sidebar.title("TBRGS")
    st.sidebar.caption("Traffic-based Route Guidance System · Boroondara, Melbourne")
    page = st.sidebar.radio("Page", PAGES, key="page")
    st.title(page)
    try:
        cfg = ds.config()
        dataset = cfg["dataset"]           # one dataset: October 2006 + 2014-2026 (config.json can name another)
        sites, days = ds.catalog(dataset)
        if dataset == ds.MERGED:
            st.sidebar.caption(f"{len(sites)} SCATS sites · {DATASET_LABELS[dataset]}: Oct 2006 and "
                               f"Jan 2014 – {days[-1]:%b %Y} · tested on 26–31 Oct 2006 and Jan 2025 – {days[-1]:%b %Y}")
        else:
            st.sidebar.caption(f"{len(sites)} SCATS sites · {DATASET_LABELS[dataset]} · {days[0]:%d %b %Y} – "
                               f"{days[-1]:%d %b %Y} · tested from {ds.SPLITS[dataset][1]:%d %b %Y}")
        if page == PAGES[0]:
            road_page(cfg, dataset, sites, days, build_deck)
        elif page == PAGES[1]:
            forecast_page(cfg, dataset, sites, days)
        else:
            evaluation_page(cfg, dataset, sites, days)
    except EXPECTED_ERRORS as exc:
        st.warning(str(exc))
