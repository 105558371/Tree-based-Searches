from services import metrics_service as metrics
from traffic_map import read_data


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def map_data(app, kind):
    """The data of the map of that kind (an iframe page): start, search, traffic or route."""
    return next((m for m in (read_data(f.proto.srcdoc) for f in app.get("iframe")) if m["kind"] == kind), None)


def test_route_widgets_map_and_summary(ui):
    app, calls = ui
    assert not app.exception and app.radio(key="page").options == ["Route Guidance", "Traffic Forecast", "Model Evaluation"]
    start = lambda: app.selectbox(key="start_site").value
    end = lambda: app.selectbox(key="end_site").value
    # find buttons by label: their order in the page tree depends on the layout
    swap = lambda: next(b for b in app.button if b.label.startswith("Swap"))
    find = lambda: next(b for b in app.button if b.label == "Find Routes")
    assert (start(), end()) == (2000, 3002) and app.select_slider[0].value == "08:00"
    swap().click().run()
    assert (start(), end()) == (3002, 2000)
    find().click().run()
    assert any("No directed path" in m.value for m in app.info)
    swap().click().run()
    app.segmented_control[0].set_value("Off-peak 03:00").run()
    app.slider[0].set_value(2).run()
    find().click().run()
    assert calls[-1][1].hour == 3
    assert metric(app, "Travel time") == "4.0 min" and len(app.radio[0].options) >= 2
    routes = next(w for w in app.radio if w.label == "Route")
    assert len(routes.options) == 2
    routes.set_value(1).run()
    assert metric(app, "Travel time") == "4.5 min" and metric(app, "Distance") == "3.50 km"
    shown = map_data(app, "route")          # tab 3: search + traffic, routes only (no moving traffic)
    assert shown["selected"] == 1 and [r["route"] for r in shown["routes"]] == [0, 1] and not shown["lanes"]
    # tab 1: the search on road length alone, replayed from A; it returns the 3 km path via 2100
    search = map_data(app, "search")
    assert search["steps"][0]["site"] == 2000 and search["path"] == [2000, 2100, 3002] and search["distance"] == 3
    # tab 2: every directed road is a lane with moving traffic; the 03:00 fixture has no vehicles, all at the limit
    lanes = {(l["a"], l["b"]): l for l in map_data(app, "traffic")["lanes"]}
    assert set(lanes) == {(2000, 2100), (2100, 3002), (2000, 2200), (2200, 3002)}
    assert all(l["kmh"] == 60 and l["colour"] == [52, 168, 83] and l["dots"] == 1 for l in lanes.values())
    assert any("Delay from traffic" == m.label for m in app.metric)
    edges = next(t.value for t in app.dataframe if "To" in t.value)
    assert list(edges.To) == [2200, 3002]
    routes_table = next(t.value for t in app.dataframe if "Path (SCATS sites)" in t.value)
    assert list(routes_table.Route) == [1, 2] and routes_table["Path (SCATS sites)"][1] == "2000 → 2200 → 3002"
    app.selectbox(key="end_site").set_value(2000).run()
    find().click().run()
    assert metric(app, "Travel time") == "0.0 min"
    app.selectbox(key="model_research_2014_2026").set_value(metrics.ENSEMBLE).run()     # no checkpoint here
    assert find().disabled and not app.metric
    assert not any(map_data(app, kind) for kind in ("search", "traffic", "route"))
    cleared = map_data(app, "start")
    assert not cleared["routes"] and not cleared["lanes"] and cleared["shortest"] is None
    assert not app.exception
