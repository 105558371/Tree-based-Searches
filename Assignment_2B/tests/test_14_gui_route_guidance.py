import json


def test_route_widgets_map_and_summary(ui):
    app, calls = ui
    app.selectbox(key="dataset").set_value("research_2014_2026").run()   # default dataset is October 2006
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
    assert app.metric[0].value == "4.0 min" and len(app.radio[0].options) >= 2
    routes = next(w for w in app.radio if w.label == "Route")
    assert len(routes.options) == 2
    routes.set_value(1).run()
    assert app.metric[0].value == "4.5 min" and app.metric[1].value == "3.50 km"
    deck = json.loads(app.get("deck_gl_json_chart")[0].proto.json)
    selected = next(l for l in deck["layers"] if l.get("getColor") == [66, 133, 244])
    assert {r["route"] for r in selected["data"]} == {1}
    edges = next(t.value for t in app.dataframe if "To" in t.value)
    assert list(edges.To) == [2200, 3002]
    routes_table = next(t.value for t in app.dataframe if "Path (SCATS sites)" in t.value)
    assert list(routes_table.Route) == [1, 2] and routes_table["Path (SCATS sites)"][1] == "2000 → 2200 → 3002"
    app.selectbox(key="end_site").set_value(2000).run()
    find().click().run()
    assert app.metric[0].value == "0.0 min"
    app.selectbox(key="dataset").set_value("assignment_2006").run()
    assert find().disabled and not app.metric
    cleared = json.loads(app.get("deck_gl_json_chart")[0].proto.json)
    assert all(not layer["data"] for layer in cleared["layers"] if layer["@@type"] == "PathLayer")
    assert not app.exception
