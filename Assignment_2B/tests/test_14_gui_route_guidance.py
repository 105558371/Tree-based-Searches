"""TC14: the Fastest route tab. Before a trip is chosen the map shows the predicted traffic at the chosen time;
choosing A and B adds the fastest route and its alternatives with time, arrival and distance. Swapping, an
impossible direction, the same place twice and a model without a checkpoint are handled."""
from services import metrics_service as metrics
from gui_helpers import card, maps, text


def test_fastest_route_tab(ui):
    app, calls = ui
    assert not app.exception and [t.label for t in app.tabs] == ["🚗 Fastest route", "🔍 Shortest-path search",
                                                                  "📊 Model accuracy"]
    app.selectbox(key="model").set_value(metrics.LSTM_BEST).run()
    # no trip yet: the traffic at the default time (08:00), every road one lane per direction, no route
    shown = maps(app, "fastest")[0]
    assert not shown["routes"] and calls[-1][1].hour == 8
    lanes = {(l["a"], l["b"]): l for l in shown["lanes"]}
    assert set(lanes) == {(2000, 2100), (2100, 3002), (2000, 2200), (2200, 3002)}
    assert lanes[2000, 2100]["colour"] == [234, 67, 53] and lanes[2100, 3002]["colour"] == [52, 168, 83]
    assert next(s for s in shown["sites"] if s["site"] == 2100)["flow"] == 375
    assert "Choose A and B" in text(app)
    # 03:00, no traffic: 2000 -> 3002 via 2100 (3 km) is fastest, via 2200 (3.5 km) the alternative
    app.select_slider(key="clock").set_value("03:00").run()
    app.selectbox(key="from").set_value(2000).run()
    app.selectbox(key="to").set_value(3002).run()
    assert card(app) == "4.0 min" and "3.00 km · leave 03:00" in text(app)
    assert "arrive about 03:04" in text(app)
    shown = maps(app, "fastest")[0]
    # only the chosen route is drawn, with two numbers: A -> B and back (the fixture's roads run one way only)
    assert len(shown["routes"]) == 1 and [l["text"] for l in shown["labels"]] == ["A → B · 4.0 min", "B → A · no road back"]
    one, other = shown["labels"]                                  # one each side of the road, anchored apart
    assert one["offset"] == [-v for v in other["offset"]] and {one["anchor"], other["anchor"]} == {"start", "end"}
    # the chosen route's roads light up in both directions (everything else dims); the map flies only for a new trip
    assert set(shown["highlight"]) == {"2000,2100", "2100,2000", "2100,3002", "3002,2100"} and shown["fit"] == "2000>3002"
    app.radio(key="route_choice").set_value(1).run()
    shown = maps(app, "fastest")[0]
    assert card(app) == "4.5 min" and shown["labels"][0]["text"] == "A → B · 4.5 min" and "2200,2000" in shown["highlight"]
    assert "**2200**" in text(app)                 # turn-by-turn directions of route 2 go via 2200
    # swapping: the fixture's roads only run towards 3002
    next(b for b in app.button if b.key == "swap").click().run()
    assert app.selectbox(key="from").value == 3002 and "no road route" in text(app)
    app.selectbox(key="from").set_value(2000).run()
    app.selectbox(key="to").set_value(2000).run()
    assert "same place" in text(app)
    # 08:00, site totals (not per road): 2100 is jammed, so the fastest route goes via 2200, and the card says why
    app.selectbox(key="to").set_value(3002).run()
    app.checkbox(key="per_approach").set_value(False).run()
    app.select_slider(key="clock").set_value("08:00").run()
    assert card(app) == "4.5 min" and "Avoids traffic" in text(app)
    assert len(calls) <= 3                       # one prediction per time and model, reused while choosing A and B
    # a model without a checkpoint: a clear message, no prediction on the map
    app.selectbox(key="model").set_value(metrics.ENSEMBLE).run()
    shown = maps(app, "fastest")[0]
    assert "No prediction" in text(app) and not shown["lanes"] and not shown["routes"] and not app.exception
