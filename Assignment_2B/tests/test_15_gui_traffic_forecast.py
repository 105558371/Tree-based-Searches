"""TC15: the traffic view. Changing the time re-predicts once and redraws the traffic: at 17:00 the fixture's
traffic is at 2200 and 3002; the intersections carry the predicted counts and the slowest roads are listed."""
from services import metrics_service as metrics
from gui_helpers import maps, text


def test_traffic_at_chosen_time(ui):
    app, calls = ui
    app.selectbox(key="model").set_value(metrics.GRU_BEST).run()
    app.select_slider(key="clock").set_value("17:00").run()
    assert calls[-1][0] == metrics.GRU_BEST and calls[-1][1].hour == 17 and not app.exception
    shown = maps(app, "fastest")[0]
    flows = {s["site"]: s["flow"] for s in shown["sites"]}
    assert flows == {2000: 10, 2100: 10, 2200: 385, 3002: 385}          # GRU fixture = LSTM + 10
    lanes = {(l["a"], l["b"]): l for l in shown["lanes"]}
    assert lanes[2000, 2200]["kmh"] < lanes[2000, 2100]["kmh"]          # the road into busy 2200 is slower
    assert "Slowest roads right now" in text(app) and "Traffic at 17:00" in text(app)
    before = len(calls)
    app.selectbox(key="from").set_value(2000).run()                     # choosing A does not re-predict
    assert len(calls) == before
