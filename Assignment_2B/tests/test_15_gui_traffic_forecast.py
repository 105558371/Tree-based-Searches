from traffic_map import read_data
from services import metrics_service as metrics
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df


def test_horizon_site_switch_and_unavailable(ui):
    app, calls = ui
    app.radio(key="page").set_value("Traffic Forecast").run()
    app.selectbox(key="model_research_2014_2026").set_value(metrics.GRU_BEST).run()
    app.button[0].click().run()
    assert not app.exception and len(calls) == 1
    app.selectbox(key="site_research_2014_2026").set_value(2100).run()
    next(w for w in app.selectbox if w.label == "Horizon (minutes)").set_value(45).run()
    assert len(calls) == 1 and app.metric[0].value == "585.0"
    shown = read_data(app.get("iframe")[0].proto.srcdoc)          # the animated traffic map
    assert next(s for s in shown["sites"] if s["site"] == 2100)["flow"] == 585 and shown["focus"]["site"] == 2100
    into = next(l for l in shown["lanes"] if (l["a"], l["b"]) == (2000, 2100))
    assert into["colour"] == [234, 67, 53] and into["kmh"] < 40    # 585/15 min = 2340 veh/h: past capacity, slow
    assert any("Moderate" in c.value and "vehicles/15 min/site" in c.value for c in app.caption)
    assert list(app.dataframe[0].value.Predicted) == [385, 485, 585, 685]
    chart = app.get("vega_lite_chart")[0].proto
    frame = convert_arrow_bytes_to_pandas_df(chart.datasets[0].data.data)
    assert 585 in frame.select_dtypes("number").to_numpy()
    app.selectbox(key="model_research_2014_2026").set_value(metrics.ENSEMBLE).run()
    assert app.button[0].disabled and not app.metric and not app.get("iframe")
    assert next(w for w in app.selectbox if w.label == "Horizon (minutes)").disabled
    assert not app.exception
