"""TC16: the Model accuracy tab reads the recorded test scores (here a temporary JSON) and shows the average
error per model, by horizon, and which model is most accurate."""
from services import metrics_service as metrics
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df


def test_accuracy_tab(ui):
    app, calls = ui
    assert not app.exception
    table = next(t.value for t in app.dataframe if "Average" in t.value)
    assert set(table.index) == {metrics.label(metrics.LSTM_BEST), metrics.label(metrics.GRU_BEST)}
    assert list(table.loc[metrics.label(metrics.GRU_BEST)]) == [16, 31, 46, 61, 38.5]      # fixture MAE h + 1
    chart = app.get("vega_lite_chart")[0].proto
    source = convert_arrow_bytes_to_pandas_df(chart.datasets[0].data.data)
    assert sorted(source.Average.tolist()) == [38.5, 38.5]
    assert any("most accurate" in m.value for m in app.markdown) and not calls[:0]
