import json
import numpy as np
import pytest
from services import data_service as ds, metrics_service as m


def test_recorded_json_and_masked_errors():
    source = json.loads((m.LOGS / "lstm_metrics.json").read_text())["test_2025_2026"]
    docs = m.records(ds.RESEARCH)
    table = m.scores(docs, ["lstm"], "RMSE")
    assert list(table["Horizon (min)"]) == list(ds.HORIZONS)
    assert list(table.RMSE) == [source[f"{h}min"]["RMSE"] for h in ds.HORIZONS]
    assert all("cv5" not in run and "oct2006" not in run for run in docs)
    # scores on 26-31 Oct 2006 have their own key: the runs trained on October 2006 alone have only that one,
    # the merged runs also score 2025-2026 and both periods together (test_merged)
    for run, doc in m.records(ds.ASSIGNMENT).items():
        if run in (*m.MERGED_SEEDS, *m.ENS_MERGED):
            assert {ds.TEST_KEYS[ds.RESEARCH], ds.TEST_KEYS[ds.MERGED]} <= set(doc)
        else:
            assert run in (*m.OCT2006, *m.ENS_2006) and ds.TEST_KEYS[ds.RESEARCH] not in doc
        oct_table = m.scores({run: doc}, [run], "MAE", ds.TEST_KEYS[ds.ASSIGNMENT])
        assert list(oct_table.MAE) == [doc["test_oct2006"][f"{h}min"]["MAE"] for h in ds.HORIZONS]
    assert m.scores({"x": {"test_2025_2026": {"15min": {"MAE": None}}}}, ["x"], "MAE").MAE.isna().all()
    score = m.sample_errors([5, 20, 0], [7, 16, 500], np.array([True, True, False]))
    assert score == pytest.approx(dict(MAE=3, RMSE=10**0.5, MAPE=20))
