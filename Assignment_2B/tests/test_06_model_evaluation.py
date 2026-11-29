import json
import pytest
from services import data_service as ds, metrics_service as m


def test_recorded_json_and_masked_errors(monkeypatch):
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
    # the training loss and test MAE ignore unobserved values
    import torch
    monkeypatch.syspath_prepend(str(ds.ROOT / "research"))
    from Assignment_2B.research import train
    loss = train.masked_mae(torch.tensor([7., 16., 500.]), torch.tensor([5., 20., 0.]), torch.tensor([True, True, False]))
    assert loss.item() == pytest.approx(3)
