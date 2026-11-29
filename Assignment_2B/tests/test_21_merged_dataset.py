"""TC21: October 2006 and 2014-2026 as one dataset (research/prepare_data.py --dataset merged).
Each period of the merged timeline holds exactly the data of its own dataset, the years between have no data,
each period is scaled on its own, the GUI builds the same model inputs as training (including the features
whose history falls in the years without data), and the GUI opens on this one dataset with no dataset choice."""
from datetime import date
import importlib.util

import numpy as np
import pandas as pd
import pytest
import torch
from streamlit.testing.v1 import AppTest

from conftest import controlled
from services import data_service as ds, metrics_service as metrics, model_service as models, routing_service as routing


def cache(key):
    try:
        return ds.artifact(ds.config()[key])
    except ds.Unavailable as exc:
        pytest.skip(str(exc))


def test_merged_cache_holds_both_datasets():
    merged = np.load(cache("traffic_merged"))
    period = merged["period"]
    for p, key in ((0, "traffic_oct2006"), (1, "traffic")):
        part = np.load(cache(key))
        for name in ("times", "flow", "mask"):
            np.testing.assert_array_equal(merged[name][period == p], part[name])
    # Nov 2006 - Dec 2013 has no 15-minute data: nothing observed there
    times = pd.DatetimeIndex(merged["times"])
    assert not merged["mask"][period < 0].any()
    assert (period[(times >= "2006-11-01") & (times < "2014-01-01")] == -1).all()
    # calendar and weather features cover October 2006 as well
    oct06 = period == 0
    assert np.isfinite(merged["ext_temp_c"][oct06]).all() and merged["ext_temp_c"][oct06].std() > 1
    assert merged["ext_school_holiday"][oct06 & (times.date == date(2006, 10, 1))].all()      # before term 4
    assert not merged["ext_school_holiday"][oct06 & (times >= "2006-10-02")].any()


def test_gui_inputs_equal_training_inputs_with_per_period_scaling():
    path = cache("traffic_merged")
    sites, _ = ds.catalog(ds.MERGED)
    key = (path, path.stat().st_mtime_ns, tuple(sites.site_id))
    data = ds.load_cache(*key, ds.MERGED)
    # 2006 totals of a site that counted only one approach that year are far below its 2014-2023 totals
    s = data.ids.index(2825)
    assert data.mean[0, s] < 0.5 * data.mean[1, s]
    spec = importlib.util.spec_from_file_location("research_train", ds.ROOT / "research" / "train.py")
    train = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ds.ROOT / "research"))
    spec.loader.exec_module(train)
    train.CACHE = path.name
    reference, _, _ = train.load("cpu", metrics.RECIPE)
    i = data.position(pd.Timestamp("2006-10-31 17:00"), 12 + 4 * 672)      # fully observed 2006 test window
    assert data.mask[i-12:i].all()
    gui = models.inputs(data, i, 12, True, models.external_channels(*key, ds.MERGED))
    np.testing.assert_allclose(gui, train.batch(reference, torch.as_tensor([i]))[0].numpy(), atol=1e-5)
    # its 4-week average reaches back before 1 Oct 2006: only the weeks with data count, none at all gives 0
    wk4 = gui[0, 21 - 4]     # channel order: flow, time, 6 ext + 6 cyc, 2 lag, wk4, ...
    assert np.isfinite(wk4).all()
    with pytest.raises(ValueError):
        data.position(pd.Timestamp("2006-10-24 08:00"), 12)              # validation days are not replayed
    with pytest.raises(ValueError):
        data.position(pd.Timestamp("2006-10-31 23:30"), 12)              # its targets would fall after the data


def test_gui_opens_on_the_merged_dataset(monkeypatch, sites, graph):
    days = [date(2006, 10, 24), date(2006, 10, 27), date(2025, 1, 1)]
    monkeypatch.setattr(ds, "config", lambda real=ds.config: {**real(), "dataset": ds.MERGED})
    monkeypatch.setattr(ds, "catalog", lambda dataset: (sites, days))
    monkeypatch.setattr(routing, "road_graph", lambda cfg, selected: graph)
    monkeypatch.setattr(models, "availability", lambda dataset, model, cfg: "" if dataset == ds.MERGED else "no")
    monkeypatch.setattr(models, "forecast", lambda dataset, model, when, cfg: controlled("lstm", when))
    app = AppTest.from_file(str(ds.GUI / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert "dataset" not in [w.key for w in app.selectbox]                              # no dataset choice
    day = next(w for w in app.selectbox if w.label.startswith("Date"))
    assert list(day.options) == ["Fri 27 Oct 2006", "Wed 01 Jan 2025"]                  # test days of both periods
    model = next(w for w in app.selectbox if w.label == "Prediction model")
    assert model.options == [metrics.label(r) for r in metrics.MAIN_MERGED]
    assert model.value == metrics.ENS_MERGED[2]                                         # STAEformer ensemble
    next(b for b in app.button if b.label == "Find Routes").click().run()
    assert not app.exception and next(m for m in app.metric if m.label == "Travel time").value.endswith("min")
    app.radio(key="page").set_value("Model Evaluation").run()
    period = next(w for w in app.radio if w.label == "Test period")
    assert list(period.options) == list(metrics.TEST_PERIODS.values())
