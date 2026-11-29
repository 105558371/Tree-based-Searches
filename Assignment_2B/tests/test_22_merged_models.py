"""TC22: LSTM, GRU and STAEformer trained on the merged dataset (October 2006 + 2014-2026) give the GUI the
same forecast as the training code, on a held-out window of each period, and record test scores for both
test periods."""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest
from services import data_service as ds, metrics_service as metrics, model_service as models


@pytest.fixture(scope="module")
def training():
    torch = pytest.importorskip("torch")
    cfg = ds.config()
    try:
        path = ds.artifact(cfg["traffic_merged"])
    except ds.Unavailable as exc:
        pytest.skip(str(exc))
    sys.path.insert(0, str(ds.ROOT / "research"))
    spec = importlib.util.spec_from_file_location("research_train", ds.ROOT / "research" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train.CACHE = path.name
    data, split, adj = train.load("cpu", metrics.RECIPE)
    return torch, train, data, adj


@pytest.mark.integration
@pytest.mark.parametrize("run", metrics.MERGED_SEEDS[::3])   # seed 0 of LSTM, GRU, STAEformer
def test_merged_forecast_matches_training_code(run, training):
    torch, train, reference, adj = training
    cfg = ds.config()
    if models.availability(ds.MERGED, run, cfg):
        pytest.skip(models.availability(ds.MERGED, run, cfg))
    doc = json.loads((metrics.LOGS / f"{run}_metrics.json").read_text())
    assert {"test_merged", "test_oct2006", "test_2025_2026"} <= set(doc)
    args = doc["args"]
    sample = train.batch(reference, torch.as_tensor([10_000]))[0]
    net = train.MODELS[args["model"]][1](len(ds.catalog(ds.MERGED)[0]), adj, sample.shape[1])
    net.load_state_dict(torch.load(metrics.WEIGHTS / f"{run}.pt", map_location="cpu"))
    net.eval()
    for when in ("2006-10-31 17:00", "2025-03-08 17:00"):      # fully observed input windows, one per period
        forecast = models.forecast(ds.MERGED, run, pd.Timestamp(when), cfg)
        i = int(np.flatnonzero(pd.DatetimeIndex(np.load(ds.artifact(cfg["traffic_merged"]))["times"]) == pd.Timestamp(when))[0])
        assert reference["mask"][i - 12:i].all()
        with torch.inference_mode():
            direct = train.predict(net, reference, torch.as_tensor([i])).clamp(min=0).numpy()[0]
        np.testing.assert_allclose(forecast.flows, direct, rtol=1e-4, atol=2e-3)
        observed = ~np.isnan(forecast.actual[0])
        total = forecast.actual[0][observed].sum()
        assert abs(forecast.flows[0][observed].sum() - total) < 0.25 * total
