"""TC18: LSTM, GRU and STAEformer trained on the October 2006 data give the GUI the same forecast as the
training code, for a held-out window (26-31 Oct 2006)."""
import numpy as np
import pandas as pd
import pytest
from services import data_service as ds, metrics_service as metrics, model_service as models


@pytest.mark.integration
@pytest.mark.parametrize("run", metrics.OCT2006[:3])   # seed 0 of LSTM, GRU, STAEformer
def test_oct2006_forecast_matches_training_code(run):
    torch = pytest.importorskip("torch")
    cfg = ds.config()
    if models.availability(ds.ASSIGNMENT, run, cfg):
        pytest.skip(models.availability(ds.ASSIGNMENT, run, cfg))
    sites, days = ds.catalog(ds.ASSIGNMENT)
    path = ds.artifact(cfg["traffic_oct2006"])
    key = (path, path.stat().st_mtime_ns, tuple(sites.site_id))
    data = ds.load_cache(*key, ds.ASSIGNMENT)
    start = data.times.searchsorted(ds.SPLITS[ds.ASSIGNMENT][1])
    complete = np.convolve(data.mask.all(axis=1).astype(int), np.ones(12, int), "valid") == 12
    # first fully observed input window at noon in the test days (a steady time of day for the sanity check below)
    i = next(t + 12 for t in np.flatnonzero(complete) if t + 12 >= start and data.times[t + 12].hour == 12
             and data.times[t + 12].minute == 0)
    forecast = models.forecast(ds.ASSIGNMENT, run, data.times[i], cfg)
    net = models.network(run, (metrics.WEIGHTS / f"{run}.pt").stat().st_mtime_ns, *key, 12, 2)
    x = (data.flow[i - 12:i] - data.mean) / data.std
    tod = np.asarray((data.times[i - 12:i].hour * 60 + data.times[i - 12:i].minute) / 1440, np.float32)
    x = np.stack([x, np.broadcast_to(tod[:, None], x.shape)]).transpose(0, 2, 1)[None].astype(np.float32)
    with torch.inference_mode():
        direct = np.maximum(net(torch.from_numpy(x)).numpy()[0] * data.std + data.mean, 0)
    np.testing.assert_allclose(forecast.flows, direct, rtol=1e-5, atol=1e-3)
    assert forecast.flows.shape == (4, 40) and forecast.dataset == ds.ASSIGNMENT
    # the forecast is a sensible traffic volume: within 25% of what was observed, summed over the sites
    observed = np.nansum(forecast.actual[0])
    assert abs(forecast.flows[0][~np.isnan(forecast.actual[0])].sum() - observed) < 0.25 * observed
