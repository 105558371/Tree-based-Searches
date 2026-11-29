"""TC17: the provided October 2006 spreadsheet becomes the site-total file the models train on."""
import numpy as np
import pandas as pd
import pytest
from services import data_service as ds

XLS = ds.ROOT / "data" / "Scats Data October 2006.xls"


def test_spreadsheet_to_site_totals_and_cache():
    if not XLS.is_file():
        pytest.skip("Scats Data October 2006.xls not in Assignment_2B/data")
    import sys
    sys.path.insert(0, str(ds.ROOT / "data"))
    from make_oct2006 import site_totals
    raw = pd.read_excel(XLS, sheet_name="Data", header=1)
    out = site_totals(XLS)
    saved = pd.read_csv(ds.ROOT / "data" / ds.DATASETS[ds.ASSIGNMENT][0], parse_dates=["Date"])
    # every approach row lands in exactly one site/day total, and no vehicle is lost or added
    assert len(out) == len(saved) == 1210 and out["SCATS Number"].nunique() == 40
    assert out.N_APPROACHES.sum() == len(raw)
    assert out[ds.SLOTS].to_numpy().sum() == raw[ds.SLOTS].to_numpy().sum()
    np.testing.assert_array_equal(out[ds.SLOTS].to_numpy(), saved[ds.SLOTS].to_numpy())
    # (0, 0) coordinates are dropped: every site, 4266 included, is inside Boroondara
    assert out.NB_LATITUDE.between(-37.9, -37.7).all() and out.NB_LONGITUDE.between(144.9, 145.2).all()
    # the training cache (research/prepare_data.py --dataset oct2006) holds the same counts, 15-minute steps
    try:
        cache = np.load(ds.artifact(ds.config()["traffic_oct2006"]), allow_pickle=True)
    except ds.Unavailable as exc:
        pytest.skip(str(exc))
    times = pd.DatetimeIndex(cache["times"])
    assert len(times) == 31 * 96 and times[0] == pd.Timestamp("2006-10-01") and tuple(cache["sites"]) == tuple(sorted(out["SCATS Number"].unique()))
    row = saved.iloc[0]
    i = times.get_loc(row.Date)
    j = list(cache["sites"]).index(row["SCATS Number"])
    np.testing.assert_array_equal(cache["flow"][i:i + 96, j], row[ds.SLOTS].to_numpy(float))
    assert cache["mask"].mean() > 0.97          # 30 site-days are missing, so their values are filled, not observed
