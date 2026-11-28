"""Turn the data/ site totals into model-ready arrays, shared by every model
(LSTM, GRU, Graph WaveNet) so they all train and test on exactly the same data.

Two datasets, same processing (--dataset):
    2014_2026  VicRoads site totals 2014-2026 (default)  -> research/cache/traffic.npz
               train 2014-2023, validate 2024, test 2025-2026
    oct2006    the assignment's October 2006 data (data/make_oct2006.py)  -> research/cache/traffic_oct2006.npz
               train 1-21 Oct, validate 22-25 Oct, test 26-31 Oct; flow and time of day only
               (no weather or calendar features: the weather archive starts in 2014)

Output:
    flow       [T, N] vehicles per 15 min, gaps filled (model input)
    mask       [T, N] True where the count was really observed (used for loss/metrics)
    times      [T]    timestamps, 15-minute steps
    sites, lat, lon   [N] SCATS site numbers and coordinates
    adj        [N, N] distance-based adjacency (Gaussian kernel), for graph models
    ext_*      [T]    calendar and weather features (see external_features.py)

Gap filling: gaps up to 1 hour are linearly interpolated; longer gaps use that
site's average for the same weekday and time of day (from the training years only).
"""
import argparse
import pathlib
import numpy as np
import pandas as pd
from external_features import build_features

ROOT = pathlib.Path(__file__).resolve().parent
SITES = ROOT.parent / "core" / "sites_aligned.json"   # corrected positions (core/coords_mapping.py)
DATASETS = {   # name -> (site totals, output, last training slot, external features)
    "2014_2026": (ROOT.parent / "data" / "site_totals_15min_2014_2026.csv.gz", ROOT / "cache" / "traffic.npz",
                  "2023-12-31 23:45", True),
    "oct2006": (ROOT.parent / "data" / "site_totals_15min_oct2006.csv.gz", ROOT / "cache" / "traffic_oct2006.npz",
                "2006-10-21 23:45", False),
}
SRC, OUT, TRAIN_END, EXT = DATASETS["2014_2026"]
VCOLS = [f"V{i:02d}" for i in range(96)]


def load_wide():
    df = pd.read_csv(SRC, parse_dates=["Date"])
    long = df.melt(id_vars=["SCATS Number", "Date"], value_vars=VCOLS,
                   var_name="slot", value_name="flow")
    long["time"] = long.Date + pd.to_timedelta(long.slot.str[1:].astype(int) * 15, unit="min")
    wide = long.pivot_table(index="time", columns="SCATS Number", values="flow", aggfunc="first")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="15min")
    # positions from core/sites_aligned.json, not the CSV: the CSV has site 4266 at (-28.37, 108.78),
    # which broke the distance graph (kernel width 765 km instead of 1.9 km)
    coords = pd.read_json(SITES).set_index("site")[["lat", "lon"]]
    assert coords.lat.between(-37.9, -37.7).all() and coords.lon.between(144.9, 145.2).all(), \
        "a site position is outside Boroondara: check core/coord_overrides.json and rerun core/coords_mapping.py"
    return wide.reindex(full), coords.loc[wide.columns]


def fill_gaps(wide):
    filled = wide.interpolate(limit=4, limit_area="inside")
    # weekly profile (weekday x time of day) per site, from training years only
    train = wide.loc[:TRAIN_END]
    key = lambda idx: idx.dayofweek * 96 + idx.hour * 4 + idx.minute // 15
    profile = train.groupby(key(train.index)).mean()
    fallback = profile.reindex(key(filled.index)).set_index(filled.index)
    return filled.fillna(fallback).fillna(0)


def gaussian_adjacency(lat, lon, threshold=0.1):
    lat, lon = np.radians(lat), np.radians(lon)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist_km = 2 * 6371 * np.arcsin(np.sqrt(a))
    sigma = dist_km[np.triu_indices_from(dist_km, 1)].std()
    adj = np.exp(-(dist_km / sigma) ** 2)
    adj[adj < threshold] = 0
    return adj.astype(np.float32)


def main():
    global SRC, OUT, TRAIN_END, EXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="2014_2026")
    SRC, OUT, TRAIN_END, EXT = DATASETS[ap.parse_args().dataset]
    wide, coords = load_wide()
    mask = wide.notna().to_numpy()
    flow = fill_gaps(wide).to_numpy(np.float32)
    lat, lon = coords.lat.to_numpy(), coords.lon.to_numpy()
    OUT.parent.mkdir(exist_ok=True)
    ext = {f"ext_{k}": v for k, v in build_features(wide.index).items()} if EXT else {}
    np.savez_compressed(OUT, flow=flow, mask=mask, times=wide.index.to_numpy(),
                        sites=wide.columns.to_numpy(), lat=lat, lon=lon,
                        adj=gaussian_adjacency(lat, lon), **ext)
    print(f"{OUT}: {flow.shape[0]} steps x {flow.shape[1]} sites, "
          f"{100 * (1 - mask.mean()):.2f}% filled")


if __name__ == "__main__":
    main()
