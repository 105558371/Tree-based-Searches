"""Turn the data/ site totals into model-ready arrays, shared by every model
(LSTM, GRU, Graph WaveNet) so they all train and test on exactly the same data.

Two datasets, same processing (--dataset):
    2014_2026  VicRoads site totals 2014-2026 (default)  -> research/cache/traffic.npz
               train 2014-2023, validate 2024, test 2025-2026
    oct2006    the assignment's October 2006 data (data/make_oct2006.py)  -> research/cache/traffic_oct2006.npz
               train 1-21 Oct, validate 22-25 Oct, test 26-31 Oct; flow and time of day only
    merged     both in one 15-minute timeline (the main dataset)  -> research/cache/traffic_merged.npz
               train 1-21 Oct 2006 + 2014-2023, validate 22-25 Oct 2006 + 2024, test 26-31 Oct 2006 + 2025-2026.
               There is no 15-minute data for Nov 2006 - Dec 2013 (VicRoads publishes it from 2014), so those
               steps are empty: mask False, flow 0, period -1. `period` says which data each step belongs to
               (0 = October 2006, 1 = 2014-2026); each period keeps its own gap filling, and train.py scales
               each period separately (in 2006, 10 sites counted fewer approaches, so their totals are lower).
               The timeline starts 29 days before 1 Oct 2006 so that last-week / 4-week features of the
               first 2006 windows point at empty steps (no data, left out) instead of off the array.
               Calendar and weather features cover 2006 too (2006 school terms, Open-Meteo weather).

Output:
    flow       [T, N] vehicles per 15 min, gaps filled (model input)
    period     [T]    merged dataset only: 0 = October 2006, 1 = 2014-2026, -1 = no data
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
MERGED = ROOT / "cache" / "traffic_merged.npz"
PAD_DAYS = 29      # empty days before 1 Oct 2006 in the merged timeline (>= 4 weeks + 3 h of history)
VCOLS = [f"V{i:02d}" for i in range(96)]


def load_wide(src=None):
    df = pd.read_csv(src or SRC, parse_dates=["Date"])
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


def fill_gaps(wide, train_end=None):
    filled = wide.interpolate(limit=4, limit_area="inside")
    # weekly profile (weekday x time of day) per site, from training years only
    train = wide.loc[:train_end or TRAIN_END]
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


def merged():
    """October 2006 and 2014-2026 in one timeline, each part processed exactly as on its own."""
    parts = []
    for name in ("oct2006", "2014_2026"):
        src, _, train_end, _ = DATASETS[name]
        wide, coords = load_wide(src)
        parts.append((wide, fill_gaps(wide, train_end)))
    assert list(parts[0][0].columns) == list(parts[1][0].columns), "the two datasets cover different sites"
    full = pd.date_range(parts[0][0].index[0] - pd.Timedelta(days=PAD_DAYS), parts[1][0].index[-1], freq="15min")
    wide = pd.concat([w for w, _ in parts]).reindex(full)
    flow = pd.concat([f for _, f in parts]).reindex(full).fillna(0).to_numpy(np.float32)
    period = np.full(len(full), -1, np.int8)
    for p, (w, _) in enumerate(parts):
        period[full.get_indexer(w.index)] = p
    lat, lon = coords.lat.to_numpy(), coords.lon.to_numpy()
    ext = {f"ext_{k}": v for k, v in build_features(full).items()}
    np.savez_compressed(MERGED, flow=flow, mask=wide.notna().to_numpy(), period=period, times=full.to_numpy(),
                        sites=wide.columns.to_numpy(), lat=lat, lon=lon, adj=gaussian_adjacency(lat, lon), **ext)
    print(f"{MERGED}: {len(full)} steps x {flow.shape[1]} sites | October 2006 {np.sum(period == 0)} steps, "
          f"2014-2026 {np.sum(period == 1)} steps, no data {np.sum(period < 0)} steps | "
          f"{100 * (1 - wide.notna().to_numpy()[period >= 0].mean()):.2f}% of the data steps filled")


def main():
    global SRC, OUT, TRAIN_END, EXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=[*DATASETS, "merged"], default="merged")
    name = ap.parse_args().dataset
    if name == "merged":
        return merged()
    SRC, OUT, TRAIN_END, EXT = DATASETS[name]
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
