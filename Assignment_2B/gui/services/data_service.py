"""Read-only dataset catalog and historical replay boundaries (Melbourne wall time)."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

GUI = Path(__file__).resolve().parents[1]
ROOT = GUI.parent
ASSIGNMENT, RESEARCH, MERGED = "assignment_2006", "research_2014_2026", "merged"
DATASETS = {MERGED: ("site_totals_15min_oct2006.csv.gz", "site_totals_15min_2014_2026.csv.gz"),
            ASSIGNMENT: ("site_totals_15min_oct2006.csv.gz",),
            RESEARCH: ("site_totals_15min_2014_2026.csv.gz",)}
SLOTS = [f"V{i:02}" for i in range(96)]
STEP = pd.Timedelta(minutes=15)
HORIZONS = (15, 30, 45, 60)
# validation start (scaling and gap profiles use the time before it) and held-out test start, as in research/train.py
SPLITS = {RESEARCH: (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")),
          ASSIGNMENT: (pd.Timestamp("2006-10-22"), pd.Timestamp("2006-10-26"))}
# the merged dataset keeps each period's own split (research/train.py PERIODS): period -> (validation, test start)
PERIODS = (SPLITS[ASSIGNMENT], SPLITS[RESEARCH])     # 0 = October 2006, 1 = 2014-2026
TEST_KEYS = {MERGED: "test_merged", RESEARCH: "test_2025_2026", ASSIGNMENT: "test_oct2006"}   # in *_metrics.json
TRAFFIC_KEYS = {MERGED: "traffic_merged", RESEARCH: "traffic", ASSIGNMENT: "traffic_oct2006"}  # replay.json cache paths


def held_out(dataset, days):
    """The test days of a dataset (the only days the GUI replays)."""
    if dataset == MERGED:
        return [d for d in days if any(start <= pd.Timestamp(d) < end for start, end in
                                       [(PERIODS[0][1], pd.Timestamp("2006-11-01")), (PERIODS[1][1], pd.Timestamp.max)])]
    return [d for d in days if pd.Timestamp(d) >= SPLITS[dataset][1]]


class Unavailable(ValueError):
    """Required artifacts or observations are unavailable for this selection."""


def config():
    cfg = json.loads((GUI / "config.json").read_text())
    cfg.update(json.loads((GUI / "replay.json").read_text()))
    valid_times = {f"{h:02}:{m:02}" for h in range(24) for m in range(0, 60, 15)}
    if (cfg["dataset"] not in DATASETS or cfg["horizon"] not in HORIZONS
            or cfg["time"] not in valid_times or not set(cfg["presets"].values()) <= valid_times
            or not 1 <= cfg["k_routes"] <= 5):
        raise ValueError("Invalid replay defaults in GUI configuration.")
    return cfg


def artifact(paths):
    for name in paths:
        path = (GUI / name).resolve()
        if path.is_file():
            return path
    raise Unavailable("Missing " + " or ".join(paths))


def validate_days(rows):
    ids = rows["SCATS Number"]
    dates = pd.DatetimeIndex(rows.Date)
    if (rows.empty or ids.isna().any() or not pd.api.types.is_integer_dtype(ids)
            or (ids <= 0).any() or dates.hasnans or not dates.equals(dates.normalize())
            or rows.duplicated(["SCATS Number", "Date"]).any()):
        raise ValueError("Invalid site ID, date or duplicate site/day in dataset.")


def check_schema(columns):
    if [c for c in columns if c.startswith("V")] != SLOTS:
        raise ValueError("Expected exactly V00 through V95 in chronological order.")


@lru_cache(maxsize=3)
def catalog(dataset):
    parts = []
    for name in DATASETS[dataset]:
        path = ROOT / "data" / name
        check_schema(pd.read_csv(path, nrows=0).columns)
        parts.append(pd.read_csv(path, usecols=["SCATS Number", "Date"], parse_dates=["Date"]))
        validate_days(parts[-1])
    rows = pd.concat(parts, ignore_index=True)
    validate_days(rows)
    ids = sorted(rows["SCATS Number"].unique())
    sites = pd.read_json(ROOT / "core/sites_aligned.json").set_index("site").loc[ids].reset_index()
    sites = sites.rename(columns={"site": "site_id"}).assign(name="")
    names = ROOT / "data" / "site_names.csv"          # intersection names from the 2006 data (data/make_oct2006.py)
    if names.is_file():
        sites["name"] = sites.site_id.map(pd.read_csv(names).set_index("site").name).fillna("")
    # The research notes identify a bad coordinate for 4266. Correct only the UI lookup by ID.
    flagged = sites.out_of_bounds.astype(bool)
    if flagged.any():
        official = pd.read_csv(ROOT / "research/external/site_locations.csv").set_index("site")
        sites.loc[flagged, ["lat", "lon"]] = official.loc[sites.loc[flagged, "site_id"], ["lat", "lon"]].to_numpy()
    if sites.site_id.duplicated().any() or not np.isfinite(sites[["lat", "lon"]]).all().all():
        raise ValueError("Invalid aligned site coordinates.")
    return sites, sorted(rows.Date.dt.date.unique())


@lru_cache(maxsize=1)
def approaches():
    """Approaches (detector groups) per site, as counted in the assignment's October 2006 data."""
    rows = pd.read_csv(ROOT / "data" / DATASETS[ASSIGNMENT][0], usecols=["SCATS Number", "N_APPROACHES"])
    return rows.groupby("SCATS Number").N_APPROACHES.max().astype(int).to_dict()


def wide_counts(rows):
    check_schema(rows.columns)
    validate_days(rows)
    days = pd.date_range(rows.Date.min(), rows.Date.max())
    ids = sorted(rows["SCATS Number"].unique())
    index = pd.MultiIndex.from_product([days, ids], names=["Date", "SCATS Number"])
    counts = rows.set_index(["Date", "SCATS Number"])[SLOTS].reindex(index).to_numpy(float)
    if np.isinf(counts).any() or (counts < 0).any():
        raise ValueError("Invalid observed vehicle count.")
    values = counts.reshape(len(days), len(ids), 96).transpose(0, 2, 1).reshape(-1, len(ids))
    return pd.DataFrame(values, index=pd.date_range(days[0], periods=len(values), freq=STEP), columns=ids)


@dataclass
class ReplayData:
    times: pd.DatetimeIndex
    ids: tuple
    flow: np.ndarray
    mask: np.ndarray
    adj: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    profile: np.ndarray
    external: dict
    held_out: pd.Timestamp = SPLITS[RESEARCH][1]
    # merged dataset: period of each step (0 = October 2006, 1 = 2014-2026, -1 = no data); mean and std are then
    # [period, site] and profile [period, slot, site], each from that period's training rows
    period: np.ndarray = None

    def position(self, origin, history, steps=4):
        ts = pd.Timestamp(origin)
        i = self.times.get_indexer([ts])[0]
        if ts.tzinfo is not None or i < history or i + steps > len(self.times):
            raise ValueError("Time must be aligned, in coverage, with sufficient input and target intervals.")
        if self.period is None and ts < self.held_out:
            raise ValueError("Choose a date in the held-out test period.")
        if self.period is not None:
            p = self.period[i]
            if p < 0 or ts < PERIODS[p][1] or self.period[i + steps - 1] != p:
                raise ValueError("Choose a time in a held-out test period whose forecast targets are inside the data.")
        if not self.mask[i-history:i].any():
            raise Unavailable("No observed traffic in the input history.")
        return i

    def scale(self, i):
        """(mean, std) per site for the period of step i."""
        if self.period is None:
            return self.mean, self.std
        return self.mean[self.period[i]], self.std[self.period[i]]

    @property
    def train_rows(self):
        if self.period is None:
            return self.times < SPLITS[RESEARCH][0]
        starts = np.array([p[0].to_datetime64() for p in PERIODS])
        return (self.period >= 0) & (self.times.to_numpy() < starts[np.maximum(self.period, 0)])

    def causal(self, start, stop):
        # Gaps keep the research filling the models were trained and scored with (interpolation for up to
        # 1 hour, the weekday/slot profile for longer gaps), so the GUI reproduces the evaluated models.
        # Only a gap still open at the cutoff is refilled from the profile: its interpolation used the
        # first observation after the cutoff, i.e. the future.
        # Merged dataset: steps outside the data (the years between the periods) are NaN, i.e. no data.
        idx = self.times[start:stop]
        slots = idx.day_of_week * 96 + idx.hour * 4 + idx.minute // 15
        missing = ~self.mask[start:stop]
        if self.period is not None:
            per = self.period[start:stop]
            missing = missing & (per >= 0)[:, None]
        open_at_cutoff = np.flip(np.logical_and.accumulate(np.flip(missing, 0), 0), 0)
        profile = self.profile[slots] if self.period is None else self.profile[np.maximum(per, 0), slots]
        out = np.where(open_at_cutoff, profile, self.flow[start:stop])
        if self.period is not None:
            out[per < 0] = np.nan
        return out


@lru_cache(maxsize=2)
def load_cache(path, stamp, ids, dataset=RESEARCH):
    with np.load(path, allow_pickle=False) as cache:
        times = pd.DatetimeIndex(cache["times"])
        sites = tuple(cache["sites"].tolist())
        flow, mask, adj = cache["flow"], cache["mask"], cache["adj"]
        ext = {k: cache[k] for k in cache.files if k.startswith("ext_")}
        period = cache["period"].astype(np.int64) if "period" in cache.files else None
    if (dataset == MERGED) != (period is not None):
        raise ValueError("The merged dataset needs the merged cache (prepare_data.py --dataset merged).")
    if (sites != tuple(sorted(set(ids))) or sites != ids or len(times) < 2
            or times[0] != times[0].floor("15min") or not ((times[1:] - times[:-1]) == STEP).all()
            or flow.shape != (len(times), len(ids)) or mask.shape != flow.shape or mask.dtype != bool
            or adj.shape != (len(ids), len(ids)) or not np.isfinite(adj).all()
            or not np.isfinite(flow).all() or (flow < 0).any()
            or any(v.shape != (len(times),) for v in ext.values())):
        raise ValueError("Incompatible traffic cache schema, site order, mask or timestamps.")
    if period is None:
        parts = [times < SPLITS[dataset][0]]
    else:
        parts = [(period == p) & (times < PERIODS[p][0]) for p in range(len(PERIODS))]
    stats = []
    for train in parts:
        if not train.any():
            raise ValueError("Cache lacks training-period scaling data.")
        training = flow[train]
        idx = times[train]
        slots = idx.day_of_week * 96 + idx.hour * 4 + idx.minute // 15
        observed = pd.DataFrame(np.where(mask[train], training, np.nan))
        stats.append((training.mean(0), np.maximum(training.std(0) + 1e-6, 1.0),
                      observed.groupby(slots).mean().reindex(range(672)).fillna(0).to_numpy(np.float32)))
    if period is None:
        mean, std, profile = stats[0]
        return ReplayData(times, sites, flow, mask, adj, mean, std, profile, ext, SPLITS[dataset][1])
    mean, std, profile = (np.stack(s) for s in zip(*stats))
    return ReplayData(times, sites, flow, mask, adj, mean, std, profile, ext, PERIODS[0][1], period)
