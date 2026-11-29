"""Recorded, final research test scores. Cross-validation artifacts use a different protocol."""
import json
from math import isfinite

import numpy as np
import pandas as pd

from .data_service import ASSIGNMENT, HORIZONS, MERGED, RESEARCH, ROOT, TEST_KEYS

LOGS = ROOT / "outputs/logs/research"
WEIGHTS = ROOT / "outputs/weights/research"
RECIPE = "ext+lag+wk4+diff+roll+cyc+event"
FINAL = "staeformer_" + RECIPE.replace("+", "-") + "_final_"
ENSEMBLE = FINAL + "ens3"
MEMBERS = tuple(FINAL + f"s{i}" for i in range(3))
LSTM_BEST, GRU_BEST = ("lstm_" + RECIPE.replace("+", "-") + "_final_s0", "gru_" + RECIPE.replace("+", "-") + "_final_s0")
RECIPE_RUNS = (LSTM_BEST, GRU_BEST, *MEMBERS)    # runs that read the full feature recipe (4 weeks of history)
MAIN = (LSTM_BEST, GRU_BEST, ENSEMBLE)           # the three assignment models: LSTM, GRU and STAEformer
BASE = ("lstm", "gru", "gwn", "staeformer", "stgcn", "agcrn", "mtgnn", "stid")   # flow + time of day only
# the same three models trained on the assignment's October 2006 data (research/train.py --dataset oct2006)
OCT2006 = tuple(f"{m}_oct2006_s{i}" for i in range(3) for m in ("lstm", "gru", "staeformer"))
ENS_2006 = tuple(f"{m}_oct2006_ens3" for m in ("lstm", "gru", "staeformer"))   # research/ensemble.py of the 3 seeds
MAIN_2006 = ENS_2006
# the main models: the same three trained on October 2006 and 2014-2026 together (train.py --dataset merged)
MERGED_SEEDS = tuple(f"{m}_{RECIPE.replace('+', '-')}_merged_final_s{i}" for m in ("lstm", "gru", "staeformer")
                     for i in range(3))
ENS_MERGED = tuple(f"{m}_{RECIPE.replace('+', '-')}_merged_final_ens3" for m in ("lstm", "gru", "staeformer"))
MAIN_MERGED = ENS_MERGED
RECIPE_RUNS = RECIPE_RUNS + MERGED_SEEDS
NAMES = {"lstm": "LSTM", "gru": "GRU", "staeformer": "STAEformer", "gwn": "Graph WaveNet"}
LABELS = {LSTM_BEST: "LSTM · 2014–2026 only", GRU_BEST: "GRU · 2014–2026 only",
          ENSEMBLE: "STAEformer · 2014–2026 only (3-seed ensemble)",
          "lstm": "LSTM · 2014–2026 only (flow + time only)", "gru": "GRU · 2014–2026 only (flow + time only)",
          "gwn": "Graph WaveNet · 2014–2026 only", "staeformer": "STAEformer · 2014–2026 only (flow + time only)"}
TEST_PERIODS = {"test_merged": "Both test periods", "test_oct2006": "26–31 Oct 2006 (assignment data)",
                "test_2025_2026": "Jan 2025 – Nov 2026"}


def label(run):
    kind = NAMES.get(run.split("_")[0], run.split("_")[0].upper())
    if run in ENS_MERGED:
        return f"{kind} (3-seed ensemble)"
    if run in MERGED_SEEDS:
        return f"{kind} · seed {run[-1]}"
    if run in OCT2006:
        return f"{kind} · Oct 2006 only · seed {run[-1]}"
    if run in ENS_2006:
        return f"{kind} · Oct 2006 only (3-seed ensemble)"
    return LABELS.get(run, run.upper() if run in BASE else run)


def records(dataset, folder=LOGS, key=None):
    """Run -> metrics document, for the runs that have test scores under `key` (default: the dataset's)."""
    key = key or TEST_KEYS.get(dataset)
    result = {}
    for path in sorted(folder.glob("*_metrics.json")):
        run = path.name.removesuffix("_metrics.json")
        if "_cv5" in run:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if key in doc:
            result[run] = doc
    return result


def scores(docs, runs, metric, key=TEST_KEYS[RESEARCH]):
    rows = []
    for run in runs:
        doc = docs[run]
        features = doc.get("features", RECIPE if run in (ENSEMBLE, *ENS_MERGED, *RECIPE_RUNS) else "base")
        if isinstance(features, list):
            features = f"{len(features)} tabular features"
        for h in HORIZONS:
            value = ((doc.get(key) or {}).get(f"{h}min") or {}).get(metric)
            valid = type(value) in (int, float) and isfinite(value) and value >= 0
            rows.append((label(run), h, value if valid else np.nan, features))
    return pd.DataFrame(rows, columns=["Model", "Horizon (min)", metric, "Features"])


def sample_errors(actual, predicted, mask):
    actual, predicted = np.asarray(actual)[mask], np.asarray(predicted)[mask]
    error = predicted - actual
    big = actual >= 10
    return {"MAE": np.abs(error).mean() if len(error) else np.nan,
            "RMSE": np.sqrt(np.mean(error ** 2)) if len(error) else np.nan,
            "MAPE": 100 * np.abs(error[big] / actual[big]).mean() if big.any() else np.nan}
