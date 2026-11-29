# TBRGS: Traffic-based Route Guidance System (COS30019 Assignment 2B)

Predicts traffic flow at the 40 Boroondara SCATS sites with **LSTM, GRU and STAEformer** (a spatio-temporal
transformer), converts the predicted flow into travel time on each road between sites, and uses the Part A search
(uniform-cost search, `Assignment_2A/src/algos.py`) with Yen's algorithm to return **up to five routes** from an
origin to a destination site. A Streamlit GUI covers route guidance, traffic forecasts and model evaluation.

Two datasets go through the same pipeline:

| Dataset | What | Train / validate / test |
|---|---|---|
| **October 2006** (the assignment data) | `Scats Data October 2006.xls`, 40 sites, 1-31 Oct 2006 | 1-21 / 22-25 / 26-31 Oct |
| **2014-2026** (research extension) | VicRoads Traffic Signal Volume Data for the same 40 sites, Jan 2014 - Nov 2026 | 2014-2023 / 2024 / 2025-Nov 2026 |

## Quick start

Python 3.11 or later. From the repository root:

```bash
pip install -r Assignment_2B/requirements.txt
cd Assignment_2B
python research/prepare_data.py --dataset oct2006     # needs data/site_totals_15min_oct2006.csv.gz (committed)
python research/prepare_data.py                       # 2014-2026 cache (about 2 min)
streamlit run gui/app.py                              # opens http://localhost:8501
```

Trained weights for every model in the tables below are committed in `outputs/weights/research/`, so the GUI
works without training. The GUI has three pages:

- **Route Guidance** (sidebar inputs): dataset (October 2006 or 2014-2026), origin and destination SCATS sites
  (with intersection names), date and time (presets 03:00 / 08:00 / 17:00), prediction model (LSTM, GRU,
  STAEformer), the Part A search algorithm (A*, uniform-cost, greedy best-first, BFS, DFS, IDA*), the number of
  routes (1-5), and travel-time settings (speed limit, delay per intersection, which site's flow sets a road's time:
  end site B, start site A or the average of both, and flow per approach). **Find Routes**
  shows up to five routes on the map with their travel time and distance, a table of every route's path, the
  travel time of each road, and the sites coloured by predicted speed. Other models can be compared side by side.
- **Traffic Forecast:** the predicted flow at all 40 sites for any held-out time, and one site's history and
  next four predictions against what was observed.
- **Model Evaluation:** the recorded test MAE / RMSE / MAPE of every model by horizon, charts, training curves,
  and predicted vs actual for a sample time.

Defaults (dataset, origin 2000, destination 3002, 5 routes, A*, 60 km/h, 30 s, model and time) are read from
`gui/config.json` and `gui/replay.json`; **Save these settings as defaults** in the sidebar writes them back.

## Folder structure

```
Assignment_2B/
├── data/          provided 2006 data -> site totals (make_oct2006.py), 2014-2026 VicRoads data (filter_sites.py, make_site_totals.py)
├── research/      prepare_data.py (gaps, scaling, distance graph), train.py (all models), feature code, experiment log
├── core/          travel_time.py (flow -> speed -> time), coordinate correction (coords_mapping.py, sites_aligned.json)
├── gui/           app.py (Streamlit GUI), services/ (data, models, routing, metrics), config.json, replay.json
│                  tbrgs/ + train.py: the first prototype (LSTM/GRU/CNN on 2006 approach averages), `streamlit run gui/app.py -- --prototype`
├── tests/         20 pytest scenario files (25 checks) and the test report (tests/README.md)
├── outputs/       weights/research/*.pt and logs/research/*_metrics.json for every trained model
└── docs/          report material, insights, Part C notes
```

## 1. Data processing

```bash
python data/make_oct2006.py "data/Scats Data October 2006.xls" data/site_totals_15min_oct2006.csv.gz
python research/prepare_data.py --dataset oct2006      # -> research/cache/traffic_oct2006.npz
```

- The spreadsheet has one row per site **approach** per day (4,192 rows). Approaches are summed into one total
  per site per 15 minutes (1,210 site-days, 40 sites), the same layout as the 2014-2026 data.
- Positions come from `core/sites_aligned.json`: the dataset's latitude/longitude are shifted from the real
  intersections by about (+0.0015, +0.0013) degrees, and one approach of site 4266 has (0, 0), which put the
  site in the Indian Ocean; `core/coord_overrides.json` holds its official position.
- `prepare_data.py` builds a [time x site] array with a mask of really observed values. Gaps up to 1 hour are
  interpolated, longer gaps use the site's weekday x time-of-day average from the training period. Loss and
  metrics only count observed values. It also builds a distance graph between sites (Gaussian kernel) for the
  graph models.
- The 2014-2026 data adds calendar and weather features (`research/external_features.py`, `events.py`,
  `more_features.py`); see `data/README.md` for how it was downloaded and cleaned.

## 2. Models

`research/train.py` trains every model on either dataset with the same split, masking and metrics:

```bash
# October 2006 (flow + time of day; about 30 s each on a GPU, a few minutes on a CPU)
python research/train.py --model lstm --dataset oct2006 --epochs 80 --schedule cosine --val-stride 1 --patience 20 --seed 0 --tag s0
python research/train.py --model gru  --dataset oct2006 ... (same flags)
python research/train.py --model staeformer --dataset oct2006 ...
# 2014-2026 with the best feature set (about 16-24 min each on an RTX 5090)
python research/train.py --model staeformer --features ext+lag+wk4+diff+roll+cyc+event --epochs 80 --schedule cosine --val-stride 1 --patience 20 --seed 0 --tag final_s0
```

Task: the last 12 steps (3 h) of flow at all 40 sites -> the next 4 steps (15, 30, 45, 60 min).
LSTM and GRU (`research/rnn_models.py`) share one network across sites; STAEformer (`research/more_models.py`)
attends over time and across the 40 sites. Graph WaveNet, STGCN, AGCRN, MTGNN, STID and gradient-boosted trees
were also compared (`research/README.md`, `research/EXPERIMENTS.md`).

## 3. Results (test MAE in vehicles per 15 minutes per site, observed values only)

**October 2006, test 26-31 Oct** (mean ± sd of 3 seeds):

| Model | MAE | 15 / 30 / 45 / 60 min | RMSE | MAPE | Parameters |
|---|---|---|---|---|---|
| **STAEformer** | **25.73 ± 0.60** (3-seed ensemble 24.86) | 24.46 / 24.59 / 26.03 / 27.83 | 40.05 | 12.25% | 842k |
| LSTM | 33.45 ± 0.33 (ensemble 32.96) | 26.83 / 31.38 / 35.61 / 39.96 | 51.30 | 16.12% | 17.7k |
| GRU | 35.09 ± 1.25 (ensemble 34.23) | 27.17 / 32.37 / 37.68 / 43.15 | 53.77 | 16.40% | 13.3k |
| Same slot last week (no model) | 34.94 | | | | |
| Last value (no model) | 55.71 | | | | |

**2014-2026, test 1 Jan 2025 - 16 Nov 2026** (models selected on 2024):

| Model | MAE | 15 / 30 / 45 / 60 min | RMSE | MAPE |
|---|---|---|---|---|
| **STAEformer, best features, 3 seeds averaged** | **23.49** | 22.50 / 23.27 / 23.82 / 24.38 | 38.37 | 8.86% |
| LSTM, best features | 24.46 | 23.34 / 24.14 / 24.81 / 25.54 | 40.13 | 9.31% |
| GRU, best features | 24.57 | 23.40 / 24.24 / 24.93 / 25.70 | 40.34 | 9.37% |
| STAEformer, flow + time of day | 28.30 | 25.33 / 27.36 / 29.13 / 31.40 | 45.76 | 10.61% |
| LSTM, flow + time of day | 34.42 | 28.68 / 32.60 / 36.43 / 39.98 | 56.64 | 13.56% |
| GRU, flow + time of day | 34.47 | 28.42 / 32.54 / 36.43 / 40.49 | 57.15 | 13.03% |

Best features = calendar and weather, same slot last week and yesterday, 4-week average, differences, rolling
statistics, cyclical time and MCG/Australian Open events. The full story is in `research/EXPERIMENTS.md`.

## 4. Route guidance

- **Graph:** `research/external/road_edges.csv`, 374 directed road links between neighbouring SCATS sites with
  their road distance (OpenStreetMap, `research/road_graph.py`) and the street shape of each link
  (`research/road_geometry.py`), so the map draws routes along the roads.
- **Edge cost A -> B** (`core/travel_time.py`, Traffic Flow to Travel Time Conversion v1.0): the predicted flow at
  B (the assignment brief; the GUI can also use the start site A, as in the conversion guide, or the average of A
  and B; `"edge_flow"` in `gui/config.json`) for the departure slot -> veh/h -> speed from flow = -1.4648 s^2 + 93.75 s (under-capacity branch, capped
  at 60 km/h), time = distance / speed + 30 s for the intersection.
- **Flow per approach:** the models predict a site's total over all its approaches, but the flow-speed curve is for
  one road. In the daytime 76-82% of site totals are above the curve's capacity (1500 veh/h), which would give
  every road the same 32 km/h whatever the prediction. Dividing by the site's number of approaches (from the 2006
  data) keeps 84-92% of daytime flows on the part of the curve where flow sets the speed. Set
  `"flow_per_approach": false` in `gui/config.json` to use site totals.
- **Top-k:** Yen's k-shortest simple paths; every shortest-path call is one of the unmodified Part A tree searches
  (`Assignment_2A/src/algos.py`, chosen in the GUI; default A*). Site positions are given to the searches in
  "seconds at the speed limit", so the straight-line heuristic is a lower bound on travel time and A* still returns
  the fastest route (the same as uniform-cost search). On 2000 -> 3002 at 08:00: A* and UCS 11.3 min (4 roads),
  greedy best-first also 11.3 min, BFS and IDA* 16.0 min (fewest roads, 3), DFS 25.2 min.

## 5. Tests

```bash
python -m pytest Assignment_2B/tests -q        # from the repository root: 25 checks in 20 scenario files
```

Results and the scenario table are in `tests/README.md` (25/25 passed, plus the prototype's 18 cases and the
Part A runner's 182 checks).

## Known limitations

- Distances are road distances between neighbouring sites only; travel time ignores turns and signal phasing
  beyond the flat 30 s, and one flow snapshot (the departure slot) is used for the whole trip.
- The approach counts come from the 2006 data; for 15 sites the 2006 file covers only 1-3 approaches.
- Graph WaveNet, STGCN and the trees were trained before the site-4266 position fix (they keep the graph they
  were trained with); LSTM, GRU and STAEformer do not use positions.
