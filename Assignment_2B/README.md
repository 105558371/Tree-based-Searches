# TBRGS: Traffic-based Route Guidance System (COS30019 Assignment 2B)

Predicts traffic flow at the 40 Boroondara SCATS sites with **LSTM, GRU and STAEformer** (a spatio-temporal
transformer), converts the predicted flow into travel time on each road between sites, and uses the Part A search
(uniform-cost search, `Assignment_2A/src/algos.py`) with Yen's algorithm to return **up to five routes** from an
origin to a destination site. A Streamlit GUI covers route guidance, traffic forecasts and model evaluation.

**One dataset.** The assignment's October 2006 data and the VicRoads data for the same 40 sites from 2014 to
2026 are joined into one 15-minute timeline, and the models are trained on all of it:

| Part of the timeline | Source | Train / validate / test |
|---|---|---|
| **October 2006** (the assignment data) | `Scats Data October 2006.xls`, 40 sites | 1-21 / 22-25 / 26-31 Oct 2006 |
| Nov 2006 - Dec 2013 | no 15-minute data is published for these years (VicRoads' volume data starts in 2014; only yearly road averages exist), so the timeline is empty there | - |
| **2014-2026** | VicRoads Traffic Signal Volume Data, Jan 2014 - Nov 2026 | 2014-2023 / 2024 / Jan 2025 - Nov 2026 |

## Quick start

Python 3.11 or later. From the repository root:

```bash
pip install -r Assignment_2B/requirements.txt
cd Assignment_2B
python research/prepare_data.py                       # the merged dataset -> research/cache/traffic_merged.npz
streamlit run gui/app.py                              # opens http://localhost:8501
```

Trained weights for every model in the tables below are committed in `outputs/weights/research/`, so the GUI
works without training. The GUI has three pages:

- **Route Guidance** (sidebar inputs): origin and destination SCATS sites (with intersection names), date
  (any held-out test day: 26-31 Oct 2006 or Jan 2025 - Nov 2026) and time (presets 03:00 / 08:00 / 17:00),
  prediction model (LSTM, GRU, STAEformer), the Part A search algorithm (A*, uniform-cost, greedy best-first, BFS, DFS, IDA*), the number of
  routes (1-5), and travel-time settings (speed limit, delay per intersection, which site's flow sets a road's time:
  end site B, start site A or the average of both, and flow per approach). **Find Routes** shows three tabs,
  so that the search and the prediction can be seen apart and then together:
  - **① Search only (Assignment A, no traffic):** the chosen Part A search run on road length alone, replayed step
    by step on the map (play / pause / step / speed): the intersections it expands, numbered in order, the roads it
    looks at, and the path it returns; then all six methods compared on the trip (path, length, intersections
    expanded, search nodes created, time). The expansions are recorded through the road graph the search reads
    (`routing_service.search_trace`); the Part A code is unchanged.
  - **② Traffic only (model):** the prediction on its own, as below, plus the slowest roads at that time.
  - **③ Fastest route (search + traffic):** the same search on predicted travel times; the routes on the map
    (described below) with the shortest-distance route from tab ① for comparison.

  The maps:
  - an **animated traffic map** (tab ②) (`gui/traffic_map.py`, deck.gl): every road drawn as two lanes, one per direction
    (each on its left-hand side), coloured by the speed the predicted traffic allows (green free-flowing, amber busy,
    red slow), with moving dots for the predicted vehicles (more dots = more vehicles, faster dots = faster
    traffic); pause, speed-up and layer toggles; hover a road for its vehicles/h, speed and time;
  - the up to five routes (tab ③; blue = chosen, grey = alternatives, with their times), and as a dashed purple line
    the **shortest route by distance**, i.e. what the Assignment A search finds without traffic, with a plain
    sentence saying how much longer it would take in the predicted traffic (or that it is also the fastest);
  - travel time, distance, the **delay from traffic** (vs the same route on empty roads), turn-by-turn directions
    with each road's speed in words, a "How does TBRGS choose a route?" explainer, and the tables (all routes,
    travel time of each road) in expanders. Other models can be compared side by side.
- **Traffic Forecast:** the same animated map for any held-out time and horizon (15-60 min ahead), the chosen
  site ringed, and that site's history and next four predictions against what was observed.
- **Model Evaluation:** the recorded test MAE / RMSE / MAPE of every model by horizon for either test period
  (26-31 Oct 2006, 2025-2026, or both), next to the same models trained on one period's data only, with charts,
  training curves, and predicted vs actual for a sample time.

Defaults (origin 2000, destination 3002, 5 routes, A*, 60 km/h, 30 s, model, date and time) are read from
`gui/config.json` and `gui/replay.json`; **Save these settings as defaults** in the sidebar writes them back.

## Folder structure

```
Assignment_2B/
├── data/          provided 2006 data -> site totals (make_oct2006.py), 2014-2026 VicRoads data (filter_sites.py, make_site_totals.py)
├── research/      prepare_data.py (gaps, scaling, distance graph), train.py (all models), feature code, experiment log
├── core/          travel_time.py (flow -> speed -> time), coordinate correction (coords_mapping.py, sites_aligned.json)
├── gui/           app.py (Streamlit GUI), services/ (data, models, routing, metrics), config.json, replay.json
│                  tbrgs/ + train.py: the first prototype (LSTM/GRU/CNN on 2006 approach averages), `streamlit run gui/app.py -- --prototype`
├── tests/         23 pytest scenario files (39 checks) and the test report (tests/README.md)
├── outputs/       weights/research/*.pt and logs/research/*_metrics.json for every trained model
└── docs/          report material, insights, Part C notes
```

## 1. Data processing

```bash
python data/make_oct2006.py "data/Scats Data October 2006.xls" data/site_totals_15min_oct2006.csv.gz
python research/prepare_data.py                        # merged dataset -> research/cache/traffic_merged.npz
python research/prepare_data.py --dataset oct2006      # optional: October 2006 alone (for comparison)
python research/prepare_data.py --dataset 2014_2026    # optional: 2014-2026 alone (for comparison)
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
- The 2014-2026 data comes from VicRoads' Traffic Signal Volume Data; see `data/README.md` for how it was
  downloaded and cleaned. No 15-minute data exists for 2007-2013 (Data Vic's volume data starts in 2014; for
  those years it only publishes yearly average traffic per road), so that stretch of the timeline is empty.
- **Merging** (`prepare_data.py --dataset merged`): both parts go on one 15-minute timeline, each processed
  exactly as on its own (same gap filling, from its own training period). A `period` array marks each step as
  October 2006, 2014-2026 or no data. Two things keep the two parts comparable:
  - **Scaling per period.** In 2006 ten sites counted only some of their approaches, so their totals are 34-60%
    of their 2014 totals (site 2825: 15,009 vs 44,054 vehicles a day). Each period is therefore scaled with its
    own per-site mean and spread (from its training days), and predictions are scaled back the same way.
  - **Windows stay inside one period.** A training or test window (3 h in, 1 h out) never spans the empty years.
- **Features for 2006.** The calendar and weather features cover 2006 too: day of week, Victorian public
  holidays (none in October 2006), school holidays (2006 terms 3 and 4; only 1 Oct was a holiday), COVID
  lockdowns (none), hourly rain and temperature (Open-Meteo, same source as 2014-2026), cyclical time, and MCG /
  Melbourne Park events (none in October 2006: the AFL season ended on 30 Sep, the Australian Open is in January).
  Features built from past traffic (same time last week and yesterday, 4-week average, changes, 24 h and 7-day
  rolling statistics) use whatever history exists; steps with no data are left out, and a feature with no data
  at all is set to 0, the scaled mean (e.g. the 4-week average in the first week of October 2006).

## 2. Models

`research/train.py` trains every model with the same masking and metrics. The main models (LSTM, GRU and
STAEformer, 3 seeds each, averaged per model by `research/ensemble.py`) are trained on the merged dataset:

```bash
F=ext+lag+wk4+diff+roll+cyc+event
python research/train.py --model lstm --dataset merged --features $F --epochs 80 --schedule cosine --val-stride 1 --patience 20 --seed 0 --tag final_s0
# ... the same for --model gru and --model staeformer, seeds 0-2, then:
python research/ensemble.py lstm_${F//+/-}_merged_final_s0 lstm_${F//+/-}_merged_final_s1 lstm_${F//+/-}_merged_final_s2 --name lstm_${F//+/-}_merged_final_ens3
```

For comparison the same models were also trained on each period alone (`--dataset oct2006 --features base`,
and `--dataset 2014_2026`).

Task: the last 12 steps (3 h) of flow at all 40 sites -> the next 4 steps (15, 30, 45, 60 min).
LSTM and GRU (`research/rnn_models.py`) share one network across sites; STAEformer (`research/more_models.py`)
attends over time and across the 40 sites. Graph WaveNet, STGCN, AGCRN, MTGNN, STID and gradient-boosted trees
were also compared (`research/README.md`, `research/EXPERIMENTS.md`).

## 3. Results (test MAE in vehicles per 15 minutes per site, observed values only)

**Main models, trained on the merged dataset** (3-seed ensembles; mean ± sd of the 3 seeds in brackets):

| Model | 26-31 Oct 2006 | 15 / 30 / 45 / 60 min | Jan 2025 - Nov 2026 | 15 / 30 / 45 / 60 min | Parameters |
|---|---|---|---|---|---|
| **STAEformer** | 22.21 (22.33 ± 0.18) | 21.00 / 21.84 / 22.59 / 23.41 | **23.51** (23.65 ± 0.03) | 22.51 / 23.29 / 23.85 / 24.41 | 1,253k |
| LSTM | **21.95** (22.04 ± 0.01) | 21.01 / 21.64 / 22.23 / 22.95 | 24.32 (24.45 ± 0.02) | 23.23 / 24.03 / 24.66 / 25.37 | 24k |
| GRU | 21.96 (22.06 ± 0.05) | 21.06 / 21.72 / 22.23 / 22.85 | 24.45 (24.59 ± 0.01) | 23.30 / 24.13 / 24.82 / 25.55 | 18k |

RMSE / MAPE: STAEformer 35.51 / 11.06% (2006) and 38.38 / 8.87% (2025-26); LSTM 35.10 / 9.98% and
39.91 / 9.27%; GRU 35.20 / 10.02% and 40.16 / 9.30%. STAEformer is the GUI's default: it is the most accurate on
2025-2026 and on both periods together (23.50); on the six October 2006 test days LSTM and GRU are slightly ahead.

**Compared with the same models trained on one period only, and with no-model baselines:**

| | 26-31 Oct 2006 | Jan 2025 - Nov 2026 |
|---|---|---|
| STAEformer / LSTM / GRU, merged dataset | 22.21 / 21.95 / 21.96 | 23.51 / 24.32 / 24.45 |
| STAEformer / LSTM / GRU, October 2006 only (flow + time of day; 3-seed ensembles) | 24.86 / 32.96 / 34.23 | - |
| STAEformer (3-seed ensemble) / LSTM / GRU, 2014-2026 only (same features) | - | 23.49 / 24.46 / 24.57 |
| Same slot last week (where last week was observed) | 35.30 | 46.83 |
| Last observed value | 55.71 | 58.74 |

Merging cuts the October 2006 error by a third for LSTM and GRU (more training data, and the 2006 days now get
the calendar, weather and traffic-history features) and costs nothing on 2025-2026.
Features = calendar and weather, same slot last week and yesterday, 4-week average, differences, rolling
statistics, cyclical time and MCG/Australian Open events. Graph WaveNet, STGCN, AGCRN, MTGNN, STID and trees were
compared on 2014-2026 (`research/EXPERIMENTS.md`). More tables: `docs/report_material.md`.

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
  the fastest route (the same as uniform-cost search). On 2000 -> 3002 at 08:00 on 26 Oct 2006 (merged
  STAEformer): A* and UCS 11.3 min (4 roads), greedy best-first also 11.3 min, BFS and IDA* 13.9 min (fewest
  roads, 3), DFS 24.4 min.

## 5. Tests

```bash
python -m pytest Assignment_2B/tests -q        # from the repository root: 39 checks in 23 scenario files
```

Results and the scenario table are in `tests/README.md` (39/39 passed, plus the prototype's 18 cases and the
Part A runner's 182 checks).

## Known limitations

- Distances are road distances between neighbouring sites only; travel time ignores turns and signal phasing
  beyond the flat 30 s, and one flow snapshot (the departure slot) is used for the whole trip.
- The approach counts come from the 2006 data; for 15 sites the 2006 file covers only 1-3 approaches.
- Graph WaveNet, STGCN and the trees were trained before the site-4266 position fix (they keep the graph they
  were trained with); LSTM, GRU and STAEformer do not use positions.
