# Report material: Assignment 2B (TBRGS)

Facts, tables and wording for the report, from the final runs of 29 November 2026. Every number here comes from a
file in the repository (named next to it). Unless stated otherwise, errors are in **vehicles per 15 minutes per
site**, counted on observed values only, and averaged over the four horizons (15, 30, 45, 60 min).

Report sections (brief): Instructions, Introduction, Features / Bugs / Missing, Testing, Insights, Research,
Conclusion, Acknowledgements, References. 8-10 pages without the cover page and table of contents; cover signed by
everyone, with a contribution statement; file named by Team ID.

## 1. Instructions (how to run)

```bash
pip install -r Assignment_2B/requirements.txt
cd Assignment_2B
python research/prepare_data.py          # builds research/cache/traffic_merged.npz from the two committed CSVs
streamlit run gui/app.py                 # http://localhost:8501
python -m pytest tests -q                # from Assignment_2B/.. : python -m pytest Assignment_2B/tests -q
```

Trained weights for every model are committed (`outputs/weights/research/`), so the GUI needs no training. Defaults
(origin, destination, number of routes, search algorithm, speed limit, intersection delay, which site's flow sets
a road's time, model, date and time) live in `gui/config.json` and `gui/replay.json`, and the sidebar button
"Save these settings as defaults" writes them back.

## 2. Introduction: what the system does

1. **Data:** the assignment's October 2006 SCATS counts and VicRoads' 2014-2026 counts for the same 40
   Boroondara intersections, joined into one 15-minute timeline.
2. **Prediction:** LSTM, GRU and STAEformer (a spatio-temporal transformer) predict the flow at all 40 sites
   15, 30, 45 and 60 minutes ahead, from the last 3 hours of flow plus calendar, weather and event features.
3. **Travel time:** for each road A -> B, a predicted flow is turned into a speed with the flow-speed curve of the
   Traffic Flow to Travel Time Conversion guide (capped at 60 km/h), and time = road distance / speed + 30 s
   for the intersection.
4. **Routes:** Yen's algorithm returns up to five fastest routes; every shortest-path call inside it is one of
   the unmodified Part A tree searches (A*, uniform-cost, greedy best-first, BFS, DFS, IDA*).
5. **GUI** (Streamlit): Route Guidance, Traffic Forecast and Model Evaluation pages (section 6b).

## 3. Data processing

**October 2006 file** (`data/make_oct2006.py`, test TC17):

- `Scats Data October 2006.xls` has one row per site **approach** per day: 4,192 rows. The approaches of a site
  are summed into one total per 15 minutes: 1,210 site-days for 40 sites (30 site-days are absent from the
  file). No vehicle is lost or added (checked in TC17).
- Approaches counted per site: 1 approach at 2 sites, 2 at 3, 3 at 10, 4 at 24, 6 at 1.
- Dates carry a stray 00:15 time and are cut to the day.
- Positions: the file's coordinates are shifted from the real intersections by about (+0.0015, +0.0013)
  degrees (checked on 3 reference sites, agreeing within about 3 m), and one approach of site 4266 has (0, 0),
  which put the site in the Indian Ocean. Corrected positions are in `core/sites_aligned.json`.
- Intersection names for the GUI come from the approach descriptions (`data/site_names.csv`).

**2014-2026** (`data/README.md`): VicRoads Traffic Signal Volume Data (Data Vic), filtered to the same 40 sites,
detectors summed per site. **No 15-minute data exists for 2007-2013:** Data Vic's volume dataset starts in
2014, and for earlier years Data Vic only has yearly average daily traffic per road segment, which cannot be
used for 15-minute forecasting.

**One timeline** (`research/prepare_data.py`, default `--dataset merged`; test TC21):

| Part | 15-min steps | Observed | Train / validate / test |
|---|---:|---:|---|
| October 2006 | 2,976 | 97.6% | 1-21 / 22-25 / 26-31 Oct 2006 |
| Nov 2006 - Dec 2013 (no data; plus 29 empty days before 1 Oct 2006) | 254,112 | - | - |
| 2014 - 16 Nov 2026 | 451,488 | 97.7% | 2014-2023 / 2024 / 2025-2026 |

- Gaps of up to 1 hour are interpolated; longer gaps use the site's weekday x time-of-day average from its own
  part's training days. Loss and metrics only count observed values.
- **Why each part is scaled separately:** the same site is not counted the same way in both parts. Comparing the
  median weekday daily total of October 2006 with October 2014, 30 sites agree (median ratio 0.94), but 10 sites
  read only 34-60% of their 2014 level, mostly because the 2006 file counts only some of their approaches:

  | Approaches counted in 2006 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | Median 2006 / 2014 daily total | 0.40 | 0.60 | 0.94 | 0.99 |

  Example: site 2825, 15,009 vehicles a day in October 2006 against 44,054 in October 2014. Each part is
  therefore standardised with its own per-site mean and spread (from its training days) and predictions are
  scaled back the same way; joined raw, those sites would look as if traffic doubled overnight in 2014.
- Training and test windows (3 h of input, 1 h of targets) always lie inside one part, never across the gap.
- **Features**, the same for both parts where the data exists:
  - calendar: day of week, Victorian public holidays (none in October 2006), school holidays (2006 terms 3
    and 4: only 1 Oct 2006 was a holiday), COVID lockdowns (none in 2006), cyclical time of day / week / year;
  - weather: hourly rain and temperature for Boroondara (Open-Meteo archive, which covers 2006 as well);
  - events: AFL crowds at the MCG, cricket at the MCG, the Australian Open (none in October 2006: the AFL season
    ended on 30 September, the Australian Open is in January);
  - from past traffic: same slot last week and yesterday, 4-week average of the slot, step change and change
    vs last week, 24-hour and 7-day rolling mean / spread. Where that history falls in the empty years (e.g. the
    4-week average in early October 2006) only the steps with data count, and a feature with no data at all is
    set to 0, the scaled mean.

## 4. Models

| Model | What it is | Parameters | Input |
|---|---|---:|---|
| LSTM | one LSTM shared by all 40 sites, 4 outputs | 23,812 | 26 channels x 12 steps per site |
| GRU | the same with a GRU | 17,924 | the same |
| STAEformer | transformer over time and across the 40 sites, with learned site and time embeddings | 1,253,452 | the same |

Training (`research/train.py`, same for all): Adam, learning rate 1e-3 with 1 epoch of warm-up and cosine decay,
80 epochs of 60,000 random training windows, batch 64, masked MAE loss, the epoch with the best validation MAE
kept. Each model is trained with 3 seeds and the three are averaged (`research/ensemble.py`).

## 5. Results (test MAE)

**Main models, trained on the merged dataset** (3-seed ensembles; seeds mean ± sd in brackets):

| Model | 26-31 Oct 2006 | 15 / 30 / 45 / 60 min | 2025-2026 | 15 / 30 / 45 / 60 min | RMSE (2006 / 2025-26) | MAPE (2006 / 2025-26) |
|---|---|---|---|---|---|---|
| STAEformer | 22.21 (22.33 ± 0.18) | 21.00 / 21.84 / 22.59 / 23.41 | **23.51** (23.65 ± 0.03) | 22.51 / 23.29 / 23.85 / 24.41 | 35.51 / 38.38 | 11.06% / 8.87% |
| LSTM | **21.95** (22.04 ± 0.01) | 21.01 / 21.64 / 22.23 / 22.95 | **24.32** (24.45 ± 0.02) | 23.23 / 24.03 / 24.66 / 25.37 | 35.10 / 39.91 | 9.98% / 9.27% |
| GRU | **21.96** (22.06 ± 0.05) | 21.06 / 21.72 / 22.23 / 22.85 | **24.45** (24.59 ± 0.01) | 23.30 / 24.13 / 24.82 / 25.55 | 35.20 / 40.16 | 10.02% / 9.30% |

**Against the same models trained on one part only, and no-model baselines:**

| | 26-31 Oct 2006 | 2025-2026 |
|---|---|---|
| STAEformer, merged | 22.21 | 23.51 |
| LSTM, merged | 21.95 | 24.32 |
| GRU, merged | 21.96 | 24.45 |
| STAEformer, October 2006 only (flow + time of day) | 24.86 | - |
| LSTM, October 2006 only | 32.96 | - |
| GRU, October 2006 only | 34.23 | - |
| STAEformer, 2014-2026 only (same features) | - | 23.49 |
| LSTM, 2014-2026 only (same features, seed 0) | - | 24.46 |
| GRU, 2014-2026 only (same features, seed 0) | - | 24.57 |
| Same slot last week (no model; where last week was observed) | 35.30 | 46.83 |
| Last observed value (no model) | 55.71 | 58.74 |

Sources: `outputs/logs/research/*_metrics.json` (keys `test_oct2006`, `test_2025_2026`, `test_merged`).

What the tables show:

- **Merging helps the assignment period most.** Trained on the 2006 file alone, a model has three weeks of
  examples and only flow and time of day; merged, it learns from ten more years and gets the calendar, weather
  and traffic-history features. The October 2006 test error falls from 32.96 to 21.95 for LSTM and from 34.23 to
  21.96 for GRU.
- **It does not cost the 2014-2026 period anything:** 24.32 vs 24.46 (LSTM), 24.45 vs 24.57 (GRU).
- **STAEformer is the most accurate on 2025-2026 (23.51) and on both periods together (23.50), so it is the GUI's default.** On the six October 2006 test days LSTM and GRU are slightly better (21.95 / 21.96 vs 22.21); with only 573 test windows that gap is small (STAEformer's own seeds differ by 0.18 there). Merging cuts STAEformer's October 2006 error from 24.86 to 22.21 and leaves its 2025-2026 error where it was (23.51 vs 23.49).
- **Error grows with the horizon**, but slowly: LSTM on October 2006 goes from 21.0 at 15 minutes to 22.9 at 60
  minutes, while the last-value baseline goes from 33.7 to 78.1, because the models also know the usual pattern
  for that time of day and week.
- The three seeds of each model agree closely (sd 0.01-0.05), and averaging them lowers the error by about 0.1.

Earlier experiments on 2014-2026 (`research/EXPERIMENTS.md`), useful for the comparison section:

| Model, flow + time of day only, 2025-2026 test | MAE |
|---|---|
| STAEformer | 28.30 |
| Graph WaveNet | 28.70 |
| AGCRN | 28.88 |
| STGCN | 29.79 |
| MTGNN | 29.86 |
| STID | 31.05 |
| LSTM / GRU | 34.42 / 34.47 |

Adding the features took STAEformer from 28.30 to 23.49 and LSTM / GRU from about 34.4 to about 24.5: the
features (above all same slot last week / yesterday and the 4-week average) matter more than the architecture.

## 6. Route guidance (Part A + B integration)

- **Graph:** 374 directed road links between neighbouring SCATS sites, with road distances and street shapes
  from OpenStreetMap (`research/road_graph.py`, `research/road_geometry.py`), so the map draws routes along streets.
- **Edge cost A -> B:** predicted flow for the departure slot x 4 = veh/h -> speed from the flow-speed curve
  (A = -1.4648, B = 93.75, under-capacity branch, capped at the speed limit) -> time = distance / speed + 30 s.
- **Which flow:** the brief says the flow at the end site B, the conversion guide the start site A. The GUI offers
  B (default), A, or their average (`"edge_flow"` in `gui/config.json`; test TC20).
- **Flow per approach:** the models predict a site's total over all its approaches, but the curve describes one
  road. In the daytime 76-82% of site totals are above the curve's capacity (1500 veh/h), which would give every
  road the same 32 km/h whatever the prediction. Divided by the site's number of approaches, 84-92% of daytime
  flows fall where the flow sets the speed (test TC19).
- **Search:** Yen's k-shortest simple paths, each shortest-path call one of the Part A searches. Site positions
  are given to the searches in "seconds at the speed limit", so the straight-line heuristic never overestimates
  the travel time and A* returns the fastest route.

Route runs, 2000 (Warrigal Rd / Toorak Rd) -> 3002 (Barkers Rd / Denmark St), merged STAEformer ensemble
(top-5 routes, `routing_service.routes`, flow per approach on, end-site flow):

| Departure | A* / uniform-cost | Greedy best-first | BFS / IDA* (fewest roads) | DFS |
|---|---|---|---|---|
| 26 Oct 2006 03:00 | 10.1 min, 4 roads, 8.10 km | 10.1 min | 12.6 min, 3 roads, 11.10 km | 21.5 min, 7 roads, 17.96 km |
| 26 Oct 2006 08:00 | 11.3 min | 11.3 min | 13.9 min | 24.4 min |
| 26 Oct 2006 17:00 | 11.2 min | 11.2 min | 13.7 min | 24.0 min |
| 4 Mar 2025 08:00 | 11.3 min | 11.3 min | 16.0 min | 25.2 min |

- A* and uniform-cost search return the same five routes (11.3 / 11.9 / 11.9 / 12.1 / 12.2 min at 08:00), as
  they must with an admissible heuristic; A* expands fewer nodes (0.01 s vs 0.10 s for the five routes).
- Greedy best-first finds the same fastest route here but is not guaranteed to: its 3rd-5th routes differ
  (12.1 / 12.2 / 12.5 min). BFS and IDA* minimise the number of roads, not time; DFS returns the first deep path.
- The fastest route is 2000 -> 3812 -> 4040 -> 4266 -> 3002 at every time: the morning peak adds 1.2 minutes to
  the 03:00 time, because most roads stay below the flow-speed curve's capacity.
- Which flow sets a road's time, 26 Oct 2006 08:00: end site B 11.3 min, start site A 12.0 min, average of the
  two 11.5 min (same route).

**Does the traffic prediction change the route?** Over all 1,560 origin-destination pairs of the 40 sites
(merged STAEformer, 26 Oct 2006), the fastest route in the predicted traffic is **not** the shortest route by
distance for 401 trips at 08:00 (26%) and 390 at 17:00. Largest differences:

| Trip (departing 08:00, 26 Oct 2006) | Fastest in predicted traffic | Shortest by distance, in that traffic |
|---|---|---|
| 970 Warrigal Rd / High Street Rd -> 2825 Burke Rd / Eastern Fwy | 14.5 min, 11.86 km | 17.7 min, 11.21 km (+3.2 min) |
| 970 Warrigal Rd / High Street Rd -> 4030 Burke Rd / Doncaster Rd | 12.1 min, 10.86 km | 14.8 min, 10.00 km (+2.7 min) |
| 970 Warrigal Rd / High Street Rd -> 2827 Bulleen Rd / Eastern Fwy off-ramp | 13.4 min, 11.92 km | 15.9 min, 11.53 km (+2.6 min) |
| 4063 Balwyn Rd / Whitehorse Rd -> 2825 Burke Rd / Eastern Fwy | 7.2 min, 4.94 km | 9.6 min, 4.87 km (+2.4 min) |

(970 -> 2825 at 08:00 is a good GUI demonstration: the purple dashed shortest route and the blue fastest one differ.)

## 6b. The GUI (screenshots in `docs/gui_screenshots/`)

- **Route Guidance** shows the two halves of the system apart, then together, in three tabs:
  ① **Search only**: the Assignment A search on road length alone (no traffic), replayed step by step (which
  intersections it expands, in order, the roads it looks at, the path it returns), with all six methods compared
  on the trip. For 2000 -> 3002: A* expands 15 intersections (132 search nodes), uniform-cost 728 (6,560), greedy
  best-first 4 (35), BFS 592 (5,137), DFS 7 (68), IDA* 78 (680); A* and UCS return the shortest path (8.10 km,
  4 roads), BFS and IDA* the fewest roads (11.10 km, 3), DFS a 24.04 km path, greedy best-first 8.10 km here.
  ② **Traffic only**: the model's prediction on the animated map (below), with the slowest roads.
  ③ **Fastest route**: the search on predicted travel times.
  The sidebar asks three plain questions (where, when and which prediction, which Assignment A search). The
  **animated traffic map** shows every road as two lanes, one per direction, each
  on its left-hand side, coloured by the speed the predicted traffic allows (green free-flowing, amber busy, red
  slow), with moving dots for the predicted vehicles: more dots = more vehicles, faster dots = faster traffic (a
  lane holds flow x length / speed vehicles, one dot per 10). The routes lie on top (blue = chosen, grey =
  alternatives) and the **shortest route by distance**, what the Part A search finds without traffic, is a dashed
  purple line. Next to the map: travel time, distance, **delay from traffic** (vs the same route on empty roads),
  and one sentence comparing the fastest route with the shortest one; below it, turn-by-turn directions with each
  road's speed in words. Tables and formulas are in expanders, with a "How does TBRGS choose a route?" explainer.
- **Traffic Forecast:** the same animated map for any test time and horizon (15-60 min), the chosen site ringed,
  and that site's observed history with the four predictions.
- **Model Evaluation:** MAE / RMSE / MAPE by horizon for either test period, merged models next to the one-period
  models, charts, training curves and a sample prediction.
- Point to make in the report: the Assignment A searches find the **shortest** path on a static graph; TBRGS gives
  them travel times from the **predicted traffic**, so the same searches return the **fastest** route for the
  departure time, and the GUI shows both side by side.

## 7. Testing

`tests/README.md` has the full table: 39 pytest checks in 23 scenario files, all passed, plus the
prototype's 18 cases and the Part A runner's 182 checks. Groups: data validation and processing (TC01, TC17,
TC21), forecast windows and model inference against the training code (TC02-TC05, TC18, TC22), evaluation
display (TC06), travel time and routing (TC07-TC13, TC19, TC20, real road graph in TC11), GUI pages driven
through Streamlit's AppTest (TC14-TC16, TC21). Still to do by hand: one manual pass in a browser (zoom/pan,
tooltips, picking an alternative route).

## 8. Features / bugs / missing

Features: all required (three models, GUI with input, parameter settings and visualisation, a configuration file
for defaults, up to five routes with travel times, the Part A searches), plus the extras in section 9.

Known limitations:
- One flow snapshot (the departure slot) is used for the whole trip; no turn penalties or signal phasing beyond
  the flat 30 s.
- Road links only join neighbouring SCATS sites.
- Approach counts come from the 2006 file; for 15 sites it covers only 1-3 approaches.
- No 15-minute data for 2007-2013; that stretch of the timeline is empty.
- The 2006 school term dates come from secondary sources (no official 2006 page exists any more).
- Graph WaveNet, STGCN and the tree models were trained before the site-4266 position fix.

## 9. Research beyond the brief

- 2014-2026 VicRoads data for the same 40 sites, merged with the assignment data on one timeline, with
  per-period scaling for the sites the 2006 file under-counts.
- A third model chosen by experiment: STAEformer, compared with Graph WaveNet, STGCN, AGCRN, MTGNN, STID and
  gradient-boosted trees.
- Feature engineering: calendar, weather, MCG / Australian Open events, traffic-history features; ablations in
  `research/EXPERIMENTS.md`.
- 3-seed ensembles.
- Real road distances and street shapes from OpenStreetMap; corrected site positions.
- Flow per approach, and the choice of start / end / average flow for travel time.
- All six Part A searches inside Yen's top-k, with a heuristic that stays admissible.

## 10. Open items for the team

- Tutor approval for STAEformer as the third model.
- Say in the report which flow sets a road's time (end site B by default) and why.
- Manual browser pass (section 7).
- Cover page with Team ID, signatures and the contribution statement; one member submits the zip.
