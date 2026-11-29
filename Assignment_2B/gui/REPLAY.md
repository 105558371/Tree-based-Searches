# TBRGS historical replay

Launch the three-page application from the repository root in PowerShell, using the project environment. The original GUI dependencies are already installed in this checkout. The additions are `holidays` for offline calendar preparation and `pytest` for the test suite.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r Assignment_2B/gui/requirements-gui.txt -r Assignment_2B/tests/requirements-test.txt
& $py -m streamlit run Assignment_2B/gui/app.py --server.address=127.0.0.1
```

On a fresh environment, install the existing `Assignment_2B/gui/requirements.txt` first. The original prototype and its existing tests are preserved. Its separate launch command is `& $py -m streamlit run Assignment_2B/gui/app.py -- --prototype`. Its documented demo and nearest-neighbour behavior apply only to that entry point.

## What each page uses

- **Route Guidance** uses the selected model's first output for the departure slot. Select up to five routes, swap the endpoints or compare model ETAs. Blue marks the selected route and gray marks alternatives. The panel lists the directed edges, destination counts, road kilometres, estimated speeds and seconds. The default map uses local coordinates. “Load online street map” enables the attributed street basemap.
- **Traffic Forecast** runs one CPU inference window on submission. Select a site or a horizon to inspect the same result. Map thresholds stay fixed across dates and models. Green represents fewer than 150 vehicles per site per 15 minutes, amber represents 150 to below 375, and red represents 375 or more. These are descriptive volume bands. The chart shows observed history and the predictions for the following slots. Missing observations appear as gaps.
- **Model Evaluation** reads final test JSON files and can replay one sample against recorded observations. The default comparison is the three assignment models (LSTM and GRU with the best features, the three-seed STAEformer ensemble) plus LSTM and GRU on flow and time only, which shows what the features add; Graph WaveNet is one click away. Advanced experiments include individual seed runs and evaluation-only boosted trees. Fold scores and tuning records use different protocols and are excluded. The October 2006 view exposes the older prototype grid CSV separately because that file lacks dataset provenance.

## Artifacts and configuration

`config.json` supplies existing origin, destination and route-count defaults. `replay.json` selects the dataset, model, forecast time, presets, default horizon and artifact search paths relative to the GUI directory. The initial research selection uses 08:00 on the first recorded held-out date. A selection change never writes either configuration file.

**Traffic cache.** The app reads an existing compatible research cache or the GUI-owned cache. To prepare the latter explicitly from local files, run the following once. The command requires the processed research CSV and the bundled hourly weather CSV. It uses the research filling, Gaussian adjacency and external feature routines. Publication refuses to replace an existing file. The ensemble also requires the local MCG events CSV.

```powershell
& $py -B Assignment_2B/gui/prepare_replay.py
```

This checkout's GUI cache covers 451,488 consecutive quarter-hours across 40 sites. Site 4266's position is fixed in `core/sites_aligned.json` (official location, `core/coord_overrides.json`); Graph WaveNet keeps the graph stored in its checkpoint, which it was trained with. The map labels use site IDs to avoid the conflicting names reported for some intersections.

**Road network.** `research/external/road_edges.csv` (374 directed links, listed in `replay.json`) is used; a copy in `gui/cache/road_edges.csv` also works. The required columns are `from_site,to_site,road_km`. Optional `geometry` is a quoted GeoJSON LineString in [longitude, latitude] order, from A to B, with endpoints within 100 m of the displayed sites. Plain edges appear dashed. Graph and weather downloads are unnecessary for normal startup.

**October 2006 dataset.** `data/make_oct2006.py` turns the provided spreadsheet into site totals and `research/prepare_data.py --dataset oct2006` builds `research/cache/traffic_oct2006.npz` (entry `traffic_oct2006` in `replay.json`). LSTM, GRU and STAEformer were trained on it with `research/train.py --dataset oct2006` (1-21 Oct train, 22-25 validate, 26-31 test; three seeds each). Selecting the dataset gives route guidance, forecasts and recorded scores for these models; only the held-out days 26-31 Oct can be replayed.

## Replay and routing assumptions

Times use the dataset's naive Australia/Melbourne wall clock. Every recorded day has 96 labeled slots, including DST transition days. No machine-timezone conversion occurs. At the forecast boundary 08:00, input history ends before 08:00. The +15 prediction covers 08:00–08:15 and +60 covers 08:45–09:00. Route departure at 08:00 uses +15.

Base models consume flow and time of day over 12 slots. Advanced final seeds also need four weeks of prior history. Scaling uses the original research training years. Inputs use the same gap filling as training (interpolation for gaps up to 1 hour, the weekday/slot profile for longer ones), so the GUI reproduces the evaluated models; only a gap still open at the forecast time is refilled from the profile, because its interpolation would have used the first observation after the cutoff. A wholly missing recent input window is unavailable. Actual traffic after the cutoff is used only for display. Archived weather and recorded AFL attendance in the advanced recipe make this a retrospective comparison. Recorded full-test scores retain their original preprocessing and observation mask.

The ensemble reconstructs all three final seeds from its saved manifest and averages their nonnegative predictions after per-site inverse scaling. The base checkpoint tests compare single-window outputs to the protected research batch/predict code on fully observed inputs. No training, tuning or full-period inference is part of startup, replay, or these tests.

For A→B, the adapter takes B's predicted 15-minute total (the assignment brief; `edge_flow` in `config.json` can instead use the start site A, as in the conversion guide, or the average of A and B), divides it by that site's number of approaches (`flow_per_approach` in `config.json`, approach counts from the 2006 data) and passes it to `core.travel_time.travel_time_seconds`, which multiplies by four for veh/h, applies the speed curve and adds one 30-second intersection delay per edge. Site totals are above the curve's 1500 veh/h capacity for 76-82% of daytime slots, which would give every road the same capped speed; per approach, 84-92% fall where the flow sets the speed. The same flow snapshot applies throughout the trip. Yen's spur search calls the original Part A uniform-cost tree search on directed graph copies. The node cap produces an incomplete-search message. Valid identical endpoints produce a zero-distance, zero-time result. Times shown are predictions. The constants follow Traffic Flow to Travel Time Conversion v1.0 (checked against the Canvas document). Tutor approval for the third model and measured travel-time validation remain outstanding.

The scenario matrix, commands and execution evidence are in [the test report](../tests/README.md).
