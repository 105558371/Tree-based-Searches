# Assignment 2B test execution report

**Latest run (29 November 2026, Linux, Python 3.12): 40 of 40 pytest checks passed across 24 scenario files
(TC01-TC24), 18 of 18 prototype cases passed (`gui/tests`, October 2006 data), and the Assignment 2A runner passed
182 of 182 checks.** Nothing was skipped: the real road graph (`research/external/road_edges.csv`), the research
cache and the October 2006 cache were all present.

| Evidence group | Passed | Failed | Skipped | What ran |
|---|---:|---:|---:|---|
| Offline service/data/routing checks | 21 | 0 | 0 | Controlled service/graph checks, TC01, TC06, TC19 (2), TC20 and TC23 (7) |
| Offline Streamlit GUI interactions | 4 | 0 | 0 | The real tabs and widgets with deterministic forecasts (TC14-TC16, TC24) |
| Real model inference, 2014-2026 models | 4 | 0 | 0 | LSTM, GRU, Graph WaveNet, three-seed STAEformer ensemble (TC03-TC05) |
| Real model inference, October 2006 models | 3 | 0 | 0 | LSTM, GRU and STAEformer trained on the assignment data (TC18) |
| October 2006 data processing | 1 | 0 | 0 | Provided spreadsheet -> site totals -> training cache (TC17) |
| Merged dataset (October 2006 + 2014-2026) | 3 | 0 | 0 | Merged timeline, per-period scaling, GUI inputs equal training inputs, GUI opens on it (TC21) |
| Real model inference, merged models | 3 | 0 | 0 | LSTM, GRU and STAEformer trained on the merged dataset, a 2006 and a 2025 window (TC22) |
| Real model plus road network | 1 | 0 | 0 | 2000 -> 3002 with a real forecast on the real directed road graph (TC11) |
| Prototype test cases (`gui/tests/run_tests.py`) | 18 | 0 | 0 | Data, LSTM/GRU/CNN training, routing and GUI on the October 2006 file |
| Existing Assignment 2A regression | 182 | 0 | 0 | Original runner and expected.csv |

Evidence: [JUnit XML](results/junit-20261129-185157.xml), [pytest console](results/all-20261129-185157.txt),
[prototype results](results/prototype-20261129-030054.csv), [Assignment 2A console](results/a2a-20261129-030054.txt).

## Reproduce (from the repository root)

```bash
pip install -r Assignment_2B/requirements.txt
python -m pytest Assignment_2B/tests -q -rs                    # all 40 checks (about 15 s)
python -m pytest Assignment_2B/tests -m "not integration" -q   # only the checks that need no model weights
(cd Assignment_2B/gui && python tests/run_tests.py)            # prototype cases (needs gui/data/Scats Data October 2006.xls and python train.py)
(cd Assignment_2A && PYTHONPATH=.. python src/run_tests.py)    # Assignment 2A regression
```

On Windows PowerShell set `$env:PYTHONPATH = (Resolve-Path .).Path` instead of `PYTHONPATH=..`. The real-data checks need
`research/cache/traffic_merged.npz` (`python research/prepare_data.py`), `research/cache/traffic.npz`
(`--dataset 2014_2026`) and `research/cache/traffic_oct2006.npz` (`--dataset oct2006`); without them they are
skipped, not failed.

| ID / executable file | Input and expected outcome | Method and actual result | Status |
|---|---|---|---|
| [TC01](test_01_data_validation.py) | Two unordered sites, 96 slots, invalid schema, duplicate rows and negative counts | Fixture sorted to 2000, 3002 and 23:45 mapped to V95. Real October catalog loaded. Research checkpoint rejected for 2006. | PASS |
| [TC02](test_02_forecast_window.py) | First/last valid windows, short history, misaligned time, masked past, modified future targets | Four correct interval boundaries. Invalid windows rejected. Inputs stayed identical after changing future and masked traffic. | PASS |
| [TC03](test_03_lstm_inference.py) | Saved LSTM on an observed held-out window | Strict CPU load, original LSTM architecture, two channels and four outputs for 40 ordered sites. Inverse-scaled values matched research predict. | PASS |
| [TC04](test_04_gru_inference.py) | Same real window, saved GRU | Confirmed GRU dispatch and original-unit agreement with research predict. | PASS |
| [TC05](test_05_third_model_inference.py) | Real Graph WaveNet and final ensemble, incompatible channels, missing member, invalid output | Strict Graph WaveNet matched research predict. Three member forecasts matched the manifest ensemble average. Incompatible dimensions, missing weights, NaNs and invalid output shapes were rejected. | 3 PASS |
| [TC06](test_06_model_evaluation.py) | Actual LSTM test JSON plus masked pairs (5,7), (20,16), excluded (0,500) | All four displayed RMSE values matched the JSON. Missing scores stayed missing. Sample MAE 3, RMSE √10 and MAPE 20%. | PASS |
| [TC07](test_07_travel_time_conversion.py) | 2 km with 0 or 375 vehicles per 15 min | Core returned 150 or 255 seconds according to end-site B. Reversing direction changed cost. Invalid distances and flows rejected. | PASS |
| [TC08](test_08_off_peak_routing.py) | Directed diamond, 03:00 low-flow fixture | Fastest 2000 → 2100 → 3002, 240 s. | PASS |
| [TC09](test_09_morning_peak_routing.py) | Same diamond, high 08:00 flow at 2100 | Fastest changed to 2000 → 2200 → 3002, 270 s. Alternative 345 s. | PASS |
| [TC10](test_10_evening_peak_routing.py) | 17:00 fixture with higher flows at 2200 and 3002 | Recalculated 2000 → 2100 → 3002, 292.5 s. | PASS |
| [TC11](test_11_valid_od.py) | 2000 → 3002 on fixture and real directed graph | Fixture endpoints and distance/time sums passed. Real model forecast on the real directed road graph gave a valid 2000 → 3002 route. | 2 PASS |
| [TC12](test_12_invalid_od.py) | Blank/unknown IDs, identical endpoints, reverse-only route, missing graph, UCS cap and duplicate edge | Distinct outcomes for invalid input, no travel, no path, unavailable, and incomplete search. | PASS |
| [TC13](test_13_top_k_routes.py) | Cyclic directed graph with tied costs, k=1 or 5, single path and invalid k | Unique simple paths and costs matched NetworkX exhaustive enumeration. Verified calls to original UCS and intact input edges. | PASS |
| [TC14](test_14_gui_route_guidance.py) | Fastest route tab (AppTest, controlled forecasts): open, 03:00, A = 2000, B = 3002, second route, swap, same place, 08:00 with site totals, a model without a checkpoint | Opens on the predicted traffic, no route; one lane per direction, the road into busy 2100 red. 03:00: 4.0 min / 3.00 km, arrive 03:04; the map data lights the route's roads in both directions (2000-2100-3002) and fits the trip; route 2 = 4.5 min via 2200 with its directions. Swap: no road route in that direction; same place: no travel. 08:00 with site totals: fastest 4.5 min via 2200, 'Avoids traffic'. At most one prediction per time and model. Unavailable model: message, empty map. | PASS |
| [TC15](test_15_gui_traffic_forecast.py) | Traffic view, GRU at 17:00 | One new prediction; intersections carry the fixture counts (10, 10, 385, 385); the road into busy 2200 is slower than the one into 2100; 'Traffic at 17:00' and the slowest roads shown; choosing A does not re-predict. | PASS |
| [TC16](test_16_gui_model_evaluation.py) | Model accuracy tab with temporary test JSON (MAE = horizon + 1) | Table rows per model with 16 / 31 / 46 / 61 and average 38.5; chart data 38.5 for both; 'most accurate' sentence. | PASS |
| [TC17](test_17_oct2006_data_processing.py) | Provided `Scats Data October 2006.xls` (4,192 approach rows) | `data/make_oct2006.py` gives 1,210 site-days for 40 sites; vehicle count unchanged; matches the committed CSV; all positions inside Boroondara (the (0, 0) row of 4266 dropped); the training cache holds the same counts in 15-minute steps. | PASS |
| [TC18](test_18_oct2006_models.py) | LSTM, GRU and STAEformer trained on 1-21 Oct 2006, a fully observed noon window on the held-out days | GUI forecast equals the network applied directly to the scaled input (rtol 1e-5); four steps for 40 sites; summed flow within 25% of the observed flow. | 3 PASS |
| [TC19](test_19_flow_per_approach.py) | 375 vehicles/15 min at a junction with 4 approaches | Edge cost uses 93.75/15 min per approach: speed below 60 but well above the 32 km/h capacity speed the site total gives; route faster than with totals; sites without an approach count keep their total. The map's lanes: the road into the busy junction gets more dots, a lower speed and red; lanes carry the road's centre line (the map draws each direction a fixed distance on screen to the left of its travel direction, with arrows). | 2 PASS |
| [TC20](test_20_edge_flow_site.py) | 375 vehicles/15 min at junction 2100, 0 elsewhere; road flow from the end site, the start site or their average | End site (default): 375 on 2000->2100, 0 on 2100->3002; start site: the reverse; average: 187.5 on both, and the route time is the sum of those edge costs; an unknown option is rejected. | PASS |
| [TC21](test_21_merged_dataset.py) | `traffic_merged.npz` against the two separate caches; site 2825 (one approach counted in 2006); the GUI with its default configuration | Each period holds exactly its dataset's times, flows and mask; Nov 2006 - Dec 2013 has no data; 2006 has weather and school holidays (only 1 Oct). 2006 scaling of 2825 is under half its 2014-2023 scaling. On a fully observed 31 Oct 2006 window the GUI's 26 input channels equal training's `batch()` (atol 1e-5), with the 4-week average built from the weeks that have data. Validation days and windows whose targets leave the data are rejected. The GUI has no dataset choice, offers the test days of both periods and the three merged models (STAEformer default), finds routes and evaluates by test period. | 3 PASS |
| [TC22](test_22_merged_models.py) | Seed 0 of LSTM, GRU and STAEformer trained on the merged dataset; fully observed windows 31 Oct 2006 17:00 and 8 Mar 2025 17:00 | Each run records test scores for both periods and for both together. GUI forecast equals `train.predict` on the same window (rtol 1e-4), with each period's own scaling; summed flow within 25% of the observed flow. | 3 PASS |
| [TC23](test_23_search_trace.py) | Small network (2000 -> 3002: 3.0 km via 2100, 3.5 km via 2200), all six Part A methods on road length | The recorded search returns exactly what the unrecorded search returns; expansions start at A, B is reached but not expanded; search nodes created >= expansions; A* and UCS return the 3.0 km path; A* expands no more than UCS; an unknown method is rejected. | 7 PASS |
| [TC24](test_24_gui_search_tab.py) | Shortest-path search tab: A = 2000, B = 3002, A* then DFS | Before a choice: the intersections map and 'no traffic'. The search map replays from 2000 and returns 2000 -> 2100 -> 3002, 3.00 km, with no traffic lanes; all six methods compared (all 3.0 km here); switching to DFS replays depth-first. | PASS |


**What changed since the 26 November run.** The directed road graph is now in the repository, so TC11's real
route runs (previously skipped). The GUI's main models are the LSTM and GRU with the best features and the
STAEformer ensemble; TC14-TC16 select them. Graph WaveNet uses the graph stored in its checkpoint (the site-4266
position fix changed the distance graph). The GUI now reproduces the scored models: its inputs use the
research gap filling except for a gap still open at the forecast time. TC17-TC19 cover the October 2006 data
and models and the per-approach flow used for travel time; TC20 the choice of end site, start site or average flow.
The GUI now has one dataset, October 2006 + 2014-2026 merged, and its main models are trained on it (TC21-TC22);
the GUI checks TC14-TC16 run on the 2014-2026 configuration (`"dataset"` in the GUI configuration) with
controlled forecasts, and TC21 checks the merged default.

## Manual browser checklist

| Desktop check | Status | Evidence |
|---|---|---|
| Zoom and pan the map, hover tooltips | NOT RUN yet: do once in a browser before submitting | Map layer payloads checked in TC14/TC15 |
| Select and highlight an alternative route | NOT RUN yet: do once in a browser before submitting | TC14 checks selection, map data and summary |
| Pick a 26-31 Oct 2006 date and find routes | Run in headless Chromium (Playwright), not by hand | `docs/gui_screenshots/2_fastest_route.png`, `3_search.png` |
