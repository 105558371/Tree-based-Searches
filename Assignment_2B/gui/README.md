# TBRGS GUI

Run from `Assignment_2B/`: `streamlit run gui/app.py` (Python 3.11+, `pip install -r requirements.txt`).

| File | What it does |
|---|---|
| `app.py` | Entry point; calls `ui.render()` |
| `ui.py` | The three tabs: Fastest route, Shortest-path search, Model accuracy; the settings box |
| `traffic_map.py` | Builds the map data (lanes, cars, route, labels, search replay) |
| `map_component/index.html` | The map: a Streamlit component drawn with deck.gl, kept loaded between clicks |
| `services/` | `data_service` (caches, test days), `model_service` (forecasts), `routing_service` (travel times, top-k routes, search trace), `metrics_service` (test scores) |
| `config.json` | Defaults saved from the settings box (model, routes, Part A method, speed limit, delay, flow site) |
| `replay.json` | Dataset, cache and model paths |

The map needs an internet connection (deck.gl from unpkg, Esri basemap tiles).
