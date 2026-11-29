"""Directed road snapshot and top-k routes: Yen's algorithm, where every shortest-path call is one of the
unmodified Part A tree searches (Assignment_2A/src/algos.py)."""
import heapq
import json
import math
import time
from itertools import pairwise

import pandas as pd
from Assignment_2A.src import algos
from Assignment_2B.core.travel_time import flow_to_speed, haversine_km, travel_time_seconds

from .data_service import Unavailable, artifact


class SearchLimit(ValueError):
    pass


# Part A methods: code -> (name, function in algos, looked up at call time). Every search takes (nodes, edges, origin, destinations), where nodes maps a
# site to (x, y) for the heuristics and edges[a][b] is the travel time in seconds.
ALGORITHMS = {
    "AS": ("A* search", "a_star_tree_search"),
    "CUS1": ("Uniform-cost search", "uniform_cost_tree_search"),
    "GBFS": ("Greedy best-first search", "greedy_best_first_tree_search"),
    "BFS": ("Breadth-first search", "breadth_first_tree_search"),
    "DFS": ("Depth-first search", "depth_first_tree_search"),
    "CUS2": ("IDA* (fewest moves)", "iterative_deepening_a_star"),
}

# Which predicted flow sets the travel time of road A -> B: code -> (name, column tag). The assignment brief uses
# the flow at the end site B; the Traffic Flow to Travel Time Conversion guide uses the starting site A.
FLOW_SITES = {
    "end": ("End site B (assignment brief)", "B"),
    "start": ("Start site A (conversion guide)", "A"),
    "average": ("Average of A and B", "A/B average"),
}


def search_positions(positions, speed_limit=60.0):
    """Site -> (x, y) in "seconds at the speed limit": local km times 3600 / speed_limit. The straight-line
    distance between two sites is then the time needed to drive it at the limit with no delay, a lower bound on
    any route's travel time (roads are at least as long, speeds at most the limit, delays are added), so the
    Part A heuristic stays admissible and A* still returns the fastest route."""
    if not positions:
        return {}
    lat0 = sum(lat for lat, _ in positions.values()) / len(positions)
    scale = 3600.0 / speed_limit
    return {s: ((lon * math.cos(math.radians(lat0)) * 111.320) * scale, (lat * 110.574) * scale)
            for s, (lat, lon) in positions.items()}


def read_graph(frame, sites):
    pos = sites.set_index("site_id")
    required = {"from_site", "to_site", "road_km"}
    if frame.empty or not required <= set(frame):
        raise ValueError("Expected a directed road edge list with road_km.")
    graph = {}
    for row in frame.itertuples():
        a, b, km = row.from_site, row.to_site, row.road_km
        if (a not in pos.index or b not in pos.index or a == b or (a, b) in graph
                or not isinstance(km, (float, int)) or not math.isfinite(km) or km <= 0):
            raise ValueError("Invalid or duplicate directed road edge.")
        geometry = None
        raw = getattr(row, "geometry", None)
        if pd.notna(raw):
            line = json.loads(raw)
            geometry = line["coordinates"]
            if (line.get("type") != "LineString" or len(geometry) < 2
                    or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in geometry)
                    or any(haversine_km(pos.at[s, "lat"], pos.at[s, "lon"], y, x) > 0.1
                           for s, (x, y) in [(a, geometry[0]), (b, geometry[-1])])):
                raise ValueError("Road geometry does not match the directed endpoints.")
        graph[int(a), int(b)] = (float(km), geometry)
    return graph


def road_graph(cfg, sites):
    path = artifact(cfg["roads"])
    return read_graph(pd.read_csv(path), sites)


def edge_cost(km, flow, speed_limit=60.0, delay=30.0):
    if not math.isfinite(km) or km <= 0 or not math.isfinite(flow) or flow < 0:
        raise ValueError("Distance must be positive and destination flow nonnegative and finite.")
    return travel_time_seconds(km, flow, speed_limit, delay)


def shortest(nodes, adjacency, origin, dest, search="uniform_cost_tree_search"):
    path, created = getattr(algos, search)(nodes, adjacency, origin, {dest})
    if path is None and created >= algos.MAX_NODES:
        raise SearchLimit("The Part A search reached its node limit. Search is incomplete.")
    return tuple(path) if path else None


def top_paths(nodes, edges, origin, dest, k, search="uniform_cost_tree_search"):
    adjacency = {s: {} for s in nodes}
    for (a, b), seconds in edges.items():
        adjacency[a][b] = seconds
    if not isinstance(nodes, dict):          # site ids only: no positions, so heuristics are 0
        nodes = {s: (0.0, 0.0) for s in nodes}
    first = shortest(nodes, adjacency, origin, dest, search)
    if first is None:
        return []
    accepted, seen, candidates = [first], {first}, []
    while len(accepted) < k:
        previous = accepted[-1]
        for i, spur in enumerate(previous[:-1]):
            root = previous[:i+1]
            blocked = {(p[i], p[i+1]) for p in accepted if len(p) > i+1 and p[:i+1] == root}
            removed = set(root[:-1])
            restricted = {a: {b: w for b, w in nbrs.items() if b not in removed and (a, b) not in blocked}
                          for a, nbrs in adjacency.items() if a not in removed}
            tail = shortest(nodes, restricted, spur, dest, search)
            if tail:
                path = root[:-1] + tail
                if path not in seen:
                    heapq.heappush(candidates, (sum(edges[e] for e in pairwise(path)), path))
                    seen.add(path)
        if not candidates:
            break
        accepted.append(heapq.heappop(candidates)[1])
    return sorted(accepted, key=lambda p: (sum(edges[e] for e in pairwise(p)), p))


def link_costs(graph, forecast, horizon=15, approaches=None, speed_limit=60.0, delay=30.0, flow_site="end"):
    """Travel time of every directed road A -> B under the predicted traffic, as routes() uses it.
    Returns (seconds, details, traffic): link -> seconds; link -> table row; link -> (flow per 15 min, km/h).
    The models predict each site's total flow (all approaches). With `approaches` (site -> number of approaches)
    a site's flow is divided by its number of approaches, i.e. the flow on one road, which is what the flow-speed
    curve describes; site totals are mostly above its capacity of 1500 veh/h in the daytime, which would give
    every road the same capped speed whatever the prediction. `flow_site` (FLOW_SITES) picks the flow of the
    end site B, the start site A or their average."""
    if flow_site not in FLOW_SITES:
        raise ValueError(f"Unknown flow site: {flow_site}")
    if not 0 < speed_limit <= 130 or not 0 <= delay <= 600:
        raise ValueError("Speed limit must be in (0, 130] km/h and the intersection delay in [0, 600] s.")
    if graph is None:
        raise Unavailable("Directed road graph unavailable.")
    flows = forecast.snapshot(horizon)
    site_flow = lambda s: float(flows[s]) / (approaches.get(s, 1) if approaches else 1)
    pick = {"end": lambda a, b: site_flow(b), "start": lambda a, b: site_flow(a),
            "average": lambda a, b: (site_flow(a) + site_flow(b)) / 2}[flow_site]
    column = f"{FLOW_SITES[flow_site][1]} flow{' per approach' if approaches else ''} (veh/15 min)"
    costs, details, traffic = {}, {}, {}
    for (a, b), (km, geometry) in graph.items():
        flow = pick(a, b)
        seconds = edge_cost(km, flow, speed_limit, delay)
        speed = flow_to_speed(4 * flow, speed_limit)
        costs[a, b], traffic[a, b] = seconds, (flow, speed)
        details[a, b] = {"From": a, "To": b, "Road km": km, column: flow, "Speed (km/h)": speed, "Seconds": seconds}
    return costs, details, traffic


def routes(graph, forecast, origin, destination, k, horizon=15, approaches=None, algorithm="CUS1",
           positions=None, speed_limit=60.0, delay=30.0, flow_site="end"):
    """Up to k fastest routes in the predicted traffic (link_costs). `algorithm` is a Part A method code
    (ALGORITHMS); `positions` (site -> (lat, lon)) feeds its heuristic."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown search algorithm: {algorithm}")
    if graph is None:
        raise Unavailable("Directed road graph unavailable.")
    if origin not in forecast.ids or destination not in forecast.ids:
        raise ValueError("Unknown origin or destination site.")
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("Select between 1 and 5 routes.")
    costs, details, _ = link_costs(graph, forecast, horizon, approaches, speed_limit, delay, flow_site)
    result = []
    name, search = ALGORITHMS[algorithm]
    nodes = search_positions(positions, speed_limit) or {s: (0.0, 0.0) for s in forecast.ids}
    for path in top_paths(nodes, costs, origin, destination, k, search):
        result.append(describe(graph, path, costs, details, speed_limit, delay)
                      | dict(model_id=forecast.model, dataset_id=forecast.dataset,
                             target_interval=forecast.interval(horizon), algorithm=f"{name} (Part A) + Yen top-k"))
    return result


def describe(graph, path, costs, details, speed_limit=60.0, delay=30.0):
    """One route: its roads, distance, travel time in the predicted traffic and with empty roads, map line."""
    edges = list(pairwise(path))
    rows = [details[e] for e in edges]
    geometry = [p for e in edges for p in graph[e][1]] if edges and all(graph[e][1] for e in edges) else None
    return dict(site_ids=path, edge_details=rows, distance_km=sum(r["Road km"] for r in rows),
                travel_time_seconds=sum(costs[e] for e in edges),
                free_flow_seconds=sum(edge_cost(graph[e][0], 0.0, speed_limit, delay) for e in edges),
                geometry=geometry, status="no travel" if len(path) == 1 else "ok")


def shortest_distance(graph, origin, destination, algorithm="AS", positions=None):
    """The route with the fewest road kilometres: the same Part A search on distance alone, i.e. what
    Assignment 2A finds without any traffic prediction. Positions are given in km, so the straight-line
    heuristic is a lower bound on road distance. None when there is no path."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown search algorithm: {algorithm}")
    sites = {s for link in graph for s in link}
    nodes = search_positions(positions, 3600.0) or {s: (0.0, 0.0) for s in sites}
    paths = top_paths(nodes, {e: km for e, (km, _) in graph.items()}, origin, destination, 1, ALGORITHMS[algorithm][1])
    return paths[0] if paths else None


class _Recorder(dict):
    """A road graph that records every intersection a Part A search expands: all six searches read a node's
    neighbours through edges.get (Assignment_2A/src/utils.get_sorted_neighbors), once per expansion, so the
    search code itself stays unmodified."""
    def __init__(self, data, limit):
        super().__init__(data)
        self.expanded, self.limit = [], limit

    def get(self, key, default=None):
        if len(self.expanded) < self.limit:
            self.expanded.append(key)
        return super().get(key, default)


def search_trace(graph, origin, destination, algorithm="AS", positions=None, limit=3000):
    """How a Part A search finds a path on the road network by distance alone (no traffic): the intersections it
    expands, in order (up to `limit`), the search nodes it created, the path it returns and that path's road km."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown search algorithm: {algorithm}")
    name, function = ALGORITHMS[algorithm]
    sites = {s for link in graph for s in link}
    nodes = search_positions(positions, 3600.0) or {s: (0.0, 0.0) for s in sites}     # km: straight line <= road
    adjacency = {s: {} for s in nodes}
    for (a, b), (km, _) in graph.items():
        adjacency[a][b] = km
    recorder = _Recorder(adjacency, limit)
    start = time.perf_counter()
    path, created = getattr(algos, function)(nodes, recorder, origin, {destination})
    elapsed = (time.perf_counter() - start) * 1000
    path = tuple(path) if path else None
    return dict(algorithm=name, code=algorithm, path=path, expanded=recorder.expanded, created=created, ms=elapsed,
                truncated=len(recorder.expanded) >= limit,
                distance_km=sum(graph[e][0] for e in pairwise(path)) if path else None)
