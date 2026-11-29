"""Add the street shape of every road link to research/external/road_edges.csv, so the GUI draws routes along
the roads instead of straight lines between sites.

For each directed link A -> B already in road_edges.csv (made by road_graph.py) it takes the shortest drivable
route on the OpenStreetMap network between the two sites (the same route road_graph.py measured road_km on;
one-way streets respected) and stores its points as a GeoJSON LineString in a new `geometry` column, in
[longitude, latitude] order, starting exactly at site A and ending exactly at site B. The link list and road_km
are not changed, so routing results stay the same; only the map drawing changes.

Needs osmnx (pip install osmnx). The network is downloaded once and cached in research/cache/boroondara_drive.graphml.
Usage (from Assignment_2B/): python research/road_geometry.py
"""
import json
import pathlib

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from road_graph import SITES, OUT, haversine_m, load_network

EDGES = OUT / "road_edges.csv"


def route_points(g, path):
    """[lon, lat] points along a node path, following each OSM edge's curve where it has one."""
    pts = [[g.nodes[path[0]]["x"], g.nodes[path[0]]["y"]]]
    for u, v in zip(path, path[1:]):
        data = min(g.get_edge_data(u, v).values(), key=lambda e: e.get("length", np.inf))
        if "geometry" in data:
            coords = [list(c) for c in data["geometry"].coords]
            if haversine_m(coords[0][1], coords[0][0], g.nodes[u]["y"], g.nodes[u]["x"]) > 1:
                coords = coords[::-1]                      # stored in the other direction
            pts.extend(coords[1:])
        else:
            pts.append([g.nodes[v]["x"], g.nodes[v]["y"]])
    return pts


def main():
    sites = pd.DataFrame(json.load(open(SITES))).set_index("site")
    g = load_network(sites.lat.to_numpy(), sites.lon.to_numpy())
    node = dict(zip(sites.index, ox.distance.nearest_nodes(g, sites.lon.to_numpy(), sites.lat.to_numpy())))
    edges = pd.read_csv(EDGES).drop(columns="geometry", errors="ignore")
    shapes, gaps = [], []
    for a, b, km in edges[["from_site", "to_site", "road_km"]].itertuples(index=False):
        path = nx.shortest_path(g, node[a], node[b], weight="length")
        pts = [[sites.lon[a], sites.lat[a]]] + route_points(g, path) + [[sites.lon[b], sites.lat[b]]]
        shapes.append(json.dumps({"type": "LineString", "coordinates": [[round(x, 6), round(y, 6)] for x, y in pts]}))
        length = sum(haversine_m(p[1], p[0], q[1], q[0]) for p, q in zip(pts, pts[1:])) / 1000
        gaps.append(abs(length - km))
    edges["geometry"] = shapes
    edges.to_csv(EDGES, index=False)
    gaps = np.array(gaps)
    print(f"{EDGES}: geometry for {len(edges)} links | drawn length vs road_km: median diff {np.median(gaps)*1000:.0f} m, "
          f"max {gaps.max()*1000:.0f} m")


if __name__ == "__main__":
    main()
