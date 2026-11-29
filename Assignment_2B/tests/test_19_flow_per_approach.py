"""TC19: edge travel time uses the destination's flow per approach. A site total is the sum of several
roads, so at a busy junction it would push every edge past the curve's capacity (1500 veh/h) and the
prediction would stop mattering; per approach it stays on the part of the curve where flow sets the speed."""
import pytest
from services.routing_service import routes
from Assignment_2B.core.travel_time import flow_to_speed


def test_per_approach_flow_keeps_predictions_in_play(graph, snapshot):
    peak = snapshot("08:00")                   # 375 vehicles/15 min at 2100 = 1500 veh/h, i.e. capacity
    approaches = {2000: 4, 2100: 4, 2200: 4, 3002: 4}
    totals = routes(graph, peak, 2000, 3002, 2)
    split = routes(graph, peak, 2000, 3002, 2, approaches=approaches)
    edge = next(r for r in split[0]["edge_details"] if r["To"] == 2100) if 2100 in split[0]["site_ids"] else \
        next(r for r in split[1]["edge_details"] if r["To"] == 2100)
    assert edge["B flow per approach (veh/15 min)"] == pytest.approx(375 / 4)
    assert edge["Speed (km/h)"] == pytest.approx(flow_to_speed(375)) and edge["Speed (km/h)"] < 60
    # with the site total the busy junction is at capacity (32 km/h); per approach it is much faster
    slow = next(r for r in totals for e in r["edge_details"] if e["To"] == 2100)
    assert min(e["Speed (km/h)"] for e in slow["edge_details"] if e["To"] == 2100) == pytest.approx(32, abs=0.1)
    assert split[0]["travel_time_seconds"] < totals[0]["travel_time_seconds"]
    # sites missing from the approach table keep their total (divide by 1)
    assert routes(graph, peak, 2000, 3002, 1, approaches={}) == routes(graph, peak, 2000, 3002, 1)


def test_map_lanes_show_predicted_traffic_both_ways(graph, snapshot, sites):
    """The animated map draws each direction of a road as its own lane, with more moving dots and a slower colour
    where more traffic is predicted."""
    from services import routing_service as routing
    from traffic_map import map_data
    costs, details, traffic = routing.link_costs(graph, snapshot("08:00"), approaches=None)
    links = {e: {"path": [[145.0, -37.8], [145.0, -37.81]], "kmh": traffic[e][1], "veh_h": 4 * traffic[e][0],
                 "km": graph[e][0], "minutes": costs[e] / 60, "label": str(e)} for e in graph}
    lanes = {(l["a"], l["b"]): l for l in map_data(sites, 2000, 3002, links=links)["lanes"]}
    busy, quiet = lanes[2000, 2100], lanes[2100, 3002]          # 375 vs 0 vehicles/15 min at the end site
    assert busy["dots"] > quiet["dots"] and busy["kmh"] < quiet["kmh"] and busy["colour"] == [234, 67, 53]
    # each lane is drawn on the road's centre line (the map offsets it to the left of travel on screen)
    assert busy["path"] == [[145.0, -37.8], [145.0, -37.81]] and busy["cum"][-1] > 1000
