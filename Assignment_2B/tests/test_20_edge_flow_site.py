"""TC20: the flow that sets the travel time of road A -> B can be the end site B's (assignment brief, default),
the start site A's (Traffic Flow to Travel Time Conversion guide) or the average of both."""
import pytest
from services.routing_service import edge_cost, routes


def flows_used(rows, column):
    return {(e["From"], e["To"]): e[column] for r in rows for e in r["edge_details"]}


def test_end_start_and_average_flow(graph, snapshot):
    peak = snapshot("08:00")                    # 375 vehicles/15 min at 2100, 0 at the other sites
    end = routes(graph, peak, 2000, 3002, 2, flow_site="end")
    start = routes(graph, peak, 2000, 3002, 2, flow_site="start")
    average = routes(graph, peak, 2000, 3002, 2, flow_site="average")
    assert routes(graph, peak, 2000, 3002, 2) == end                     # the brief's choice is the default
    assert flows_used(end, "B flow (veh/15 min)")[2000, 2100] == 375      # road into the busy junction
    assert flows_used(end, "B flow (veh/15 min)")[2100, 3002] == 0
    assert flows_used(start, "A flow (veh/15 min)")[2000, 2100] == 0      # road out of it instead
    assert flows_used(start, "A flow (veh/15 min)")[2100, 3002] == 375
    assert flows_used(average, "A/B average flow (veh/15 min)")[2000, 2100] == pytest.approx(187.5)
    assert flows_used(average, "A/B average flow (veh/15 min)")[2100, 3002] == pytest.approx(187.5)
    # the route cost is the sum of the chosen edge costs (2 km + 1 km via 2100)
    via = next(r for r in average if 2100 in r["site_ids"])
    assert via["travel_time_seconds"] == pytest.approx(edge_cost(2., 187.5) + edge_cost(1., 187.5))
    with pytest.raises(ValueError):
        routes(graph, peak, 2000, 3002, 1, flow_site="middle")
