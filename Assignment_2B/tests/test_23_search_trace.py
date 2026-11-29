"""TC23: the search tab replays a Part A search on road length alone (no traffic). Recording the expansions does not
change what the unmodified Part A searches return, and the methods behave as expected on a small network."""
import pytest
from services import routing_service as routing

# fixture network (conftest): 2000 -> 2100 -> 3002 is 3.0 km, 2000 -> 2200 -> 3002 is 3.5 km


@pytest.mark.parametrize("code", list(routing.ALGORITHMS))
def test_trace_matches_unrecorded_search(graph, sites, code):
    positions = {int(r.site_id): (float(r.lat), float(r.lon)) for r in sites.itertuples()}
    trace = routing.search_trace(graph, 2000, 3002, code, positions)
    nodes = routing.search_positions(positions, 3600.0)
    km = {e: v[0] for e, v in graph.items()}
    plain = routing.top_paths(nodes, km, 2000, 3002, 1, routing.ALGORITHMS[code][1]) if code in ("AS", "CUS1") else None
    assert trace["expanded"][0] == 2000 and 3002 not in trace["expanded"]      # B is reached, never expanded
    assert trace["created"] >= len(trace["expanded"]) and trace["path"][0] == 2000 and trace["path"][-1] == 3002
    assert trace["distance_km"] == sum(graph[e][0] for e in zip(trace["path"], trace["path"][1:]))
    if plain:     # optimal methods: the shortest path by length, exactly what the plain search returns
        assert trace["path"] == plain[0] == (2000, 2100, 3002) and trace["distance_km"] == 3.0


def test_astar_expands_no_more_than_uniform_cost(graph, sites):
    positions = {int(r.site_id): (float(r.lat), float(r.lon)) for r in sites.itertuples()}
    astar, ucs = (routing.search_trace(graph, 2000, 3002, c, positions) for c in ("AS", "CUS1"))
    assert len(astar["expanded"]) <= len(ucs["expanded"]) and astar["path"] == ucs["path"]
    with pytest.raises(ValueError):
        routing.search_trace(graph, 2000, 3002, "XYZ", positions)
