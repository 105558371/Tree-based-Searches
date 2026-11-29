"""TC24: the Shortest-path search tab: no traffic, a chosen Assignment A method, replayed on the map; every
method can be chosen and all six are compared on the trip."""
from gui_helpers import card, maps, text


def test_search_tab(ui):
    app, calls = ui
    assert maps(app, "search-start") and "no traffic" in text(app)
    app.selectbox(key="search_from").set_value(2000).run()
    app.selectbox(key="search_to").set_value(3002).run()
    shown = maps(app, "search")[0]
    assert shown["steps"][0]["site"] == 2000 and shown["path"] == [2000, 2100, 3002] and shown["distance"] == 3
    assert card(app) == "3.00 km" and not shown["lanes"]          # no traffic in the search
    compared = next(t.value for t in app.dataframe if "Intersections explored" in t.value)
    assert len(compared) == 6 and set(compared["Path length (km)"]) == {3.0}
    app.selectbox(key="search_method").set_value("DFS").run()
    assert maps(app, "search")[0]["algorithm"] == "Depth-first search" and "Depth-first" in text(app)
    assert not app.exception
