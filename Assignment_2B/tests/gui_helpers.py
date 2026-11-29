"""Helpers for the GUI tests: read the maps (iframe pages) and metrics of an AppTest run."""
from traffic_map import read_data


def maps(app, kind):
    """The data of every map of that kind: fastest, search, search-start."""
    return [m for m in (read_data(f.proto.srcdoc) for f in app.get("iframe")) if m["kind"] == kind]


def card(app):
    """The big number on the result card (e.g. '4.0 min' or '3.00 km')."""
    return next(m.value for m in app.markdown if "class='big'" in m.value).split("class='big'>")[1].split("<")[0]


def text(app):
    """All markdown, captions and messages on the page, as one string."""
    parts = [e.value for group in (app.markdown, app.caption, app.info, app.success, app.warning) for e in group]
    return "\n".join(str(p) for p in parts)
