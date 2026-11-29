"""Helpers for the GUI tests: read the map data and the result card of an AppTest run."""
import json


def maps(app, kind):
    """The data sent to every map component of that kind: fastest, search, search-start."""
    sent = [json.loads(c.proto.json_args).get("data") or {} for c in app.get("component_instance")]
    return [m for m in sent if m.get("kind") == kind]


def card(app):
    """The big number on the result card (e.g. '4.0 min' or '3.00 km')."""
    return next(m.value for m in app.markdown if "class='big'" in m.value).split("class='big'>")[1].split("<")[0]


def text(app):
    """All markdown, captions and messages on the page, as one string."""
    parts = [e.value for group in (app.markdown, app.caption, app.info, app.success, app.warning) for e in group]
    return "\n".join(str(p) for p in parts)
