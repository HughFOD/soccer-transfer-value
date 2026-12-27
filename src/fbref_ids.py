"""Players FBref lists under two ids: src/fbref_ids.json maps the other id to the one we use, set by hand."""
import json
from pathlib import Path

SAME = {k: v[0] for k, v in json.load(open(Path(__file__).with_name("fbref_ids.json"))).items()}


def one_id(ids):
    """A column of FBref ids with every known second id replaced."""
    return ids.replace(SAME)
