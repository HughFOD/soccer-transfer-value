"""The day the Transfermarkt data was collected. Every "today" in the Transfermarkt features counts from here.

src/merge_tm.py writes data/raw/tm_snapshot.json when it loads a new pull; without that file it is the first pull, 16 Nov 2026."""
import json
from datetime import date
from pathlib import Path

_f = Path(__file__).resolve().parents[1] / "data/raw/tm_snapshot.json"
SNAPSHOT = date.fromisoformat(json.load(open(_f))["date"]) if _f.exists() else date(2026, 11, 16)
