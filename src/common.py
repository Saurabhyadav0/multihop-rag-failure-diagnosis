import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
RESULTS = ROOT / "results"
TYPES = ["inference_query", "comparison_query", "temporal_query", "null_query"]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def squash(text):
    return re.sub(r"\s+", " ", text).strip()
