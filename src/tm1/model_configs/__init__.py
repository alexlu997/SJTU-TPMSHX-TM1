from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent

def load_shanghai_baseline() -> dict[str, Any]:
    path = _THIS_DIR / "shanghai_baseline.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

__all__ = ["load_shanghai_baseline"]
