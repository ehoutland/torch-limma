import gzip
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
_NONFINITE = {"NA": np.nan, "NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}


def _is_numeric(v):
    if isinstance(v, list):
        return all(_is_numeric(e) for e in v)
    if isinstance(v, str):
        return v in _NONFINITE
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(v):
    if isinstance(v, list):
        return [_num(e) for e in v]
    return _NONFINITE.get(v, v) if isinstance(v, str) else float(v)


def _convert(v):
    if isinstance(v, dict):
        return {k: _convert(e) for k, e in v.items()}
    if isinstance(v, list) and v and _is_numeric(v):
        return np.array(_num(v), dtype=np.float64)
    if isinstance(v, list):
        return [_convert(e) for e in v]
    return v


def load_fixture(name):
    """Load tests/fixtures/data/<name>.json.gz; numeric lists become float64 arrays."""
    with gzip.open(DATA / f"{name}.json.gz", "rt") as f:
        return _convert(json.load(f))
