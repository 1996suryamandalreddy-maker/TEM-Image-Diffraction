"""Dashboard result bookkeeping (V3 fix). Every stored result carries the key of the inputs that produced it: case or
uploaded-file hash, part, pixel size / camera calibration, method, specimen field and the calibration files. A result is
shown only while the current inputs have the same key; a stale one is deleted, so numbers and plots from a previous
case, field, method or setting can never be displayed next to the current data. Pure Python (tested without Streamlit)."""
import hashlib
import json


def key(**inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]


def put(ss, kind, k, value):
    ss.setdefault("results", {})[kind] = (k, value)


def get(ss, kind, k):
    """The stored result of `kind` if it was made with key k; otherwise drop it and return None."""
    res = ss.setdefault("results", {})
    if kind in res and res[kind][0] != k:
        del res[kind]
    return res[kind][1] if kind in res else None


def invalidate_all(ss, current):
    """Remove every stored result whose key is not in `current` ({kind: key})."""
    res = ss.setdefault("results", {})
    for kind in list(res):
        if res[kind][0] != current.get(kind):
            del res[kind]
