"""Provenance and reproducibility helpers (V3).

- sha256 of files / directory trees, and a stable hash of any JSON-serialisable configuration (`key_of`)
- atomic writes (write to a temporary file in the same folder, then os.replace): an interrupted run never leaves a
  half-written CSV / JSON / array that a later run would mistake for a finished result
- stable, independent seeds per (purpose, specimen, operation): `seed_for("diff-xyz", "au", 3, "lattice")`. Each
  quantity gets its own generator, so skipping or caching one step can never shift the random numbers of another
  (the V2 failure in scripts/s04_diff_fields.py)
- environment record (python, packages, node, platform)
"""
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_tree(root, pattern="**/*", exclude=("__pycache__", ".pytest_cache", ".ipynb_checkpoints")):
    """{relative path: sha256} for every file under root (sorted), skipping excluded folder names."""
    root = Path(root)
    out = {}
    for p in sorted(root.glob(pattern)):
        if p.is_file() and not any(e in p.parts for e in exclude):
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def digest(d):
    """One hash for a {name: hash} dict (order-independent)."""
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def key_of(obj, n=16):
    """Stable short hash of a JSON-serialisable object (configuration, job, row)."""
    s = json.dumps(obj, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def seed_for(*parts):
    """Deterministic 63-bit seed from labels, e.g. seed_for('v3-diff', 'au', 3, 'lattice'). Independent of call order."""
    h = hashlib.sha256(("|".join(map(str, parts))).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def rng_for(*parts):
    return np.random.default_rng(seed_for(*parts))


# ------------------------------------------------------------------ atomic writes
def _atomic(path, write_fn, mode="w", **open_kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with open(tmp, mode, **open_kw) as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def write_text(path, text):
    return _atomic(path, lambda f: f.write(text), "w", encoding="utf-8", newline="")


def write_json(path, obj, indent=1):
    return write_text(path, json.dumps(obj, indent=indent, default=_jsonable))


def write_csv(path, rows, keys=None):
    rows = list(rows)
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    def fn(f):
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return _atomic(path, fn, "w", newline="", encoding="utf-8")


def write_bytes(path, data):
    return _atomic(path, lambda f: f.write(data), "wb")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ------------------------------------------------------------------ environment
def environment():
    pk = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "sklearn", "streamlit", "plotly", "torch", "nbconvert", "pytest"):
        try:
            m = __import__(name)
            pk[name] = getattr(m, "__version__", "?")
        except Exception:
            pk[name] = None
    from . import config
    node = None
    try:
        r = subprocess.run([str(config.NODE), "--version"], capture_output=True, text=True, timeout=20)
        node = r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        pass
    return dict(python=sys.version.split()[0], executable=Path(sys.executable).name, platform=platform.platform(),
                cpu_count=os.cpu_count(), packages=pk, node=node, node_path=config.NODE.name)
