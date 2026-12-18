"""TEM-view simulator access: batch dumps through Node.js (temctf/node/dump.mjs) and loaders.

V3 cache rules (reproducibility fix):
- every job gets a `job_key`: hash of its physical inputs (mode, specimen, stage, thickness, temperature, kV, fov,
  the SHA-256 of an XYZ structure's CONTENT - not its path), the TEM-view js tree hash and the dump script hash
- a job is reused only if the manifest holds the same id WITH the same key; an id whose key differs raises
  CacheMismatch (never silently reused, never silently relabelled): write the new job into a new versioned folder
- legacy (V2) manifest entries have no key: they are reused read-only and reported as 'legacy'
- the Node side writes <id>.bin and manifest.json atomically (temporary file + rename)
"""
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, provenance as pv

DUMP = Path(__file__).with_name("node") / "dump.mjs"
PHYS_KEYS = ("mode", "spec", "stage_nm", "thickness_nm", "temperature_K", "kV", "fov_nm")


class CacheMismatch(RuntimeError):
    pass


# Bump when temctf/node/dump.mjs changes what it computes (not for pure I/O changes such as atomic writes).
DUMP_PHYSICS_VERSION = 2


@lru_cache(maxsize=4)
def _engine_hash():
    js = config.TEMVIEW / "js"
    h = pv.digest(pv.sha256_tree(js)) if js.exists() else "missing"
    return pv.key_of(dict(temview_js=h, dump_physics=DUMP_PHYSICS_VERSION))


def job_key(job):
    phys = {k: job[k] for k in PHYS_KEYS if k in job}
    if job.get("xyz_file"):
        phys["xyz_sha256"] = pv.sha256_file(job["xyz_file"])
    return pv.key_of(dict(phys=phys, engine=_engine_hash()))


def plan(jobs, outdir):
    """-> (todo, reused, legacy); raises CacheMismatch for ids whose stored key differs."""
    man = load_manifest(outdir)
    todo, reused, legacy, bad = [], [], [], []
    for j in jobs:
        k = job_key(j)
        m = man.get(j["id"])
        b = Path(outdir) / f"{j['id']}.bin"
        complete = m is not None and b.exists() and b.stat().st_size == 8 * m.get("nArrays", 0) * m.get("n", 0) ** 2
        if m is None or not complete:
            if m is not None and "job_key" in m and m["job_key"] != k:
                bad.append(j["id"]); continue
            todo.append(dict(j, job_key=k))       # missing or truncated (interrupted) -> (re)generate
        elif "job_key" not in m:
            legacy.append(j["id"])
        elif m["job_key"] == k:
            reused.append(j["id"])
        else:
            bad.append(j["id"])
    if bad:
        raise CacheMismatch(f"{len(bad)} cached field(s) in {outdir} were made with different inputs: {bad[:5]} ... "
                            f"Use a new versioned output folder instead of overwriting.")
    return todo, reused, legacy


def dump(jobs, outdir, chunk=40, verbose=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    todo, reused, legacy = plan(jobs, outdir)
    if todo:
        config.require(config.NODE, "Node.js (node.exe)")
        config.require(config.TEMVIEW / "js" / "sim.js", "TEM-view simulator code")
    env = dict(os.environ, TEMVIEW_ROOT=str(config.TEMVIEW))
    for i in range(0, len(todo), chunk):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(todo[i:i + chunk], f)
            name = f.name
        try:
            r = subprocess.run([str(config.NODE), str(DUMP), name, str(outdir)], capture_output=True, text=True, env=env)
        finally:
            os.unlink(name)
        if r.returncode != 0:
            raise RuntimeError(f"simulator dump failed (exit {r.returncode}):\n{r.stderr[-3000:]}")
        if verbose:
            print(r.stdout.strip()[-500:])
    man = load_manifest(outdir)
    missing = [j["id"] for j in jobs if j["id"] not in man]
    if missing:
        raise RuntimeError(f"simulator did not produce {missing[:5]}")
    return man


def load_manifest(outdir):
    p = Path(outdir) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load(outdir, job_id, man=None):
    """-> (meta, arrays): tem -> {'exit': complex (n,n), 'phase': (n,n)}; diff -> {'I': (n,n)}."""
    man = man or load_manifest(outdir)
    m = man[job_id]
    a = np.fromfile(Path(outdir) / f"{job_id}.bin", dtype="<f8")
    n = m["n"]
    if a.size != m["nArrays"] * n * n:
        raise ValueError(f"{job_id}.bin has {a.size} values, manifest expects {m['nArrays'] * n * n} (truncated write?)")
    a = a.reshape(m["nArrays"], n, n)
    if m["mode"] == "tem":
        return m, {"exit": a[0] + 1j * a[1], "phase": a[2]}
    return m, {"I": a[0]}


def transmission(phase, kV=200.0, strength=1.0):
    """TEM-view's transmission function (js/physics.js transmission): tanh-saturated phase, one-sided absorption."""
    c = 0.0032 * strength
    raw = phase * c
    mean = raw.mean()
    ph = 1.25 * np.tanh((raw - mean) / 1.25)
    amp = np.exp(-0.04 * np.maximum(0, raw - mean))
    return amp * np.exp(1j * ph)
