"""TEM-view simulator access: batch dumps through Node.js (temctf/node/dump.mjs) and loaders.

dump(jobs, outdir) is checkpointed: jobs already in outdir/manifest.json are skipped, so long generations resume.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import config

DUMP = Path(__file__).with_name("node") / "dump.mjs"


def dump(jobs, outdir, chunk=40, verbose=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = load_manifest(outdir)
    todo = [j for j in jobs if j["id"] not in man]
    env = dict(os.environ, TEMVIEW_ROOT=str(config.TEMVIEW))
    for i in range(0, len(todo), chunk):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(todo[i:i + chunk], f)
            name = f.name
        r = subprocess.run([str(config.NODE), str(DUMP), name, str(outdir)], capture_output=True, text=True, env=env)
        os.unlink(name)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        if verbose:
            print(r.stdout.strip()[-500:])
    return load_manifest(outdir)


def load_manifest(outdir):
    p = Path(outdir) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load(outdir, job_id, man=None):
    """-> (meta, arrays): tem -> {'exit': complex (n,n), 'phase': (n,n)}; diff -> {'I': (n,n)}."""
    man = man or load_manifest(outdir)
    m = man[job_id]
    a = np.fromfile(Path(outdir) / f"{job_id}.bin", dtype="<f8")
    n = m["n"]
    a = a.reshape(m["nArrays"], n, n)
    if m["mode"] == "tem":
        return m, {"exit": a[0] + 1j * a[1], "phase": a[2]}
    return m, {"I": a[0]}


def transmission(phase, kV=200.0, strength=1.0):
    """TEM-view's transmission function (js/physics.js transmission): tanh-saturated phase, one-sided absorption."""
    def sigma(kV):  # interaction constant ratio used by TEM-view (sigmaOf); only the 200 kV case is needed here
        return 1.0
    c = 0.0032 * strength
    raw = phase * c
    mean = raw.mean()
    ph = 1.25 * np.tanh((raw - mean) / 1.25)
    amp = np.exp(-0.04 * np.maximum(0, raw - mean))
    return amp * np.exp(1j * ph)
