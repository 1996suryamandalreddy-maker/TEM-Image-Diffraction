"""Phase 5: honest runtime and memory per image, measured serially on an otherwise idle machine.
Run with the venv python (torch is needed for the ML-guided variant):
    python scripts/s16_timing.py [N]
Methods: v2_blind (full wide grid), v2_blind + ML-guided window, hybrid (blind + twin refinement), v2_twin (global search);
threads: 1 and all cores (numpy/scipy FFT workers). Also reports GPU availability (none: CPU fallback is the only path).
Writes results/timing.json.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from temctf import config, datasets, methods, scoring


def gpu_info():
    try:
        import torch
        return dict(torch=torch.__version__, cuda=bool(torch.cuda.is_available()),
                    device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:  # torch is optional
        return dict(torch=None, cuda=False, note=str(e)[:80])


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rows = datasets.read("test")[:: max(1, 240 // N)][:N]
    imgs = [datasets.render(r) for r in rows]
    proc = psutil.Process()
    out = dict(cpu=dict(logical=psutil.cpu_count(), physical=psutil.cpu_count(False)), gpu=gpu_info(), n_images=len(rows), runs={})
    for name, kw in (("v2_blind", {}), ("v2_blind_ml_guided", {"ml_guided": True}), ("hybrid", {}), ("v2_twin", {})):
        M = methods.get("v2_blind" if name.startswith("v2_blind") else name, **kw)
        if name in ("v2_twin",):
            sub = list(zip(rows, imgs))[:6]                # slow: a subset is enough for timing
        else:
            sub = list(zip(rows, imgs))
        t, sc, rss = [], [], []
        for r, y in sub:
            t0 = time.perf_counter()
            o = M(y, r)
            t.append(time.perf_counter() - t0)
            sc.append(scoring.score_ctf(o, dict(defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])))
            rss.append(proc.memory_info().rss / 2**20)
        out["runs"][name] = dict(n=len(sub), sec_mean=round(float(np.mean(t)), 2), sec_median=round(float(np.median(t)), 2),
                                 sec_max=round(float(np.max(t)), 2), score=round(float(np.mean(sc)), 2), rss_MiB_max=round(float(max(rss)), 0))
        print(name, out["runs"][name], flush=True)
    json.dump(out, open(config.RESULTS / "timing.json", "w"), indent=1)
