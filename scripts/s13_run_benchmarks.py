"""Phase 4/5: all CTF benchmarks on independent data (resumable; skip finished rows).

    test split (240, held-out gold fields): ref, v1_blind, v2_blind, hybrid; v2_twin (every 2nd); v1_twin (every 12th)
    stress sets: dose, defocus, astig, specimen, imperf: v2_blind and hybrid; v1_blind on dose and defocus
    hybrid_wrongfield: the twin is handed a different field than the one imaged (must fall back to blind)
Usage: python scripts/s13_run_benchmarks.py [only-these-run-tags ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import bench

RUNS = [
    # (method, dataset, tag, opts, workers, threads, every)
    ("v2_blind", "test", None, {}, 14, 1, 1),
    ("v1_blind", "test", None, {}, 14, 1, 1),
    ("hybrid", "test", None, {}, 12, 1, 1),
    ("hybrid", "test", "hybrid_wrongfield", {"wrong_field": True}, 12, 1, 4),   # robustness: twin given another field
    ("ref", "test", None, {}, 8, 1, 1),
    ("v2_twin", "test", None, {}, 12, 1, 2),
    ("v1_twin", "test", None, {}, 12, 1, 12),
    ("v2_blind", "dose", None, {}, 14, 1, 1),
    ("hybrid", "dose", None, {}, 12, 1, 1),
    ("v1_blind", "dose", None, {}, 14, 1, 1),
    ("v2_blind", "defocus", None, {}, 14, 1, 1),
    # (the wide grid -450 ... +200 nm became the V2 default after this stress test; the narrow-grid runs are kept as
    #  results/bench/v2_blind_narrow__*.csv and v2_blind_wide__defocus.csv)
    ("hybrid", "defocus", None, {}, 12, 1, 1),
    ("v1_blind", "defocus", None, {}, 14, 1, 1),
    ("v2_blind", "astig", None, {}, 14, 1, 1),
    ("hybrid", "astig", None, {}, 12, 1, 1),
    ("v2_blind", "specimen", None, {}, 14, 1, 1),
    ("hybrid", "specimen", None, {}, 12, 1, 1),
    ("v2_blind", "imperf", None, {}, 14, 1, 1),
    ("hybrid", "imperf", None, {}, 12, 1, 1),
]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    for method, ds, tag, opts, w, t, every in RUNS:
        name = f"{tag or method}__{ds}"
        if only and name not in only and (tag or method) not in only:
            continue
        bench.run(method, ds, workers=w, threads=t, opts=opts, tag=tag, every=every)
