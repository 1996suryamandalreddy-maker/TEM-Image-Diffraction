"""CLI: python scripts/bench.py METHOD DATASET [--workers 8 --threads 2 --tag T --every N --limit N --opts JSON]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import bench

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method"); ap.add_argument("dataset")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--limit", type=int)
    ap.add_argument("--opts", default="{}"); ap.add_argument("--by", default="group")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results/v3/ctf/bench"))
    a = ap.parse_args()
    rows = bench.run(a.method, a.dataset, a.workers, a.threads, json.loads(a.opts), a.tag, a.limit, a.every, out=a.out)
    s = bench.summary(rows, a.by)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "score", "score_ci95", "df_bias", "df_sd", "A_rmse", "fail_rate", "sec_mean", "cov68_df", "cov95_df")} if isinstance(v, dict) else v for k, v in s.items()}, indent=0))
