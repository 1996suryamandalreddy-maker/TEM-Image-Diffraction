#!/bin/sh
# Re-run hybrid on the sets that contain ambiguous-blind cases (margin < 0.02) after the ambiguity rule was added.
set -e
cd "$(dirname "$0")/.."
mkdir -p results/bench/old_hybrid_noambig
for d in dose astig specimen imperf; do mv results/bench/hybrid__$d.csv results/bench/old_hybrid_noambig/ 2>/dev/null || true; done
python scripts/s13_run_benchmarks.py hybrid
echo HYB-DONE
