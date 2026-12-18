#!/bin/sh
# Re-run everything that depends on the blind defaults after the wide defocus grid became the default.
set -e
cd "$(dirname "$0")/.."
python scripts/bench.py v2_blind cal --tag v2_blind_raw --opts '{"calibrated": false}' --workers 14 --threads 1
python scripts/s07_ctf_calibrate.py
python scripts/s13_run_benchmarks.py
python scripts/s10_challenge_predict.py
python scripts/s09_stage_verify.py
echo ALL-DONE
