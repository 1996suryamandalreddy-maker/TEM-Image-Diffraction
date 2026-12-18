#!/bin/bash
# Selection runs for the V3 hybrid on the VALIDATION degradation set (V2 val fields). Results: results/v3/ctf/bench
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PYTHONUTF8=1
W=${W:-8}
$PY scripts/bench.py v2_blind imperf_val --workers $W --threads 1
$PY scripts/bench.py hybrid imperf_val --workers $W --threads 1
$PY scripts/bench.py hybrid_v3 imperf_val --workers $W --threads 1 --tag hv3_reg --opts '{"register": true, "blur": false}'
$PY scripts/bench.py hybrid_v3 imperf_val --workers $W --threads 1 --tag hv3_blur --opts '{"register": false, "blur": true}'
$PY scripts/bench.py hybrid_v3 imperf_val --workers $W --threads 1 --tag hv3_both --opts '{"register": true, "blur": true}'
echo IMPERF_VAL_DONE
