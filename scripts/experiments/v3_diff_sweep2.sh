#!/bin/bash
# Round 2 around the best round-1 setting (contrast threshold c0 = 6), selection sets only.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PYTHONUTF8=1
while read name opts; do
  $PY scripts/experiments/v3_diff_quick.py "$name" "$opts" 2>&1 | grep -v "patterns in"
done <<'LIST'
c0_5 {"c0":5.0}
c0_8 {"c0":8.0}
c0_10 {"c0":10.0}
c0_6_c1_4 {"c0":6.0,"c1":4.0}
c0_8_c1_4 {"c0":8.0,"c1":4.0}
c0_6_rt003 {"c0":6.0,"rel_tol":0.003}
c0_6_dd005 {"c0":6.0,"eps_dd":0.05}
c0_6_zone03 {"c0":6.0,"zone_check":true,"zone_weight":0.3}
LIST
echo SWEEP2_DONE
