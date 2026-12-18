#!/bin/bash
# One-at-a-time option sweep for the V3 classifier on the SELECTION sets (V3 val + V2-archive cal).
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PYTHONUTF8=1
while read name opts; do
  $PY scripts/experiments/v3_diff_quick.py "$name" "$opts" 2>&1 | grep -v "patterns in"
done <<'LIST'
base {}
zone {"zone_check":true}
zone03 {"zone_check":true,"zone_weight":0.3}
gamma0 {"gamma":0.0}
gamma1 {"gamma":1.0}
c0_3 {"c0":3.0}
c0_6 {"c0":6.0}
c1_4 {"c1":4.0}
c1_16 {"c1":16.0}
rt003 {"rel_tol":0.003}
rt006 {"rel_tol":0.006}
ws025 {"w_single":0.25}
ws1 {"w_single":1.0}
dd005 {"eps_dd":0.05}
dd03 {"eps_dd":0.3}
span4 {"span":0.04}
poisson {"weight_mode":"poisson"}
LIST
