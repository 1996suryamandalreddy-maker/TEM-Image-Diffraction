#!/bin/bash
# Honest reselection after removing the 'au' tie default (selection sets only: V3 val + V2-archive cal).
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PYTHONUTF8=1
while read name opts; do
  $PY scripts/experiments/v3_diff_quick.py "$name" "$opts" 2>&1 | grep -v "patterns in"
done <<'LIST'
c0_4 {"c0":4.0}
c0_6 {"c0":6.0}
c0_8 {"c0":8.0}
c0_10 {"c0":10.0}
c0_6_fb2 {"c0":6.0,"c0_fallback":2.0}
c0_8_nolow {"c0":8.0,"c0_fallback":0.0}
c0_6_noprof {"c0":6.0,"profile_fallback":false}
LIST
echo SWEEP3_DONE
