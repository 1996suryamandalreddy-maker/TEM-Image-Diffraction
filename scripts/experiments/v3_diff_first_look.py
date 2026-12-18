"""First look: V2 vs V3 (default options) on the selection sets (V3 cal/val, V2-archive cal)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import diffbench3 as B
from v3_util_diffsum import summ

if __name__ == "__main__":
    for ds, sp in [('v3', 'cal'), ('v3', 'val'), ('v2archive', 'cal')]:
        for m in ('v2', 'v3'):
            R = B.run(m, ds, sp)
            s = summ(R); print(ds, sp, m, s, flush=True)
            if ds == 'v3':
                print('   by family', {k: (v['acc'], v['score']) for k, v in summ(R, 'family').items()}, flush=True)
