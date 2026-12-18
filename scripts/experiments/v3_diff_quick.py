"""Quick variant comparison on the selection sets (V3 cal+val, V2-archive cal). Usage: v3_diff_quick.py name json_opts"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temctf import diffbench3 as B
from v3_util_diffsum import summ

if __name__ == "__main__":
    name, opts = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    for ds, sp in [('v3', 'val'), ('v2archive', 'cal')]:
        R = B.run('v3', ds, sp, tag='sel_' + name, opts=opts)
        s = summ(R)
        fam = {k: v['acc'] for k, v in summ(R, 'family').items()} if ds == 'v3' else ''
        print(name, ds, 'acc', s['acc'], 'score', s['score'], fam, s['confusion'], 'sec', round(sum(float(r['sec']) for r in R) / len(R), 2), flush=True)
