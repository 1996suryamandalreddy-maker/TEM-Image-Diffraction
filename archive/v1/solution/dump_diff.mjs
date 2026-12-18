// Dump TEM-view's internal diffraction intensity (512x512 on dk = 1/(n dx)) for au, si and sto (default state).
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { writeFileSync } from 'node:fs';
const root = resolve(process.env.TEMVIEW_ROOT);
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au';
const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
const core = new ScriptCore({ name: 'dump', S, sim, run, busy: () => null, scenarioApi: api });
const out = {};
for (const sp of ['au', 'si', 'sto']) {
  core.call('set', { mode: 'diff', specimen: sp, kV: 200, corrector: false, camera_length_mm: 600, realistic: false });
  core.call('acquire', {});
  const d = sim.diff;
  out[sp] = { n: d.n, dk: d.dk, lam: d.lam, I: Array.from(d.I), kPerPx600: sim.diffDisp.kPerPx, ellip: S.profile.ellip };
  console.log(sp, d.n, d.dk, sim.diffDisp.kPerPx, S.profile.ellip, S.sa, S.thick);
}
writeFileSync(process.argv[2], JSON.stringify(out));
