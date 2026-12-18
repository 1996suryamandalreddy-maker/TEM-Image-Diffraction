// Dump the exit wave (256x256 complex), optics and drift blur of the default au field used by the challenge.
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { writeFileSync } from 'node:fs';
const root = resolve(process.env.TEMVIEW_ROOT);
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }, P] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js'), mod('physics.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au';
const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
const core = new ScriptCore({ name: 'dump', S, sim, run, busy: () => null, scenarioApi: api });
core.call('set', { mode: 'tem', specimen: 'au', kV: 200, corrector: false, fov_nm: 20, defocus_nm: -80, realistic: false });
// optional argv[3]: stage position [x_nm, y_nm] (validation fields away from the challenge's field at 0, 0)
if (process.argv[3]) { const [x, y] = JSON.parse(process.argv[3]); core.call('move', { dx_nm: x, dy_nm: y }); }
const n = 256, c = 224, dx = sim.fovA() / c;
const maps = sim.maps({ n, dx });
const ex = P.transmission(maps.phase, S.kV);
const out = { stage_nm: [S.cx / 10, S.cy / 10], n, c, dx, lam: sim.lam, Cs: sim.CsA(), D: sim.focalSpread(), conv: sim.convTEM(), drift: sim.driftSpeed(), dir: sim.driftDir(),
  camera: S.camera, objAp: S.objAp, re: Array.from(ex.re), im: Array.from(ex.im) };
writeFileSync(process.argv[2], JSON.stringify(out));
console.log(JSON.stringify({ ...out, re: undefined, im: undefined }));
