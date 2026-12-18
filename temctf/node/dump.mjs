// General TEM-view dumper for Version 2.  node dump.mjs jobs.json outdir
// jobs.json: [{ id, mode: "tem"|"diff", spec: "au"|..., stage_nm: [x, y], thickness_nm, temperature_K, kV, fov_nm }]
// Writes, per job, <id>.bin (Float64 little-endian) and appends metadata to <outdir>/manifest.json:
//   tem : exit wave re (n*n) then im (n*n), then the projected phase map (n*n); optics; drift
//   diff: internal diffraction intensity I (n*n) on dk; wavelength; thermal strain eps
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync, statSync } from 'node:fs';
// V3: atomic writes (temporary file + rename), so an interrupted dump never leaves a truncated .bin or manifest
const atomicWrite = (p, data) => { const t = p + '.tmp' + process.pid; writeFileSync(t, data); renameSync(t, p); };
const root = resolve(process.env.TEMVIEW_ROOT);
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }, P] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js'), mod('physics.js')]);

const jobs = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = resolve(process.argv[3]);
mkdirSync(out, { recursive: true });
const manPath = join(out, 'manifest.json');
const manifest = existsSync(manPath) ? JSON.parse(readFileSync(manPath, 'utf8')) : {};

function fresh() {
  const S = defaultState(); S.mode = 'tem'; S.spec = 'au';
  const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
  const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
  const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
  const core = new ScriptCore({ name: 'dumpv2', S, sim, run, busy: () => null, scenarioApi: api });
  return { S, sim, core };
}

for (const j of jobs) {
  // checkpoint: skip only a job dumped with the same inputs (job_key, set by temctf/simulate.py) whose .bin exists
  const done = manifest[j.id], bin = join(out, `${j.id}.bin`);
  if (done && done.job_key === j.job_key && existsSync(bin) && statSync(bin).size === 8 * done.nArrays * done.n * done.n) continue;
  const { S, sim, core } = fresh();
  const set = { mode: j.mode, specimen: j.spec ?? 'au', kV: j.kV ?? 200, corrector: false, realistic: false };
  if (j.xyz_file) { // a structure of our own (Angstrom), on TEM-view's amorphous carbon support
    core.call('set', { mode: j.mode });
    core.call('load_xyz', { text: readFileSync(j.xyz_file, 'utf8'), name: j.id + '.xyz' });
    delete set.specimen;
  }
  if (j.mode === 'tem') set.fov_nm = j.fov_nm ?? 20;
  if (j.thickness_nm !== undefined) set.thickness_nm = j.thickness_nm;
  if (j.temperature_K !== undefined) { set.holder = 'heat'; set.temperature_K = j.temperature_K; }
  core.call('set', set);
  if (j.stage_nm && (j.stage_nm[0] || j.stage_nm[1])) core.call('move', { dx_nm: j.stage_nm[0], dy_nm: j.stage_nm[1] });
  let meta, arrs;
  if (j.mode === 'tem') {
    const n = 256, c = 224, dx = sim.fovA() / c;
    const maps = sim.maps({ n, dx });
    const ex = P.transmission(maps.phase, S.kV);
    meta = { mode: 'tem', n, c, dx, lam: sim.lam, Cs: sim.CsA(), D: sim.focalSpread(), conv: sim.convTEM(), drift: sim.driftSpeed(),
      kV: S.kV, thick_nm: S.thick, T: sim.temp(), stage_nm: [S.cx / 10, S.cy / 10], spec: S.spec };
    arrs = [ex.re, ex.im, Float64Array.from(maps.phase)];
  } else {
    core.call('acquire', {});
    const d = sim.diff;
    meta = { mode: 'diff', n: d.n, dk: d.dk, lam: d.lam, kV: S.kV, thick_nm: S.thick, sa_nm: S.sa, T: sim.temp(), eps: sim.thermal().eps,
      stage_nm: [S.cx / 10, S.cy / 10], spec: S.spec, a0: (sim.spec.cryst ?? P.CRYST[sim.spec.id])?.a ?? null };
    arrs = [Float64Array.from(d.I)];
  }
  const total = arrs.reduce((s, a) => s + a.length, 0), buf = new Float64Array(total);
  let o = 0; for (const a of arrs) { buf.set(a, o); o += a.length; }
  atomicWrite(join(out, `${j.id}.bin`), Buffer.from(buf.buffer));
  manifest[j.id] = { ...j, ...meta, nArrays: arrs.length };
  atomicWrite(manPath, JSON.stringify(manifest, null, 1));
  console.log(j.id, JSON.stringify({ T: meta.T, eps: meta.eps, thick: meta.thick_nm, stage: meta.stage_nm }));
}
