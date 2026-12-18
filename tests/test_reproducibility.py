"""V3 reproducibility: keyed simulator cache, atomic writes, stable seeds, label checks, V1 independence.
The cache tests call the real simulator (TEM-view via Node.js, ~0.4 s per diffraction field); skipped without Node."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from temctf import config, provenance as pv, simulate, xyzgen

HAVE_NODE = config.NODE.exists() and (config.TEMVIEW / "js" / "sim.js").exists()
needs_node = pytest.mark.skipif(not HAVE_NODE, reason="Node.js / TEM-view not available")


def _jobs(tmp, T=293):
    P, sym = xyzgen.crystal_slab("si", 5.431, xyzgen.zone_rotation((1, 1, 0), 10), half_xy=20, thick=30)
    xyzgen.write_xyz(tmp / "s.xyz", P, sym, "test")
    return [dict(id="b_au", mode="diff", spec="au", stage_nm=[13, 0], temperature_K=T, thickness_nm=15),
            dict(id="a_xyz", mode="diff", xyz_file=str(tmp / "s.xyz"), thickness_nm=5)]


@needs_node
def test_cache_empty_full_partial_reordered_interrupted(tmp_path):
    out = tmp_path / "f"
    jobs = _jobs(tmp_path)
    m1 = simulate.dump(jobs, out)                                   # empty -> all generated
    ref = {j["id"]: simulate.load(out, j["id"])[1]["I"].copy() for j in jobs}
    t, r, l = simulate.plan(jobs[::-1], out)                        # full + reordered -> nothing to do
    assert not t and sorted(r) == sorted(j["id"] for j in jobs)
    os.remove(out / "b_au.bin")                                     # partly populated
    assert [j["id"] for j in simulate.plan(jobs, out)[0]] == ["b_au"]
    simulate.dump(jobs, out)
    np.testing.assert_array_equal(simulate.load(out, "b_au")[1]["I"], ref["b_au"])   # deterministic regeneration
    data = (out / "a_xyz.bin").read_bytes()                         # interrupted write (truncated file)
    (out / "a_xyz.bin").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError):
        simulate.load(out, "a_xyz")
    assert [j["id"] for j in simulate.plan(jobs, out)[0]] == ["a_xyz"]
    simulate.dump(jobs, out)
    np.testing.assert_array_equal(simulate.load(out, "a_xyz")[1]["I"], ref["a_xyz"])
    assert json.loads((out / "manifest.json").read_text())["b_au"]["job_key"] == m1["b_au"]["job_key"]


@needs_node
def test_cache_changed_settings_refused(tmp_path):
    out = tmp_path / "f"
    simulate.dump(_jobs(tmp_path), out)
    with pytest.raises(simulate.CacheMismatch):                     # same id, different temperature
        simulate.plan(_jobs(tmp_path, T=650), out)
    # changing the CONTENT of an XYZ file under the same id is also refused
    P, sym = xyzgen.crystal_slab("si", 5.50, xyzgen.zone_rotation((1, 1, 0), 10), half_xy=20, thick=30)
    xyzgen.write_xyz(tmp_path / "s.xyz", P, sym, "test")
    with pytest.raises(simulate.CacheMismatch):
        simulate.plan([dict(id="a_xyz", mode="diff", xyz_file=str(tmp_path / "s.xyz"), thickness_nm=5)], out)


def test_xyz_path_does_not_change_key(tmp_path):
    jobs = _jobs(tmp_path)
    k1 = simulate.job_key(jobs[1])
    shutil.copy(tmp_path / "s.xyz", tmp_path / "moved.xyz")
    assert simulate.job_key(dict(jobs[1], xyz_file=str(tmp_path / "moved.xyz"))) == k1


def test_seeds_are_stable_and_independent():
    a = pv.rng_for("v3-diff", "cal", "au_110", 3, "lattice").uniform()
    _ = pv.rng_for("v3-diff", "cal", "au_110", 2, "structure").normal(size=1000)   # another stream used (or skipped)
    assert pv.rng_for("v3-diff", "cal", "au_110", 3, "lattice").uniform() == a
    assert pv.seed_for("x", 1) != pv.seed_for("x", 2)


def test_v2_s04_rng_coupling_reproduced():
    """V2's s04 drew the lattice parameter and the Au coordinates from ONE generator, and skipped generation when the
    XYZ already existed. Replaying its sequence with every file cached gives different labels for xyzau_1..7 than the
    labels written when the files were made (which match the file headers). V3 never relabels the archive."""
    rng = np.random.default_rng(config.SEED + 11)
    labels_cached = {}
    for sp in ("si", "sto", "au"):
        for i in range(8):
            a = round(float({"au": 4.078, "si": 5.431, "sto": 3.905}[sp] * (1 + rng.uniform(-0.025, 0.025))), 4)
            rng.uniform(0, 90)
            if sp == "au":
                labels_cached[i] = a
    hdr = {}
    for i in range(8):
        p = config.CACHE / "xyz" / f"d_xyzau_{i}.xyz"
        if p.exists():
            hdr[i] = float(open(p).read().splitlines()[1].split("a=")[1].split()[0])
    if len(hdr) == 8:
        assert labels_cached[0] == hdr[0]               # first draw is unaffected
        assert labels_cached[3] != hdr[3]               # later draws shift (xyzau_3: 4.0027 vs 3.9921 in the file)
        assert abs(hdr[3] - 3.9921) < 1e-9


def test_label_checked_against_structure(tmp_path):
    P, sym = xyzgen.crystal_slab("sto", 3.95, xyzgen.zone_rotation((0, 0, 1), 0), half_xy=15, thick=20)
    assert abs(xyzgen.nn_lattice_estimate(P, sym, "sto") - 3.95) < 2e-3
    P, sym = xyzgen.crystal_slab("si", 5.40, xyzgen.zone_rotation((1, 1, 1), 33), half_xy=15, thick=20)
    assert abs(xyzgen.nn_lattice_estimate(P, sym, "si") - 5.40) < 2e-3
    P, sym, _ = xyzgen.grains(np.random.default_rng(1), "au", 4.10, 3, (8, 12))
    assert abs(xyzgen.nn_lattice_estimate(P, sym, "au") - 4.10) < 2e-3
    assert abs(xyzgen.nn_lattice_estimate(P, sym, "au") - 4.078) > 5e-3   # a mismatched label is detectable


def test_atomic_write_leaves_old_file_on_failure(tmp_path):
    p = tmp_path / "x.json"
    pv.write_json(p, {"a": 1})
    with pytest.raises(TypeError):
        pv._atomic(p, lambda f: f.write(object()))                 # failing writer
    assert json.loads(p.read_text()) == {"a": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_prediction_path_does_not_use_v1():
    root = Path(__file__).resolve().parents[1]
    for f in ["scripts/s10_challenge_predict.py", "temctf/diff3.py", "temctf/diffraction.py", "temctf/diffprior.py",
              "temctf/twin.py", "temctf/twin_global.py", "temctf/blind.py", "temctf/datasets.py", "temctf/config.py"]:
        src = (root / f).read_text(encoding="utf-8")
        assert "config.V1" not in src, f
    for p in (config.KIT, config.TEMVIEW, config.DATA):
        assert Path(p).resolve().is_relative_to(root), p     # vendored under V3, not borrowed from V1
