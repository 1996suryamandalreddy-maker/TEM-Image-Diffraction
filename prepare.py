"""Fetch pinned upstream repositories and reproduce the small prediction field set."""
import argparse
import subprocess
from temctf import config, simulate

def checkout(path, repo, revision):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    if not path.exists():
        path.mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", "https://github.com/Advanced-EM/" + repo + ".git")
    if not (path / ".git").exists():
        raise RuntimeError(f"Expected a Git checkout in {path}")
    if subprocess.call(
            ["git", "-C", str(path), "rev-parse", "--verify", "--quiet", "HEAD"], stdout=subprocess.DEVNULL):
        if git("remote", "get-url", "origin") != "https://github.com/Advanced-EM/" + repo + ".git":
            raise RuntimeError(f"Unexpected upstream in {path}")
        git("fetch", "--depth=1", "origin", revision)
        git("checkout", "--detach", "FETCH_HEAD")
    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"Expected clean {repo} at {revision}. Existing checkout left untouched.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blind", action="store_true", help="kit only, no Node or simulator")
    args = p.parse_args()
    checkout(config.KIT, "TEM-view-hackathon-2026", "8cc3755640e0c2b881a4c56113390a2a989ed2cc")
    if args.blind:
        return
    checkout(config.TEMVIEW, "TEM-view", "54f8bba11a448ea0872020695580ede2923d27b8")
    from scripts.s01_generate_fields import jobs, OUT_T
    ids = {"ch_0_0", "xyzg_val_0", "nb_cal_20_0", *[f"au_cal_{i:02d}" for i in range(4)]}
    subset = [j for j in jobs if j["id"] in ids]
    assert len(subset) == len(ids)
    simulate.dump(subset, OUT_T)
    simulate.dump([dict(next(j for j in subset if j["id"] == "ch_0_0"), id="tem_0_0")], config.CACHE / "test_dump")
    print("Ready for prediction and testing.")

if __name__ == "__main__":
    main()
