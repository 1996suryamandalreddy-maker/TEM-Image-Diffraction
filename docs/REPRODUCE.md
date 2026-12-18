# Reproduction guide

## Inputs and ownership

[prepare.py](../prepare.py) checks out the public upstream projects at two distinct Git revisions. The first run needs network access. Both checkouts are local, ignored by Git and subject to the upstream license terms. Use a fresh checkout if a revision differs. The script refuses to replace a modified tracked checkout.

| Upstream | Destination | Role |
|---|---|---|
| [Challenge kit at 8cc3755](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/03-analysis-ground-truth/data) | `external/kit` | Challenge 03 corresponds to hackathon item 1.9. Its data directory contains cases.csv and 92 NPZ files. The [scorer adapter](../temctf/scoring.py) loads the upstream Python scorer. |
| [TEM-view at 54f8bba](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8) | `external/TEM-view` | The [Node bridge](../temctf/node/dump.mjs) calls the JavaScript simulator to generate fields. |

The pinned simulator revision also appears in the kit's simulator reference. It is different from the kit's own Git revision. The cache in `data/` is local. To reuse matching Git checkouts, set `TEMCTF_KIT` and `TEMCTF_TEMVIEW` to their absolute roots. Use `TEMCTF_NODE` for an explicit Node executable. Default paths are expected by the self-containment test.

## Fast path

Follow the [README](../README.md) or, in Windows PowerShell with Python 3.11, Git and Node on PATH, run the following.

```powershell
.\setup_windows.ps1 -Dashboard -Notebooks
.\run_all.ps1 -Workers 4
.\run_dashboard.ps1
```

Use `python scripts/v3_check_resources.py` after preparation. The hybrid needs the origin field and four comparison fields. The other small test fields support the dashboard and derivative tests. The blind-only command in the README skips simulator preparation. The dashboard and full test suite use the standard preparation.

**Prediction audit.** The committed [final CSV](../predictions.csv) contains one row per case. Empty columns do not apply to that case type. [Diagnostic rows](../local_predictions/report_hybrid_v3_v3_pooled.csv) retain the route, residuals, lattice changes and flags. The locally generated run JSON records hashes and versions. Scores can only be computed against known simulation truth. Compare the published versions with the [archive commands](../archive/README.md).

## Tutorials and experiments

Install `requirements-notebooks.txt` in the active environment and open [the notebooks](../notebooks/) using that kernel. Notebook 01 introduces the arrays, 02–07 cover lens physics and fitting, 08 covers diffraction, 09–10 review ML and benchmarks, and [11](../notebooks/11_v3_walkthrough.ipynb) traces two cases. The [rendered guide](../report/walkthrough/WALKTHROUGH.md) needs no installation. To execute without changing the source notebooks:

```bash
python -m pip install -r requirements-notebooks.txt
python -m nbconvert --to notebook --execute --output-dir data/checked notebooks/*.ipynb
```

The published benchmark CSVs contain estimates, simulated settings, grouping metadata and scores. No pixel arrays or training sets are required for the [paired comparison](../scripts/v3_50_compare.py). The [selection configuration](../results/v3/diff/frozen_choice.json), [diffraction calibration](../results/v3/diff/calibration.json) and [CTF configuration](../results/v3/ctf/frozen_choice.json) are already fitted.

For a long simulation rebuild use a **separate checkout**. After standard setup, `run_all.ps1 -Validate` regenerates fields and sets, recalibrates diffraction, evaluates the frozen methods, checks pooling and writes new results. This can take hours and replaces benchmark outputs. This is separate from replaying the 92 cases. Historical V1 comparisons use saved rows unless `--refit-v1` is supplied to the comparison script after dataset generation.

Additional experiments include [field compatibility](../scripts/s09_stage_verify.py), [camera length](../scripts/v3_15_camera_followup.py), [reliability](../scripts/v3_31_ctf_reliability.py) and [the optional CNN](../scripts/s11_ml_pilot.py). The ML pilot requires PyTorch and locally generated training fields. The final prediction path does not load model weights.
