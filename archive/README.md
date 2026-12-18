# Three generations of the analysis

The [current implementation](../temctf/) is at the repository root. These source snapshots preserve earlier methods for comparison. They share the upstream checkouts created by [prepare.py](../prepare.py). No separate sibling projects are required.

| Generation | What changed | Inspect |
|---|---|---|
| V1 | Blind CTF and diffraction baselines, direct export of the complex wave, NumPy objective lens, likelihood fitting and a stage-position check | [Source](v1/solution/) · [stage check](v1/report/stage_check.csv) · [predictions](v1/predictions.csv) |
| V2 | Spectrum averaging, bias calibration, hybrid routing with blind fallback, uncertainty, batch lattice estimation, CNN pilot and stress tests | [Source](v2/temctf/) · [experiments](v2/scripts/) · [predictions](v2/predictions.csv) |
| V3 | Registration, normalized crystal evidence, contrast against carbon, independent specimen groups, confidence calibration and reproducible caching | [Source](../temctf/) · [technical report](../report/V3_TECHNICAL_REPORT.md) · [predictions](../predictions.csv) |

## Comparing methods

After preparation, run these commands from the repository root.

```bash
python scripts/v3_00_baseline.py
python scripts/v3_50_compare.py
python scripts/v3_compare_challenge.py
```

The first command rescores the archived V2 rows. Missing raw-cache hashes are recorded as unavailable. The second reconstructs the paired comparison from the derived benchmark tables. The last compares predictions without hidden labels. Files named `pseudo_truth` are historical model estimates only.

Paths and interpreter references were adapted for this layout. The original sampling order is preserved on partial cache rebuilds. Earlier research scripts may require their own intermediate outputs. Run V1 scripts from `archive/v1` and V2 scripts from `archive/v2`, in separate Python processes, to avoid mixing package names. For the complete prediction workflow use the [main instructions](../README.md). The old V2 dashboard and exploratory scripts document development and are outside the tested V3 entry points.
