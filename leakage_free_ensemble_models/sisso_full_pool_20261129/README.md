# SISSO from the full primary feature pool

Completed and verified on 30 November 2026. This control addresses the
SISSO preselection question in [issue #40](https://github.com/mdforti/2025_OctetBinariesML/issues/40).

## What was run

Each SISSO++ member starts from every eligible primary feature of its level:
AtomF, then AtomF+Rec1 through AtomF+Rec8 (24–120 inputs). There is no SFS
or KRR-based preselection. SISSO performs its own symbolic construction,
screening and sparse selection on that member's fitting compounds.

- D1: all 82 compounds; D2: the existing 78-compound sensitivity subset.
- All nine levels, the original 150 outer splits (seed 42), and 20 members per split.
- D1 member partitions: 65 fitting, 8 weight-calibration, 9 outer-test compounds.
  D2: 63 fitting, 7 weight-calibration, 8 outer-test compounds.
- Corrected `r_pi` and Cu/Ag d-onsite inputs; targets in eV/atom.
  Radii carry Å, all energy-valued inputs carry eV, and ratios are dimensionless.
- SISSO++ 1.2.6, unchanged native build and search settings: rung 2,
  at most 4 leaves, SIS selection size 100, 10 residuals. The frozen
  [protocol](code/PROTOCOL.json) contains the full settings and operator set.
- 54,000 native searches yield 108,000 separate 2D/3D member models,
  combined into 5,400 ensembles and stored in 18 level packages.
- The validation-calibrated query-precision combination rule is unchanged.
  SISSO uses its conditional OLS observation-leverage score; each new member's
  calibration is learned from its own validation compounds. No fixed 70/30
  weighting is used. See [the implementation](code/query_precision.py).
  Outer-test targets enter neither search, fitting nor weight calibration.

## Results

The comparison is against the corrected, common-eV SISSO control that uses
its corresponding KRR member's SFS-selected primary inputs. It is **not** a
comparison against the original submitted model. The baseline tables are in
[`../rerun_cuag_d_corrected/`](../rerun_cuag_d_corrected/).

The full-pool search does not give a consistent improvement. Across the
18 level/dimension test comparisons per dataset, MAE is lower in 2 D1 and
6 D2 cases; RMSE in 3 D1 and 4 D2 cases; mean MaxAE in 3 D1 and 2 D2 cases;
and mean R² is higher in 5 D1 and 7 D2 cases.

For Rec4, the table shows **SFS-screened → full pool**. Errors are eV/atom;
all means are over the same 150 outer splits. Mean MaxAE is the average of
the maximum absolute error in each split, rather than the largest error
across the whole campaign.

| Dataset/model | MAE | RMSE | R² | Mean MaxAE | Negative R² /150 |
|---|---:|---:|---:|---:|---:|
| D1 2D | 0.0597 → 0.0663 | 0.0835 → 0.1018 | 0.8722 → 0.7686 | 0.1894 → 0.2475 | 3 → 9 |
| D1 3D | 0.0563 → 0.0588 | 0.0826 → 0.0874 | 0.8267 → 0.8634 | 0.1957 → 0.2065 | 3 → 4 |
| D2 2D | 0.0523 → 0.0521 | 0.0667 → 0.0673 | 0.9044 → 0.8988 | 0.1309 → 0.1356 | 1 → 1 |
| D2 3D | 0.0455 → 0.0475 | 0.0593 → 0.0611 | 0.9226 → 0.9200 | 0.1199 → 0.1214 | 0 → 0 |

D1 Rec4 3D has higher mean R² and a lower worst individual error
(1.435306 → 1.284715 eV/atom), while its mean MAE, RMSE and MaxAE increase.
D2 Rec4 3D has slightly higher mean errors; its worst individual error rises
from 0.231969 to 0.359346 eV/atom. All finite outcomes are retained.

Within the full-pool D2 results, recursion features still improve the atomic
baseline: 3D RMSE is 0.079347 for AtomF and 0.059254 for Rec3. D1 does not
show a consistent RMSE improvement over its 3D atomic baseline. These are
comparisons on the original development splits. The overlapping splits are
not 150 independent repetitions, and the table does not establish an
independently selected best recursion order or descriptor dimension.

### Result files

- [All train/test summary metrics](analysis/SISSO_ALL_METRICS.csv): 72 groups,
  with means, population standard deviations, negative-R² counts and extrema.
- [Every split's metrics](analysis/SISSO_PER_SPLIT_METRICS.csv): 10,800 rows.
- [Screened versus full-pool comparison](analysis/SFS_SCREENED_VS_FULL_POOL_ALL_METRICS.csv):
  both methods and changes for all train/test groups, including worst errors.
- [Comparison provenance](analysis/SFS_SCREENED_VS_FULL_POOL_COMPARISON.json):
  source hashes, conditions, counts and limitations.
- [Final replay verification](analysis/FINAL_VERIFIED.json) and
  [18 per-level receipts](analysis/verification/): archive hashes,
  source-checkpoint hashes, prediction/score/calibration agreement and
  standalone inference checks.

## Reproduce the numerical summary

From this directory, the following uses only Python's standard library:

```sh
python code/summarize_results.py
```

It checks the frozen sources and inputs, all 18 replay receipts, all 10,800
per-split records, the independently aggregated summary statistics, baseline
hashes, and the complete paired comparison. It does not run native searches.
To regenerate the comparison CSV from the two saved summary tables:

```sh
python code/summarize_results.py --write-comparison
```

The [code](code/), [input arrays and units](inputs/),
[pilot receipt](pilot_results/PILOT_PASSED.json), and
[execution manifest](code/EXECUTION_MANIFEST.json) preserve the submitted
calculation. [`FINAL_VERIFIED.json`](analysis/FINAL_VERIFIED.json) records
completion and the fitted-package checksums.

Fitted HDF5 packages remain at
`/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129/{D1,D2}/models/level_00.h5`
through `level_08.h5` on PC2. Their SHA256 values are in the final receipt.
They are excluded from Git. [Descriptor-only inference](code/predict_full_pool.py)
reads those packages and the saved calibration directly.

This branch publishes the completed control and its comparison. Manuscript
adoption remains a coauthor decision; manuscript sources and figures have
not been changed by this result update.


## Feature selection with and without SFS

The [matched selection analysis](analysis/selection_with_without_sfs/README.md)
compares actual primaries and symbolic formulas across both datasets, all nine
levels, both dimensions and all108000 paired member models. It includes plots,
complete tables, compact selection records and reproducible analysis scripts.
Most feature types are shared globally, but selection frequencies, member
combinations and formulas change substantially. This is selection/stability
analysis; it does not change the paper figures or fitted models.
