# Corrected-protocol KRR standardization sensitivity

Completed 30 November 2026. This is a paired sensitivity experiment, not an
automatic replacement of the reported unscaled models. It addresses the
feature-scaling follow-up in [issue #43](https://github.com/mdforti/2025_OctetBinariesML/issues/43#issuecomment-7264298707).

The experiment covers **D1 (82 compounds), AtomF and AtomF+Rec4 only**, using
all 150 original outer splits and 20 members per ensemble: 6,000 newly fitted
standardized members. It uses the corrected Cu/Ag d onsite inputs and corrected
`r_pi = |r_p_A - r_s_A| + |r_p_B - r_s_B|`. Targets remain in eV/atom.
The comparison replays the current corrected unscaled models on exactly the
same partitions. It does not use the November 3 fixed-feature-list trial as
evidence for this protocol. D2 and other recursion levels were not tested here.

## Protocol

Each outer split has 73 training and 9 test compounds. Each of its 20 members
has 65 fitting and 8 own-validation compounds. Outer-test targets are excluded
from fitting, feature selection, parameter tuning and weight calibration.

1. Rerun forward floating SFS on the member's 65 fitting compounds, before
   KRR parameter tuning. Its scorer is default polynomial KRR (alpha=1,
   gamma=None, degree=3, coef0=1), negative MSE, shuffled 10-fold CV with seed
   42, and `k_features='best'`. StandardScaler is fitted within each SFS
   training fold (58 or 59 compounds), then applied to that fold's validation
   compounds. The fast selector was checked against the complete native
   mlxtend search paths on three actual members.
2. Keep that selected feature list fixed during KRR tuning. Use the same
   10 repeated 80:20 tuning holdouts (52 fitting / 13 validation compounds)
   and the same 33 candidates as the unscaled protocol. Fit the scaler on
   each tuning fold's 52 training compounds only.
3. Fit the final selected-feature imputer, scaler and KRR on all 65 fitting
   compounds. Current inputs are finite, so imputation is inactive.
4. Relearn the numerical calibration using only the member's 8 own-validation
   compounds. Retain the existing validation-calibrated query-precision rule,
   with query-dependent normalized ensemble weights and the same numerical
   error floor. There is no 70/30 weighting and no calibration on outer tests.

The common grid is unchanged:

| Kernel | alpha | gamma | degree | coef0 | Candidates |
|---|---|---|---|---|---:|
| RBF | 0.01, 0.1, 1 | 0.01, 0.1, 1 | — | — | 9 |
| Polynomial | 0.01, 0.1, 1 | 0.01, 0.1 | 2, 3 | 0, 0.1 | 24 |

SFS is outside parameter tuning in both arms. Consequently, the subsequent
tuning-fold scores are selection-conditioned scores, not independent test
estimates. The untouched outer tests provide the paired evaluation.

## Outer-test results

Each mean covers all 150 splits. Errors are in eV/atom; R² is dimensionless.
Mean split MaxAE and worst individual error are different quantities.

| Metric | AtomF unscaled | AtomF standardized | Rec4 unscaled | Rec4 standardized |
|---|---:|---:|---:|---:|
| Mean MAE | 0.062347 | 0.060534 | 0.042514 | 0.054410 |
| Mean RMSE | 0.095507 | 0.087870 | 0.068637 | 0.092454 |
| Mean R² | 0.882017 | 0.922487 | 0.907799 | 0.670928 |
| Mean split MaxAE | 0.233738 | 0.207369 | 0.170786 | 0.236729 |
| Maximum split MAE | 0.246539 | 0.283280 | 0.147202 | 0.757572 |
| Maximum split RMSE | 0.378650 | 0.540549 | 0.281562 | 2.081197 |
| Worst individual absolute error | 0.763744 | 1.498602 | 0.828735 | 6.233446 |
| Splits with negative R² | 2 | 0 | 4 | 2 |

All fits and predictions completed with finite values. Negative-R² splits
are adverse prediction outcomes, not failed fits; no outcomes were removed.
Standardization improves the mean AtomF test metrics but worsens Rec4's mean
metrics and its error tail. The worst individual error increases in both
feature pools. Full training/test means, population SDs and extremes are in
[TRAIN_TEST_METRICS.csv](analysis/TRAIN_TEST_METRICS.csv); all per-split metrics
and paired differences are also supplied.

This demonstrates feature-pool-dependent sensitivity under the retained grid.
It does not show that scaling is universally inferior or that comparisons of
feature types are invariant to units. A different search for standardized
models could give different results. These are the original, overlapping
development splits, not a fresh independent confirmation. The test does not
establish a historical reason for omitting scaling in the original paper.
No manuscript or paper figure was changed by publishing this experiment.

## Verification and files

- `code/PROTOCOL.json` freezes the scientific settings and input/baseline hashes.
  Scientific protocol SHA256:
  `bc0700840a0980f4d87f1587361c3443cf619b7d0a945182d8cf0829d96a5f3a`.
- `code/` contains the actual fitting, native-gate, prediction, collection and
  scheduler sources, with frozen learning/infrastructure manifests. Scheduler
  paths record the original PC2 installation; check live permitted walltime
  and account limits before any new submission.
- `gate/GATE_PASSED.json` records full native SFS-path and all 330 grid-fold
  score comparisons for three actual standardized members.
- `analysis/verification/level_00.json` and `level_04.json` record replay of
  all 6,000 standardized members and both saved unscaled controls, scaler
  boundaries, own-validation calibrations, weights and predictions, plus
  60,000 independently recomputed chosen-parameter CV-fold solves.
- `analysis/FINAL_VERIFIED.json` records final completion at
  `2026-11-30T09:41:19Z`. Production job `35535622_0` and verifier `35535623`
  completed and released their resources.
- `inputs/D1.npz` contains the corrected descriptors, targets and exact split
  indices (no fitted models). Git stores the same dataset blob already used
  by the full-pool SISSO campaign; the home working copy shares its data file.
- `provenance/prepare_campaign_original.py` is the original preparation/export
  script. Its guard deliberately refuses to overwrite the frozen campaign.

To reproduce all published summary means, SDs, extremes, negative-R² counts
and paired differences, using only Python's standard library:

```bash
python code/verify_published_metrics.py
```

This also verifies input/source hashes and the gate/replay receipts; it does
not itself rerun native fits or open the retained HDF5 model packages.

Fitted archives, intermediate member checkpoints, runtime environments and
fitted-control exports are kept off Git. Their recorded locations are:

```text
PC2 scaled archives/checkpoints:
/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130/
  D1/models/level_00.h5
  D1/models/level_04.h5
  checkpoints/

Home fitted-control exports (hashes in code/PROTOCOL.json):
/home/users/kumarrn7/2025_octetbinaryiesml/leakage_free_ensemble_models/krr_scaling_sensitivity_20261130/inputs/raw_baseline_00.npz
/home/users/kumarrn7/2025_octetbinaryiesml/leakage_free_ensemble_models/krr_scaling_sensitivity_20261130/inputs/raw_baseline_04.npz

Original corrected unscaled archives (hashes in code/PROTOCOL.json):
/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117/models/D1/main/level_00.h5
/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117/models/D1/main/level_04.h5
```

Native replay requires these retained model/checkpoint inputs and the frozen
Python 3.10.18 environment (library versions in `code/PROTOCOL.json`). No
temporary scheduling plans or progress files are included in this branch.
