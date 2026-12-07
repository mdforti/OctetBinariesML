# D1: corrected fixed-three-descriptor KRR reference

Current member definitions, training audits, per-split predictions/weights and aggregate results are published. The fitted reference.h5 remains local. Its matching metadata allow refitting without SFS; earlier loose fitted states remain only in Git history.

All three published Eq.(2) expressions are fixed; no SFS is used. The first
denominator is r_p(A)^2. Same33-candidate RBF/polynomial grid, 150 outer splits,
20 member resamples and validation-calibrated query weights as every native
feature level. No70/30. Predictions, all metrics, selected parameters and
relative fitted checkpoints are saved here. Errors are in eV/atom.

This is our KRR ensemble on the published inputs, rather than a reproduction of
the original LASSO/linear discovery procedure. Refit with the dataset's
`../code/refit_ensemble.py --reference --split 0 --output /tmp/D1_reference_refit`.
The superseded diagnostic SFS/reference fitted models were removed; small
historical summaries are archived under `../../documentation/common_grid33_history.zip`.

The fitted benchmark ensembles are stored in `reference.h5` (not in git). The per-split records are packed in `../archive/reference.h5` since 6 Dec 2026. Use the dataset prediction script with `--model reference_fixed_three_features/reference.h5 --split N`, or `code/unpack_ensemble.py` for restoration. See the main [HDF5 guide](../../HDF5_STORAGE.md).
