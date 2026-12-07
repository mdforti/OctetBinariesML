# Current code, results and model-data availability

The paper_revision branch contains finalized common33 KRR and SISSO++1.2.6
code, descriptors, compound partitions, selected inputs, training audits,
per-split predictions, member predictions/weights, all metrics and result
figures for D1 and D2. All nine levels and150 original splits are included.
SISSO has separate2D/3D results and20 members per ensemble.

Native SISSO fitting records are supplied once in each level_XX/checkpoints.zip.
The level input manifests and provenance/validation_mse_baseline_20261109.zip
are also included. They support reconstruction of the current validation-only
query calibration without SFS or symbolic-model refitting:

```bash
python leakage_free_ensemble_models/D1/SISSO/code/reproduce_calibration.py \
  --output /path/to/new_D1_calibration
python leakage_free_ensemble_models/D2/SISSO/code/reproduce_calibration.py \
  --output /path/to/new_D2_calibration
```

Use the resulting level_XX.h5 with that dataset's SISSO prediction entry point.
Portable prediction/recalibration does not require compiled SISSO++.
The immutable native JSON and CAMPAIGN/ALL_ENSEMBLE_WEIGHTS_FROZEN records
describe the earlier fitting/intermediate validation-MSE stage. Active query
precision is defined by WEIGHT_PROTOCOL.json, RUN_SPECIFICATION.json,
CALIBRATION_FROZEN.json and the current result arrays. No70/30 rule is active.

Fitted HDF5 packages are deliberately not uploaded. Direct KRR prediction
requires the matching local D?/level_XX.h5 or reference.h5. The per-split records are in
D?/archive/*.h5 (see HDF5_STORAGE.md). The published KRR
member definitions and training audits also allow code/refit_ensemble.py to
rebuild an ensemble from public inputs with saved SFS lists; --redo-sfs repeats
selection when explicitly requested. Use a new output directory.

Current KRR JSON definitions, predictions and DETAIL arrays replace the old
logical-path files. Superseded loose KRR fitted binaries have been removed from
the current branch tree; their earlier snapshot remains in Git history at
291ba2acf938e7e0dc0afad53677e782c6937c30. The original submitted-model folders
elsewhere in the repository are preserved. Do not use that historical fitted
snapshot as the current common33 model.

All target/prediction/error values use eV/atom, including legacy field names
ending in _eV. All finite negative-R2 outcomes are retained. The original
development splits were reused; no fresh-confirmation claim is made.
Manuscript/reviewer work and HDF5 packages remain local.

Scientific diagnostics are also published in each dataset's `analysis/`: raw
PFI losses, selection/phase/failure summaries, 2D/3D symbolic frequencies and
unit/source audits. `code/analyze_saved_results.py` independently regenerates
these numerical summaries without manuscript sources; `analysis/ANALYSIS_SCHEMA.json`
gives commands and precise metric/SD definitions. D1's `code/audit_data_sources.py`
reproduces the shared target normalization and saved historical IF cells.
Paper wording, manuscript figures/PDFs and response letters stay local.
