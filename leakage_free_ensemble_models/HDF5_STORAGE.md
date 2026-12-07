# Saved KRR ensembles in HDF5

## Availability in this Git update

Code, coverage indexes, aggregate results and provenance are in git.
The per-split record folders (KRR member definitions, per-split predictions, weights and audits,
SISSO per-member inputs, models and results, the fixed-descriptor reference and the common33
confirmation results) are not in git and not kept as loose files.
They are packed into HDF5 byte archives, see the next section.
Fitted HDF5 packages remain local.
SISSO calibration can be rebuilt from the native records and validation inputs; KRR can be
refitted from saved feature lists.
See [model-data availability](MODEL_DATA_AVAILABILITY.md).

## Per-split record archives

A dataset with nine levels, 150 splits and 20 members produces tens of thousands of small files.
They were tracked in git until 6 Dec 2026 (last commit with them: `02f97360cd`).
The storage cannot hold that many files, so each group of per-split folders is now one HDF5 file:

| Archive | Folders it holds (relative to the dataset folder) |
|---|---|
| `D?/archive/krr_level_XX.h5` | `models/level_XX`, `results/level_XX`, `audits/level_XX` |
| `D?/archive/sisso_level_XX.h5` | `SISSO/level_XX/{inputs,models,results}` |
| `D?/archive/reference.h5` | `reference_fixed_three_features/{audits,models,results}/published_squared` |
| `confirmation_seed20261106_common33/D?/archive/level_XX.h5` | `results/level_XX` |

Each file stores the exact bytes of every file under `/files/<relative path>` with `sha256` and
`size` attributes, the byte store of `storage/h5store.py`.
`storage/ARCHIVE_MANIFEST.json` lists every archive with its file count and sha256.
The folders are git-ignored.

Read one file without unpacking:

```python
import sys; sys.path.insert(0, 'leakage_free_ensemble_models/storage')
from h5store import Level
with Level('leakage_free_ensemble_models/D1/archive/krr_level_04.h5') as L:
    e = L.read_json('models/level_04/split_042/ENSEMBLE.json')
```

Scripts under `code/` that read the loose folders need them unpacked first, into the dataset folder:

```bash
python -I leakage_free_ensemble_models/storage/h5store.py unpack \
  leakage_free_ensemble_models/D1/archive/krr_level_04.h5 leakage_free_ensemble_models/D1
```

Delete the unpacked folders again when done.
New per-split output is packed with `storage/pack_tree.py` (or `storage/h5store.py` for KRR members
with fitted checkpoints) and never committed.

### Which scripts need what (checked 7 Dec 2026)

The manuscript build (`Manuscript/code/*.py`, the figure scripts listed in
`rerun_cuag_d_corrected/README.md`) reads only aggregate CSV/JSON files and is not affected.
`render_cuag_results.py` reproduces all 36 committed result PNGs pixel for pixel.

`D?/code/hdf5_ensemble.py` and `portable_ensemble.py` are the versions recorded in
`rerun_cuag_d_corrected/code/PROTOCOL.json` and `rerun_rpi_corrected/code/PROTOCOL.json`.
Those protocols check the checksum of every source they were fitted with, so these files
do not read the record archives themselves.
Scripts that need per-split records therefore need them unpacked into their original
folders first; those folders are git-ignored.

| Script | Needs |
|---|---|
| `D?/code/analyze_saved_results.py --mode saved`, `D?/code/refit_ensemble.py`, `D?/code/verify_weight_objective.py` | The per-split records of `D?/archive/krr_level_XX.h5` unpacked into place. |
| `confirmation_seed20261106_common33/code/summarize.py` | Reads `D?/archive/level_XX.h5` in place; reproduces `SUMMARY_common33.csv` exactly. |
| `D?/code/verify_repository_package.py`, `D?/code/predict_final_ensemble.py` | The fitted KRR checkpoints (`D?/checkpoints/`) or the final `D?/level_XX.h5` packages; neither is in git. |
| `D?/SISSO/code/{verify_all,run_reweighting,aggregate_results,query_precision}.py` | `D?/SISSO/level_XX.h5` and the SISSO checkpoints, which are not in git. |
| `weighting_comparison/compare_weightings.py`, `confirmation_seed20261106_common33/code/refit_common33.py`, `feature_checks/lattice_volume/fair_test/code/fast_variant.py`, `feature_checks/cuag_d_onsite/orbital/code/run_orbital_cuag.py` | The needed `krr_level_XX.h5` unpacked into place, and the fitted checkpoints where they load models. |
| Campaign scripts in `rerun_*` and `Manuscript/code/build_*.py` that rebuild the result CSVs from fitted models | The campaign `D?/models/{main,SISSO}/level_XX.h5` packages, listed by hash in `analysis/MODEL_ARCHIVE_CATALOG.json`. These will be distributed as model bundles (`docs/adr/0001-model-storage-and-public-releases.md`). |

## Choosing the matching reader

The finalized local packages use `octet_level_archive_arrays_v1` at
`D1/level_XX.h5` and `D2/level_XX.h5`. Their readers and inference commands are
described below. The separate `storage/h5store.py` helper contributed in PR #48
packs completed loose source trees into `levels/level_XX.h5` using
`octet-krr-ensemble-level/1`. Use that helper's `Level` reader for its own files.
The two layouts are not interchangeable. Both store fitted arrays and original
file bytes; neither packing operation changes KRR fitting or weighting.


The fitted D1 and D2 KRR models are stored in the home repository under
`leakage_free_ensemble_models`. Each dataset has nine files, `level_00.h5`
through `level_08.h5`, corresponding to AtomF and AtomF+Rec1 through Rec8.
The fixed-three-descriptor benchmark is in
`reference_fixed_three_features/reference.h5` within the same dataset.
There are 20 model packages in total, including the two benchmarks.

Each level file contains the original 150 outer splits and 20 fitted members
per split. The stored feature lists, fitting/validation/test compound IDs,
33-point parameter grid, fitted coefficients and validation calibration
are preserved. No model is retrained or selected during packing or prediction.
The original paper model/result directories and the separate SISSO work are
outside this KRR conversion.

## Predict new descriptor rows

From the repository root, for D1 Rec4 and outer split 0:

```bash
python leakage_free_ensemble_models/D1/code/predict_final_ensemble.py \
  --model leakage_free_ensemble_models/D1/level_04.h5 --split 0 \
  --input descriptors.csv --output predictions.csv --weights-output weights.csv
```

Choose the D2 script and package for D2. For the reference model, use the
dataset's `reference_fixed_three_features/reference.h5`; input columns are
the three corrected published descriptors, `feature_1` through `feature_3`.
Existing output files are never overwritten.

`code/requirements_inference.txt` gives the verified inference dependencies.
HDF5 inference does not import sklearn or mlxtend and does not unpickle the
archived models. Training/refitting still uses its separately recorded sklearn
1.6.1 environment. The immutable scientific weighting module continues to use
NumPy, pandas, SciPy and joblib as dependencies; it does not unpickle a model
on the HDF5 path. The numerical member predictor itself uses NumPy.

The selected features, median-imputation statistics, fitted kernel parameters,
`X_fit`, coefficients and array memory order are retained. Query weights are
computed with the existing validation-calibrated rule. The saved calibration
scale belongs to the member's own validation compounds; a new descriptor row
does not trigger calibration or use any target value. This conversion does
not introduce a constant weight vector across compounds or across splits.

## Archive and analysis layout

Inside a level file:

```text
/files/<original path relative to D1 or D2>     original file bytes + SHA256
/archive_manifest_json                       original path/size/SHA256 list
/splits/split_NNN/predictions                 structured compound/partition/reference/prediction table
/splits/split_NNN/components                  original numerical member predictions
/splits/split_NNN/weights                     original numerical ensemble weights
/splits/split_NNN/calibrated_risk              original calibrated risk matrix
/splits/split_NNN/calibrated_variance          historical alias, retained
/splits/split_NNN/members/metadata_json        per-member features, IDs, parameters and calibration
/splits/split_NNN/members/state_index          rows for members 0 through 19
/splits/split_NNN/members/X_fit                packed float64 fitting matrices
/splits/split_NNN/members/dual_coef            packed float64 fitted coefficients
/splits/split_NNN/members/imputer_statistics   packed float64 imputation statistics
```

The member table packs the same numerical states together to reduce HDF5
metadata overhead. Each `state_index` row stores fitting offset, number of
fitting compounds, number of features, coefficient offset, statistics offset
and original Fortran-order flag. A fitting slice is reshaped in C index order
and restored to its original C/Fortran memory order. The reader checks the
index bounds and all recorded checksums before using it. The original source
JSON remains available byte for byte under `/files`.

This compact table replaces thousands of separate small numerical datasets.
It keeps every final package below GitHub's 100 MiB file limit without adding
a Git LFS dependency. The file format uses HDF5 1.10 features; the verified
Python environment uses h5py 3.13.0. All completed model data have a single
retained filesystem copy in the home repository.

## Logical paths and shared checkpoints

`HDF5_INDEX.json.gz` in each dataset maps every archived original path to one
level file and its original SHA256. Shared checkpoint paths have exactly one
raw archival owner. Each level independently retains all numerical states
needed for its predictions, so it does not need another level file to infer.

The updated readers also accept the old logical model path, for example
`models/level_04/split_000/ENSEMBLE.json`. These paths are archive identifiers;
they are no longer loose files in the filesystem. Use the provided readers
instead of a direct `Path.read_text`, `np.load`, `gzip.open` or joblib call.

`hdf5_ensemble.py` in each dataset's `code/` provides:

- `read_bytes`, `read_json`, `read_csv`, `load_npz`: ordinary-file or archive reads.
- `sha256`, `original_sha256`, `exists`, `ensemble_paths`: archive-aware validation and enumeration.
- `runtime_from_hdf5`: fitted numerical models for the unchanged scientific core.
- `unpack` and `unpack_dataset`: lossless restoration to a new directory.

The active prediction, verification and refit scripts use these readers. Historical sources in `reproduction_sources` and
`historical_scripts` are preserved; they can use an explicit unpack if their
original filesystem layout is needed.

## Recover original loose files

Restore one level to a new destination:

```bash
python leakage_free_ensemble_models/D1/code/unpack_ensemble.py \
  --package leakage_free_ensemble_models/D1/level_04.h5 --output /path/to/new_restore
```

Restore all archived original paths from one dataset, including shared
checkpoints and the benchmark, exactly once:

```bash
python leakage_free_ensemble_models/D1/code/unpack_ensemble.py \
  --dataset-root leakage_free_ensemble_models/D1 --output /path/to/new_restore
```

The destination must be new. The command verifies every restored SHA256.
Global code, figures, aggregate CSVs and provenance remain plain files beside
the packages; unpacking restores the archived model/result/audit files.
Unpacking only one level does not promise that every legacy shared checkpoint
is owned by that particular level. Full-dataset unpacking restores the whole
archived dependency graph.

## Future pack step

Fitting workers continue to write their own checkpoints. Once all 150 splits
of one level are complete, run a single packer for that level in the recorded
training environment, before removing loose inputs:

```bash
OCTET_ENSEMBLE_ROOT=/path/to/leakage_free_ensemble_models \
python leakage_free_ensemble_models/documentation/pack_ensemble_levels.py \
  --dataset D1 --label level_04 --work-root /path/to/working_storage
```

The source layout and schema must match this finalized 150-split workflow.
The packer rejects unsupported pipelines and kernels, performs no fitting,
packs the original bytes, exports numerical states, compacts them losslessly,
checks unpacked file hashes and replays all members and all compounds. It
refuses to overwrite an existing package or silently adopt a file over
GitHub's limit. Separate campaign roots keep development and confirmation
seeds distinct. Multiple workers must not write one ordinary HDF5 file at
the same time.

Only publish and sync a completed, verified file plus its coverage/checksum
index. An independent read process should open its own read-only handle.
The pack step does not authorize cleanup of another server or campaign.

## Verification record and limits

Before any loose model file was removed, every packed original file passed
byte-identical unpacking. All 3,000 ensembles (60,000 member references,
including both benchmarks) were replayed on every original compound. Member
predictions, weights and calibrated risks matched exactly; the largest final
prediction difference was 4.44e-16 eV/atom, below the strict absolute 1e-10
verification threshold. Every compacted numerical state and its memory order
was also checked bit for bit, followed by another complete numerical replay.

Reader integration was tested with no loose model/result/audit folders.
Fresh-process CLI checks deliberately blocked sklearn/mlxtend imports and
joblib model loading for both HDF5 paths and old logical JSON paths.

See `documentation/HDF5_MIGRATION_COMPLETE.json` and the compact migration
evidence archive for the recorded hashes, counts, package sizes and checks.
The shared verification archive contains the model-packing, numerical replay and CLI check records.

Elysium-only confirmation/post-processing scripts owned by the other campaign
were not available in this checkout and were not changed or run. Their
integration remains a separate required check before removing their source
files. No remote issue reply, push or cleanup was performed by this migration.
