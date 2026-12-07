# One HDF5 file per dataset and feature level

Discussion: https://github.com/mdforti/2025_OctetBinariesML/issues/3

The ensemble packages store every split and member as separate files. Rohan's `D1/` and `D2/` hold about 32,500 files each, and the confirmation run's member models hold another 162,000. The storage on aberdeen cannot hold that many files. `h5store.py` packs each dataset × feature level into one `level_XX.h5`, so a package becomes 9 files per dataset that Python reads directly.

## Scope and format compatibility

This helper reads and writes the `octet-krr-ensemble-level/1` schema described
below. It packs completed **loose source trees**, including compatible confirmation
campaigns; it does not refit models or choose an ensemble weighting rule.

The finalized common33 home packages use a separate compact schema,
`octet_level_archive_arrays_v1`, at `D1/level_XX.h5` and `D2/level_XX.h5` (local, not in git).
The per-split record archives of 6 Dec 2026 are `D?/archive/*.h5`, see HDF5_STORAGE.md.
Use the dataset's `code/hdf5_ensemble.py` and `code/predict_final_ensemble.py`
for those packages, as documented in [HDF5_STORAGE.md](../HDF5_STORAGE.md).
The two layouts require their matching readers. This PR does not replace or
repack the finalized packages. HDF5 model binaries are not part of this source
update.

## Layout of `level_XX.h5`

| Path | Content |
|---|---|
| attributes | `schema`, `dataset`, `level`, `source_root`, `created`, `packer_commit` |
| `/files/<relative path>` | exact bytes of every original file of this level, with `sha256` and `size` attributes |
| `/splits/split_NNN/predictions/` | `compound`, `partition`, `reference_eV`, `prediction_eV` |
| `/splits/split_NNN/details/` | the arrays of `DETAILS.npz`: `components`, `weights`, `calibrated_variance` (D1) or `calibrated_risk` (D2) |
| `/splits/split_NNN/members/member_JJ/` | `X_fit`, `dual_coef`, `imputer_statistics`, `features`, `fit_compounds`, with attributes `kernel`, `alpha`, `gamma`, `degree`, `coef0` and `source` (the model file in `/files`) |

**Files of a level.** These are all files under any `level_XX/` folder (`models/`, `results/`, `audits/`, `members/`), plus the `checkpoints/*.joblib` that this level's `ENSEMBLE.json` files point to. A checkpoint used by two levels is stored in both. Everything else (`README.md`, `code/`, `figures/`, `provenance/`, `results/*.csv`) stays as plain files.

**Members as arrays.** Every member is a median `SimpleImputer`, then a passthrough scaling step, then a `KernelRidge` (poly or rbf). Its prediction is `kernel(impute(X[features]), X_fit) @ dual_coef`. `Member.predict` computes it with numpy in the same order of operations as scikit-learn, so the stored members no longer depend on the scikit-learn version they were pickled with (1.6.1). The packer refuses any member with a different structure.

## Use

```python
import sys; sys.path.insert(0, 'leakage_free_ensemble_models/storage')
from h5store import Level, load_X

X, y = load_X('D1')
with Level('leakage_free_ensemble_models/D1/levels/level_03.h5') as L:
    p = L.predictions(42)                    # DataFrame as in predictions.csv
    d = L.details(42)                        # components, weights, ...
    m = L.member(42, 7)                      # fitted KRR member
    yhat = m.predict(X.loc[p.compound])      # equals d['components'][:, 7]
    e = L.read_json('models/level_03/split_042/ENSEMBLE.json')
```

`Level(path, 'a').write_bytes(rel, data)` adds or replaces a file. HDF5 cannot be written safely by several processes at once, least of all on NFS or Lustre. Jobs therefore keep writing per-split folders, and a level is packed after all its splits are done.

## Command line

    python -I leakage_free_ensemble_models/storage/h5store.py pack   ROOT [--out DIR] [--levels 0-8]
    python -I leakage_free_ensemble_models/storage/h5store.py verify ROOT [--out DIR] [--levels 0-8]
    python -I leakage_free_ensemble_models/storage/h5store.py unpack FILE.h5 OUTDIR

`ROOT` is a dataset folder, e.g. `leakage_free_ensemble_models/D1` or `.../confirmation_seed20261106/D1`. The default `--out` is `ROOT/levels`. `pack` writes each level to a temporary file, verifies it, and only then renames it. It writes `PACK_REPORT.json` with the result of every check and the sha256 of every `.h5`.

By default verification requires all 150 split IDs (0 through 149), 20
component columns and, where models are present, all 20 members. For a complete
campaign with deliberately different dimensions, pass `--expected-splits N`
and `--expected-members M` to `pack` or `verify`. Missing splits, partial model
groups, nonfinite arrays, missing weights and unmatched predictions fail
verification. Results-only archives are supported, with their split count
reported explicitly as `components_only_splits`; they do not establish member
model replay.

Run the validation regression tests from the repository root:

```bash
python -m unittest discover -s leakage_free_ensemble_models/storage -p 'test_h5store.py'
```

## Checks (run by `pack` and `verify`)

1. **Bytes.** Every stored file has the sha256 of the original file.
2. **Models.** The members rebuilt from the arrays reproduce `DETAILS.npz` `components` for every compound of every split, and the weighted sum reproduces `prediction_eV`. The tolerance is 1e-6 eV, and `PACK_REPORT.json` records the actual maxima. Loaded on another machine, the pickled members themselves differ from the saved components by up to 3e-8 eV. At low feature levels, the degree-3 polynomial kernel on unscaled descriptors gives large kernel values that cancel, so a tighter tolerance would test floating-point noise rather than the storage.
3. **Coverage.** Every level file and every checkpoint is in some `level_XX.h5` (`level_files_missing` must be empty).

The packer does not delete the loose tree. Cleanup requires complete validation
and the package owner's agreement. The included D1/D2 pack reports and logs are
historical records from the original PR run, not reruns of the stricter checks
added during review.
