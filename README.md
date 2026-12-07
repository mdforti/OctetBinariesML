# Machine-learning octet AB-type binary compounds with domain knowledge of the interatomic bond

Code, inputs and aggregate results for the paper
"Machine-learning octet AB-type binary compounds across chemical space with domain knowledge of the interatomic bond".

This is release `v2-revision`, the state of the revised manuscript.
The fitted models and the per-split records are not part of this repository.
They will be deposited with the data and linked here.

## What is where

| Folder | Contents |
| --- | --- |
| `data/` | Precomputed descriptors, DFT targets and structures for the datasets D1 (82 compounds) and D2 (78 compounds) |
| `leakage_free_ensemble_models/rerun_cuag_d_corrected/` | The KRR and SISSO ensembles reported in the paper: inputs, protocol, code and aggregate results for all nine feature levels and 150 outer splits |
| `leakage_free_ensemble_models/D1/code`, `D2/code`, `D?/SISSO/code` | KRR and SISSO fitting, weighting and prediction code used by the ensembles |
| `leakage_free_ensemble_models/D?/reference_fixed_three_features/` | The KRR benchmark with the three descriptors of Ghiringhelli et al. |
| `leakage_free_ensemble_models/confirmation_seed20261106_common33/` | The same protocol on 150 new outer splits |
| `leakage_free_ensemble_models/rerun_rpi_corrected/`, `sp_orbital_study/leakage_free_common33/` | The orbital-resolved comparison |
| `leakage_free_ensemble_models/krr_scaling_sensitivity_20261130/`, `sisso_full_pool_20261129/`, `feature_correlation_audit/`, `feature_checks/`, `outliers_detection/` | Supporting checks cited in the supplementary material |
| `Manuscript/results_cuag/`, `Manuscript/Figures/PanelFigures/`, `Manuscript/code/` | Result tables behind the paper figures and the figure assembly |
| `GLOSSARY.md` | The terms used in the code and documentation |

Each campaign folder has its own README with the protocol and the commands that produced it.
Start with `leakage_free_ensemble_models/README.md` for the weighting scheme and
`leakage_free_ensemble_models/rerun_cuag_d_corrected/README.md` for the figure generators.

## Environment

Python 3.10 with the versions used for the paper:

```bash
pip install -r leakage_free_ensemble_models/D1/code/requirements.txt
```

SISSO fits additionally need SISSO++ 1.2.6; prediction with saved SISSO models does not.

## Reproduction

| Level | What it does | Needs |
| --- | --- | --- |
| Replot | Regenerates the result figures and tables from the aggregate results | This repository |
| Replay | Recomputes the reported per-split predictions and metrics from the fitted models, without refitting | The fitted models from Zenodo ([10.5281/zenodo.24923108](https://doi.org/10.5281/zenodo.24923108)) |
| Refit | Repeats feature selection, tuning, fitting and weighting from the precomputed features | This repository and much more CPU time; see the campaign READMEs |

```bash
python3 tests/test_replot.py     # regenerates the figures and compares them pixel for pixel
python3 fetch_models.py          # downloads the fitted models and checks their sha256
python3 tests/test_replay.py     # recomputes the reported test metrics of a fixed sample of splits
```

`fetch_models.py` reads the record and the checksums from `MODELS_MANIFEST.json`.
The test of the replay is skipped until the models have been fetched.

## Licence

Code: MIT (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-data`).
