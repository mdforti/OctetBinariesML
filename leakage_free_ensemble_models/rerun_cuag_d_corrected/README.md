# Corrected Cu/Ag d onsite-level comparison

Separate full rerun requested in issue #22, comment 6946786487 (17 November 2026).
The reported corrected-r_pi/common33/eV-SISSO models remain the comparison arm.
Only the recursion values of CuF, CuCl, CuBr, CuI, AgF, AgCl, AgBr and AgI change.
The corrected input is the supplied drop-in table at manuscript commit 0445d58b79.
Targets, corrected r_pi, all 150 outer partitions, 20 member partitions, original
SFS settings, common33 grid and validation-calibrated query-dependent weights are
retained. SFS and tuning are repeated on every member's fitting data. Both native
SISSO dimensions are refitted using the new member SFS lists and the common eV
unit class, with own-validation calibration. All finite outer outcomes remain.

Scope: D1/D2, all nine main levels, 54,000 KRR members, 54,000 native SISSO searches
producing 108,000 dimensional models, followed by 20-permutation all-level KRR PFI.
The supplied inputs do not contain orbital-resolved s/p/d coefficients, so no new
paired orbital comparison is asserted. Fixed-three references have no Cu/Ag
recursion dependency and are retained without redundant fitting.

Outputs are separate under /lustre/kumarrn7/octet_cuag_d_corrected_20261117.
No adoption or manuscript replacement is automatic. The reported models and
plots are preserved. A production gate must reproduce 40 reference members and
pass corrected-input, 2D/3D native replay, unit and weighting checks before the
ten 96-CPU allocations can be submitted. No fixed 70/30 weighting is used.

<!-- COMPLETED_CUAG_COMPARISON -->
## Completed comparison (18 November 2026)

All nine levels and all 150 original splits are complete for both datasets. Every finite outcome is retained. Errors below are in eV/atom; R2 is dimensionless. The complete per-level and train/test tables are in [analysis/REPORTED_VS_CUAG_ALL_METRICS.csv](analysis/REPORTED_VS_CUAG_ALL_METRICS.csv).

| Dataset / method | Version | Mean MAE | Mean RMSE | Mean R2 | Mean split MaxAE | Max split MAE | Max split RMSE | Worst AE | R2<0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 Rec4, KRR | reported | 0.04085 | 0.06531 | 0.92686 | 0.16278 | 0.16337 | 0.41316 | 1.23094 | 2 |
| D1 Rec4, KRR | CuAg d corrected | 0.04251 | 0.06864 | 0.90780 | 0.17079 | 0.14720 | 0.28156 | 0.82874 | 4 |
| D1 Rec4, SISSO 2D | reported | 0.06499 | 0.09271 | 0.81948 | 0.21285 | 0.16094 | 0.36948 | 1.10067 | 3 |
| D1 Rec4, SISSO 2D | CuAg d corrected | 0.05971 | 0.08350 | 0.87221 | 0.18938 | 0.21256 | 0.42155 | 1.23098 | 3 |
| D1 Rec4, SISSO 3D | reported | 0.05911 | 0.08413 | 0.88877 | 0.19480 | 0.18450 | 0.40537 | 1.20229 | 1 |
| D1 Rec4, SISSO 3D | CuAg d corrected | 0.05631 | 0.08264 | 0.82673 | 0.19572 | 0.20323 | 0.48183 | 1.43531 | 3 |
| D2 Rec6, KRR | reported | 0.03133 | 0.04532 | 0.94821 | 0.10177 | 0.12890 | 0.20906 | 0.40475 | 1 |
| D2 Rec6, KRR | CuAg d corrected | 0.03522 | 0.05252 | 0.92844 | 0.12035 | 0.14033 | 0.21741 | 0.42494 | 1 |
| D2 Rec6, SISSO 2D | reported | 0.05473 | 0.07236 | 0.88690 | 0.15018 | 0.10547 | 0.13953 | 0.30045 | 1 |
| D2 Rec6, SISSO 2D | CuAg d corrected | 0.05123 | 0.06579 | 0.90715 | 0.13106 | 0.10227 | 0.11740 | 0.24754 | 1 |
| D2 Rec6, SISSO 3D | reported | 0.04804 | 0.06456 | 0.90470 | 0.13478 | 0.12518 | 0.15505 | 0.28058 | 1 |
| D2 Rec6, SISSO 3D | CuAg d corrected | 0.04419 | 0.05743 | 0.92691 | 0.11656 | 0.09109 | 0.11465 | 0.22582 | 0 |

The correction is mixed. KRR mean errors worsen in the reported cases; D1 KRR worst errors improve. SISSO mean errors improve there, while D1 3D R2 and tails worsen. Adoption is a coauthor decision; the reported models and manuscript are preserved.

Plots with all eight statistics: [D1 KRR](D1/plots/KRR_TEST_REPORTED_VS_CUAG.pdf), [D2 KRR](D2/plots/KRR_TEST_REPORTED_VS_CUAG.pdf), [D1 SISSO 2D](D1/plots/SISSO_2D_TEST_REPORTED_VS_CUAG.pdf), [D1 SISSO 3D](D1/plots/SISSO_3D_TEST_REPORTED_VS_CUAG.pdf), [D2 SISSO 2D](D2/plots/SISSO_2D_TEST_REPORTED_VS_CUAG.pdf), [D2 SISSO 3D](D2/plots/SISSO_3D_TEST_REPORTED_VS_CUAG.pdf). Separate train comparisons, performance curves, PFI and descriptor-frequency figures are in each dataset plot directory.

There are four unchanged-input native atomic-control split/dimension variations; no KRR atomic metric differs beyond 1e-12. The detailed control and numerical-tie records are under analysis/. All original split variability and adverse outcomes remain; overlapping-split SDs are not independent-sample confidence intervals.

Final receipts: [model/metric verification](analysis/FINAL_VERIFIED.json), [descriptor-only inference](analysis/INFERENCE_VERIFIED.json), [plot provenance](analysis/PLOT_PROVENANCE.json), [completed job status](code/LATEST_STATUS.json). Large HDF5 files remain on canonical storage and are not committed.


## Existing scripts for the paper figures (verified 30 November 2026)

These are the existing generators used for the corrected paper figures. They
were already tracked on this calculation branch; the manuscript integration
and panel assembly are tracked on `paper_revision_revisionletter`. No new
plotting script was written and none of these generators was edited for this
check.

The corrected-input raw-plot driver is
[`code/render_cuag_results.py`](code/render_cuag_results.py). It reuses the
original plotting functions below, with the Cu/Ag-corrected result directory.
The current paper assembly is
[`build_cuag_integration.py::figures`](https://github.com/mdforti/2025_OctetBinariesML/blob/769b968e2b9fa1f62be593c06524c97a8a8133c7/Manuscript/code/build_cuag_integration.py).

| Figure asset | Existing plotting function / source | Saved inputs |
|---|---|---|
| Main 5/6; SI S02–S07 | [`build_sisso_ev_integration.py::performance_figures`](https://github.com/mdforti/2025_OctetBinariesML/blob/769b968e2b9fa1f62be593c06524c97a8a8133c7/Manuscript/code/build_sisso_ev_integration.py), using `Notebooks/krr_sisso_compare.ipynb`, cells 6/7 | `Manuscript/results_cuag/per_split_metrics.csv.gz`, D1/D2 reference CSVs |
| Main 7/8; SI S14/S15 | [`render_rpi_results.py::pfi`](../rerun_rpi_corrected/code/render_rpi_results.py), called through the Cu/Ag driver; original style from `KRR_ensamble_ML_model/feat_imp.ipynb`, cells 7/13 | `{D1,D2}/results/PFI_*_ALL_LEVELS.csv` and `PFI_*_NINE_LEVEL_AVERAGE.csv` |
| SI S08/S09 | [`build_corrected_rpi_si.py::adverse_figures`](https://github.com/mdforti/2025_OctetBinariesML/blob/769b968e2b9fa1f62be593c06524c97a8a8133c7/Manuscript/code/build_corrected_rpi_si.py), using `Notebooks/krr_sisso_compare.ipynb`, cells 15/19 | Saved per-split metrics and outer-test predictions |
| SI S10/S11/S16/S17 | [`render_rpi_results.py::descriptors`](../rerun_rpi_corrected/code/render_rpi_results.py); original bar-plot function from `sisso_ensemble/2D/Results/Results.ipynb`, cell 4 | `{D1,D2}/results/SISSO_{2D,3D}_TERM_FREQUENCIES.csv` |
| SI S12/S22 | [`render_results.py::primary`](../rerun_sisso_ev/analysis_code/render_results.py), reused by the Cu/Ag driver; original style from `sp_orbital_study/sisso_feat_imp.py` | `{D1,D2}/results/SISSO_PRIMARY_SELECTION_FREQUENCIES.csv` |
| SI S13/S18/S19 | `build_cuag_integration.py::figures` for KRR; [`render_results.py::distributions`](../rerun_sisso_ev/analysis_code/render_results.py) for SISSO | All 150 saved test outcomes at each level and dimension |
| SI S20/S21 | [`render_orbital_publication.py::render`](../../sp_orbital_study/leakage_free_common33/code/render_orbital_publication.py), invoked by `render_rpi_results.py::orbital` | The separately identified paired orbital-control metrics in `rerun_rpi_corrected/{D1,D2}/results/KRR_PER_SPLIT_METRICS.csv` |

The SI names in this table are **file stamps** (`Figure__SNN.pdf`), not a
renumbering of the printed SI figures. The existing TikZ panels in
[`Manuscript/Figures/PanelFigures`](https://github.com/mdforti/2025_OctetBinariesML/tree/769b968e2b9fa1f62be593c06524c97a8a8133c7/Manuscript/Figures/PanelFigures)
own the panel layout and labels. The current detailed PFI cases remain
D1 Rec4 and D2 Rec6; this source audit does not change that choice.

Verification used the unmodified scripts and notebooks to generate temporary
outputs, followed by the existing paper panel assembly. **All 25 model-result
figure PDFs match the saved paper figures pixel-for-pixel at 90 dpi**, including
both detailed PFI figures and both nine-level PFI averages. The
[verification record](analysis/PAPER_PLOT_SCRIPTS_VERIFIED.json) contains the
per-figure dimensions, pixel differences, PDF hashes, and exact source commits
and SHA256 values. PDF byte hashes can differ because of creation metadata.
No paper PDF, input, model, SFS search, fit, calibration or permutation was
changed or rerun. The four initial main illustrations and S01 are outside
this numerical-model figure check. The newer full-pool SISSO and KRR scaling
trials were not substituted into the current paper figures.
