# CAMPAIGN_LOG: confirmation run seed 20261106 with the final method (common33)

Purpose: fresh-split check of the FINAL leakage-free method (common 33-candidate KRR grid + validation-calibrated
compound-dependent weighting), for referee comments R1.1/R3.1/R3.5. Separate campaign token: never pooled with the
original-grid confirmation run (`../confirmation_seed20261106`) or with the development splits (seed 42).

- Inputs: the 150 new outer splits (ShuffleSplit(150, 0.1, random_state=20261106)) and each member's fitting-only
  SFS list from `../confirmation_seed20261106/D?/results/level_XX/split_NNN/ENSEMBLE_SUMMARY.json`.
- Per member: re-tune on the common33 grid (ten 80:20 tuning folds), refit, calibrate on the member validation set,
  exactly as `../D?/code/refit_ensemble.py`; weighting core sha256 3c0f0ef1... unchanged.
- Weightings reported: C (final), F (original 70/30), equal (bagging), 1/val MSE, 1/val RMSE, 1/val MAE.
- Gate (2026-11-12): on RK's seed-42 splits (D1 L4 s0, D2 L6 s0) the driver reproduces RK's final predictions to
  1.8e-11 / 9.5e-13 eV/atom; bagging equals the mean of RK's components to 5e-12.
- Host: aberdeen, python 3.11, numpy 1.26.4, pandas 2.0.0, scikit-learn 1.3.0 (RK used 1.6.1; gate agreement 1e-11).
- Job list: `jobs_common33.txt` (2,700 tasks), 12 workers via xargs, driver `code/refit_common33.py`.
started 2026-11-12T19:53:41+01:00
finished 2026-11-12T20:41:57+01:00
summary: code/summarize.py -> SUMMARY_common33.csv; 2700/2700 done, 0 failed
