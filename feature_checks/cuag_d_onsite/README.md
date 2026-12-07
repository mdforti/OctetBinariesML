# Cu/Ag d onsite level check (R1.5/R3.6, issue #22)

For the sd-valent Cu and Ag, the model files that produced the recursion features
(old repo `octetbinariesdescriptors`, commit 84698b3) set the d onsite level to the
p column of the onsite table (Cu −0.578 eV, Ag −0.620 eV) instead of the d column
(Cu −4.837 eV, Ag −7.265 eV).

- `cuag_check.py WORK DATA`: WORK = `git archive 84698b3 HelperFunctions.py bopfox_keys.bx models 82OctBin.csv`
  (HelperFunctions patched only for newer pandas: onsite table built without `dtype=float`).
  Runs BOPfox (`bopfox_noenergy`, env `/scratch/AnacondaEnvironments/ml_datasets`) for the eight
  Cu/Ag halides in RS and ZB, with the original model files and with the d level corrected.
  Original files reproduce `data/*ResultsBondSpecific_wOnsites.pkl` to max |Δa_n| 1.8e-3, |Δb_n| 1.4e-4.
- `cuag_features.py`: rebuilds the 120 Diff/Ratio RS–ZB features of `data/Diff_&_ratio_rec_coeff_wo.csv`
  and gives the shift (corrected − original) in units of the feature's SD over the 82 compounds.
- `cuag_feature_shifts.csv`: median shift 0.15–0.65 SD, max 2.0–4.7 SD (mostly first-order a_1 features).

The ML models were not refitted with the corrected features.

## Corrected inputs for a rerun (2026-11-17)
- `Diff_&_ratio_rec_coeff_wo_cuag_d_fixed.csv`: drop-in replacement for `data/Diff_&_ratio_rec_coeff_wo.csv`
  (same rows/columns); only the 8 Cu/Ag halides differ (d onsite level = tabulated d level).
  Used as variant `C` of the fair test (feature_checks/lattice_volume/fair_test, Elysium 7231803).
- `RocksaltsResultsBondSpecific_wOnsites_cuag_d_fixed.pkl`, `ZincblendsResultsBondSpecific_wOnsites_cuag_d_fixed.pkl`:
  per-site `an`/`bn` with the Cu/Ag rows replaced (moments/normed_moments of those rows set to NaN; not recomputed).
- Not provided: the s/p(/d)-resolved coefficients of the orbital comparison; they would need a separate BOPfox run.
