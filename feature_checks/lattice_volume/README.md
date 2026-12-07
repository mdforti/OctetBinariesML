# Lattice-parameter checks (R1.5 sensitivity; ZB volume)

- `vol_check.py WORK DATA OUT`: BOPfox for all 82 compounds (WORK as in `../cuag_d_onsite/README.md`):
  RS/ZB at a = 2(r_A+r_B) (reproduction of `data/*ResultsBondSpecific_wOnsites.pkl`),
  ZB at a_ZB = (4/sqrt3)(r_A+r_B) (equal nearest-neighbour distance, `ZB_eqNN`), and RS/ZB at 0.95a and 1.05a.
  Output: `vol_results.json.gz`.
- `cuag_eqnn.py`: Cu/Ag halides, ZB at a_ZB with the corrected d onsite level.
- `build_variants.py SCRATCH REPO`: rebuilds the 120 RS–ZB features; writes variant tables V (ZB eqNN),
  C (Cu/Ag d fixed), VC (both) and prints the ±5 % sensitivity.

Results (feature shift in SD of each feature over the 82 compounds):
- ±5 % in a (both structures): median 0.10–0.11 SD, 90th percentile 0.47–0.51; median Spearman rank
  correlation with the original 0.93–0.94 (min 0.59–0.67).
- ZB at equal nearest-neighbour distance: median 0.70 SD, 90th percentile 2.0; 75/120 features shift by >0.5 SD in median.
- Reproduction: max |Δ| < 1e-2 except a_8 of KF, RbF, CsF (s-only metals; numerically unstable, up to 4.3).

History: the 2021 canonical/sp notebooks used latpar_zb = (4/sqrt3)(r_A+r_B); the bond-specific workflow
(8a1023d, 2021-07-12) and the refactor that produced the data (84698b3) build ZB with the RS lattice parameter.
