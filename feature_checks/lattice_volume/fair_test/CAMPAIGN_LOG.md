# CAMPAIGN_LOG: fair test of the ZB-volume and Cu/Ag d-level fixes (R1.5/R3.6, issue #22)

Purpose: does correcting the descriptor geometry (ZB at equal nearest-neighbour distance, a_ZB = (4/sqrt3)(r_A+r_B))
and/or the Cu/Ag d onsite level change the KRR results, once feature selection is redone on the corrected features?
The proxy refit (saved SFS lists) is biased against the fixes; this campaign removes that bias.

- Variants (feature tables in `data/<variant>/data/`): `base` (current features), `C` (Cu/Ag d fixed),
  `V` (ZB equal-NN volume), `VC` (both). All with the corrected r_pi (`--fix-rpi`), as in the r_pi rerun (#29).
- Protocol: identical to the final package (seed-42 outer splits and member partitions from `--source rk`), with SFS redone by
  RK's algebraic scorer (`algebraic_sfs.py`, exact; gate below), common33 tuning, refit, validation calibration, weighting.
- Jobs: `jobs_<variant>.txt` (dataset level split); `tasks_fair.txt` = 9,900 (variant, line) pairs, heavy levels first.
  base: D1/D2 levels 0-8; C/V/VC: levels 1-8; 150 splits each.
- Destination: Elysium `Projects/2025_OctetBinariesML/feature_checks/lattice_volume/fair_test/results/<variant>/D?/results/level_XX/split_NNN/`
  (untracked; summary CSV will be committed). Cluster: Elysium, partition think_cpu_filler (2 x EPYC 9645, 192 cores), 3 h limit.
- Done check: 9,900 DONE.json; base must reproduce RK's r_pi rerun (D1 Rec4 mean test RMSE 0.06531, D2 Rec6 0.04532 eV/atom).

## Gates (2026-11-13, aberdeen)
- Driver without r_pi fix reproduces the published package, D1 Rec4 / D2 Rec6 split 0: SFS lists 20/20, max |dpred| 1.8e-11 / 9.5e-13 eV/atom.
- Driver with r_pi fix reproduces RK's MF_comparison exports (rerun-rpi-corrected e9fdce83a9) split 0: SFS 20/20, params 20/20,
  max |dpred| 2.4e-11 / 7.0e-13 eV/atom, weights <= 2.6e-10.

## Events
- 2026-11-13 ~14:00–15:05 CET: array 7231803 (4 x think_cpu_filler nodes, 192 workers each), all 4 tasks COMPLETED (max 1:03 h); 9,900/9,900 DONE, no worker errors.
- Done check: base reproduces RK's r_pi rerun (D1 Rec4 0.0653 vs 0.06531; D2 Rec6 0.0453 vs 0.04532 eV/atom). Summary: `FAIR_SUMMARY.csv` (code/fair_summary.py).
- Result: with full reselection, V and VC are worse than base from Rec3 on (D1 Rec4 0.088/0.097 vs 0.065; D2 Rec6 0.084/0.092 vs 0.045), better only at Rec1–2 on D1; C is mixed (D1 Rec4 0.069, D2 Rec6 0.053, D2 Rec3 0.046 vs 0.051). No fix improves the reported cases.
- 2026-11-13 evening: Vegard variants added (user's suggestion; ZB keeps the RS lattice parameter, equal volume per atom):
  `G`  = cell volume from atomic sphere volumes of the Slater radii, V_atom = (2pi/3)(r_A^3+r_B^3) (scale vs current 0.806-1.076);
  `Gn` = V_atom = 4(r_A^3+r_B^3) (r_A=r_B unchanged; scale 1.00-1.34), with the A-B cutoff scaled to 1.1 x RS NN distance.
  BOPfox scripts `../vegard_check.py`, `../vegard_gn.py` (normed-moment print overflow at compressed cells patched; not used).
  Feature shift vs current: G median 0.32 SD, Gn 0.06 SD. Jobs `jobs_G.txt`, `jobs_Gn.txt`, tasks `tasks_vegard.txt` (4,800), run with TASKS=tasks_vegard.txt.
- 2026-11-14 00:00–00:36 CET: array 7239040 (Vegard G, Gn), 4 tasks COMPLETED; 4,800/4,800 DONE, no worker errors. `FAIR_SUMMARY.csv` now has all six variants.
- Result: G (Vegard, sphere volumes) has almost no failed D1 splits (0 at Rec3-4, Rec6-8) but higher mean and median RMSE than base (D1 Rec4 0.083 vs 0.065; D2 Rec6 0.080 vs 0.045). Gn is worse than base at all recursion levels from Rec3 on. Current features remain best in mean/median RMSE.

## 2026-11-24: Vegard geometries with the corrected Cu/Ag d level (GC, GnC), aberdeen
- Decision 24 Nov: RK's corrected-d-level run is the final result, so the reference-geometry comparison (R3.6) needs its variants with the same correction.
- BOPfox for the 8 Cu/Ag halides in G and Gn (`../vegard_cuag.py`, fixd_ model files of cuag_check.py, Gn with the scaled A-B cutoff). Builder check: the stored G/Gn Cu/Ag rows are rebuilt from the earlier raw outputs to 4.4e-16.
- Feature tables `data/GC`, `data/GnC`: G/Gn with the 8 Cu/Ag rows replaced; all other rows byte-identical. Cu/Ag shifts: GC median 0.44, max 5.3 SD; GnC median 0.20, max 4.8 SD.
- Base (`C`, = RK's corrected run) and `VC` exist already (Elysium 7231803). Run scope: only the reported cases D1 Rec4 / D2 Rec6 (letter R3.6), 150 splits each, 600 jobs (`tasks_cuag_geom.txt`, `run_local.sh`, 16 workers, ~400 s per job).
- Destination: `results/GC`, `results/GnC` (untracked). Done check: 600 DONE.json.
- 2026-11-24 14:01 – 2026-11-25 ~00:50 CET, aberdeen (16 workers): 600/600 DONE, no worker errors. Summary `FAIR_SUMMARY_CUAG_GEOM.csv`.
- Result (mean test RMSE, eV/atom; failed splits): present construction (C, = final run) D1 Rec4 0.0686 (4), D2 Rec6 0.0525 (1);
  GC 0.0827 (0) / 0.0759 (0); GnC 0.1017 (7) / 0.0783 (1); VC 0.0971 (7) / 0.0918 (6). The present construction stays best with the
  corrected Cu/Ag levels; letter R3.6 updated (D1 0.069 vs 0.083–0.102; D2 0.053 vs 0.076–0.092).

## 2026-11-30: GC/GnC at D2 Rec4, aberdeen
- Reason: Rec4 is now the one detailed level for both datasets (issue #55); the corrected-Cu/Ag Vegard variants exist for D2 only at Rec6. The letter (R3.6) keeps "in the two cases tested" for now (user decision); these runs complete D2 Rec4.
- Run: `TASKS=tasks_cuag_geom_d2rec4.txt NPAR=8 ./run_local.sh` (300 jobs: GC and GnC, D2 level 4, 150 splits; job-list lines 1351-1500). 8 workers to leave the machine usable; ~400 s per job, about 4 h.
- Destination: `results/GC/D2/results/level_04`, `results/GnC/D2/results/level_04` (untracked). Done check: 300 new DONE.json; then `code/fair_summary.py`.
- Started 2026-11-30 17:05 CET.
- 2026-11-30 17:05 - 20:50 CET, aberdeen (8 workers): 300/300 DONE, no worker errors. `FAIR_SUMMARY_CUAG_GEOM.csv` now has D1 Rec4, D2 Rec4 and D2 Rec6 for GC/GnC (the four earlier rows reproduced to 1e-16).
- Result D2 Rec4 (mean test RMSE, eV/atom; failed splits): present construction (C) 0.0524 (0); GC 0.0700 (0); GnC 0.0768 (3); VC 0.0856 (5). The present construction stays best. Letter R3.6 now quotes Rec4 for both datasets (D1 0.069 vs 0.083-0.102; D2 0.052 vs 0.070-0.086).

