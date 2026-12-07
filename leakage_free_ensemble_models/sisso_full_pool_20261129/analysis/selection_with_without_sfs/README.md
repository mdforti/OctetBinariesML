# SISSO selection with and without KRR-SFS

Completed 30 November 2026. The question is whether removing KRR-based primary
preselection changes the features and symbolic formulas selected by SISSO.
This is selection-frequency and stability analysis, rather than predictive
permutation importance.

## Matched comparison

The screened control is the corrected Cu/Ag d-onsite, corrected-`r_pi`, common-eV
SISSO campaign. The second arm is the completed full-primary-pool SISSO control.
Both use the original 150 outer splits, 20 members, SISSO++ 1.2.6, the same
native binary/build and declared search settings, and validation-calibrated
query-precision weighting. No fixed 70/30 weighting is used.

All nine feature levels and both descriptor dimensions are retained for D1
and D2: **108,000 paired dimensional models**, or 27,000 pairs in each of the
four dataset/dimension groups. Archive hashes, full numerical input and target
signatures, ordered fitting/validation memberships, test memberships, primary
unit declarations and native build identities were checked. Every pair passed.
No SFS search, native model fit, calibration, prediction or permutation was
performed for this analysis. Existing model and paper files are unchanged.

There is no single selected feature list for an ensemble of 20 SISSO members.
The analysis distinguishes three questions:

1. Which feature types appear anywhere across the large collection of fits?
2. Which features occur in the union of a particular ensemble's 20 members?
3. Which features and formulas are selected by the same individual member?

## Results

Most feature types occur somewhere in both collections, but the combinations,
frequencies and final symbolic formulas change substantially.

All-nine-level summaries below use Jaccard overlap, `shared / union`, for
feature sets. The global vocabulary counts a feature once if any member uses
it anywhere across nine levels. Ensemble overlap compares the union across
20 members at each matched outer split. Member overlap compares each paired
member. Exact formula matches compare complete unordered canonical formula
sets and do not compare fitted coefficients.

| Dataset | Dimension | Global feature vocabulary overlap | Mean 20-member ensemble overlap | Mean member feature overlap | Identical member formula sets |
|---|---|---:|---:|---:|---:|
| D1 | 2D | 96.58% | 47.11% | 14.74% | 0.559% |
| D1 | 3D | 99.17% | 57.12% | 16.19% | 0.048% |
| D2 | 2D | 96.67% | 43.62% | 15.07% | 0.026% |
| D2 | 3D | 100.00% | 56.61% | 15.82% | 0.000% |

For all 5,400 matched dataset/level/dimension/outer-split ensembles, the union
of selected primary features changes; none has exactly the same complete
union. This does not imply that every feature changes or that the two models
have no shared physical information. The global vocabulary overlap shows the
opposite: many of the same feature types remain available to interpretation,
but their frequency and combinations depend strongly on the input screen.

In 99.24%, 99.91%, 99.96% and 100% of member pairs (D1 2D, D1 3D, D2 2D and
D2 3D respectively), the full-pool model uses at least one primary feature that
SFS excluded from its paired member's input pool. The matched-member table
separates those gains from features that were available to both members but
were selected only by full-pool SISSO.

Some examples of primary term-selection frequency, pooled over all nine levels:

| Dataset | Dimension | Feature | With SFS | Without SFS |
|---|---|---|---:|---:|
| D1 | 2D | `Diff_RS_ZB_a_3_ave` | 36.08% | 4.68% |
| D1 | 2D | `Diff_RS_ZB_b_2_min` | 9.22% | 33.30% |
| D1 | 3D | `Ratio_RS_ZB_a_3_ave` | 4.73% | 20.88% |
| D2 | 2D | `Diff_RS_ZB_a_3_ave` | 38.08% | 39.07% |
| D2 | 2D | `Z_B (nuc_charge)` | 0.24% | 25.25% |
| D2 | 3D | `period_A (unitless)` | 3.50% | 17.38% |

`IP_A` becomes less frequent in all four groups. On D1 the averaged third-order
`a` difference becomes much less frequent, while the minimum second-order `b`
difference and averaged third-order `a` ratio become more frequent. On D2 the
averaged third-order `a` difference remains prominent, particularly in 2D;
`Z_B` and `period_A` become more frequent without SFS. These are observed
selection shifts, not measures of physical causality or an explanation of the
accuracy difference on their own.

## Counting and interpretation

- A 2D/3D member has two/three symbolic formulas. Each formula can contain
  several original primary features.
- A feature is counted once per formula containing it, even if repeated inside
  that formula. Per-level fractions divide by 6,000 terms (2D) or 9,000 (3D).
  Several primaries can occur in one term, so feature percentages need not sum
  to 100%. This reproduces the existing paper counting convention.
- Nine-level pooled fractions divide by 54,000/81,000 terms. A recursion feature
  has zero occurrences below its eligible order, as in the paper's equal-nine-
  level average. The CSV also reports frequency over eligible levels, and the
  heatmaps mark ineligible cells gray.
- The main frequency table separates SFS input availability, actual SISSO use,
  and selection conditional on availability. Supplying a feature to SISSO is
  not counted as selecting it.
- Symbolic trees replace each member's `f0`, `f1`, etc. with actual feature
  names. Operator spellings are normalized, and operands of addition,
  multiplication and absolute difference are sorted. Term order is ignored.
  General algebraic equivalence, reassociation, scale/sign absorption into
  coefficients and equivalence of different formulas are not claimed.
- Counts and overlaps are unweighted selection statistics. Query-dependent
  ensemble weights do not define one fixed feature-contribution ranking.
  No coefficient-magnitude or causal-importance interpretation is made.
- Split SDs describe variation of the 150 split means over 20 matched members.
  Members and overlapping outer splits are not independent repetitions; no
  independent-sample confidence interval or significance claim is made.
- The native solver was not rerun to separate possible run variation from
  changes caused by the larger candidate pool. These are the observed
  selections of the two completed, matched protocols.

## Files

- [Primary comparison plot](plots/PRIMARY_SELECTION_COMPARISON.pdf) and
  [PNG](plots/PRIMARY_SELECTION_COMPARISON.png): all four groups, same feature
  order for the two workflows within each panel.
- [Agreement by recursion level](plots/SELECTION_OVERLAP_BY_LEVEL.pdf).
- Four `plots/PRIMARY_SELECTION_HEATMAP_<dataset>_<dimension>D.pdf` figures:
  with-SFS frequency, full-pool frequency and their difference.
- `PRIMARY_FEATURE_FREQUENCIES.csv`: all eligible primaries, levels and
  dimensions, including input availability and actual member/term use.
- `PRIMARY_NINE_LEVEL_COMPARISON.csv`: every primary's pooled frequencies.
- `MATCHED_MEMBERS.csv.gz`: all 108,000 paired member comparisons.
- `OVERLAP_BY_LEVEL.csv`, `OVERLAP_BY_SPLIT.csv`, `OVERLAP_ALL_NINE.csv`:
  member-level agreement summaries.
- `ENSEMBLE_PRIMARY_OVERLAP_*`: unions across the 20 members, separately from
  individual-member statistics.
- `FEATURE_VOCABULARY_*`: unique feature types used anywhere across fits.
- `SYMBOLIC_TERM_COMPARISON.csv.gz` and `TOP_SYMBOLIC_TERMS.csv`: formula counts,
  source-feature sets and LaTeX strings; all levels and dimensions.
- `ATOMIC_RECURSION_TERM_USAGE.csv`: mutually exclusive atomic-only,
  recursion-only and mixed terms.
- `records/*.jsonl.gz`: compact selected expressions, candidate masks and
  membership signatures. These allow the comparison to be repeated without
  copying the HDF5 model archives.

## Reproduce

From the `sisso_full_pool_20261129` directory, using Python with NumPy, h5py,
pandas and Matplotlib:

```sh
python code/selection_analysis/compare_selection.py \
  --with-sfs analysis/selection_with_without_sfs/records/with_sfs.jsonl.gz \
  --without-sfs analysis/selection_with_without_sfs/records/without_sfs.jsonl.gz \
  --specification code/selection_analysis/SELECTION_COMPARISON_SPEC.json \
  --control ../rerun_cuag_d_corrected \
  --output analysis/selection_with_without_sfs

python code/selection_analysis/plot_selection.py analysis/selection_with_without_sfs
```

`selection_records.py --help` describes the optional archive extraction stage.
The screened archive root is
`/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117`.
The full-pool archive root is
`/scratch/hpc-prf-acetms/hpcroku/octet_sisso_full_pool_20261129` on PC2.
Each archive is verified against its expected SHA256 before export. The
primary-label formatter is copied unchanged from the existing paper helper.

## Verification

`COMPARISON_VERIFIED.json` records all matched-pair checks and exact
reproduction of **2,571 published screened primary-frequency rows and 92,076
published symbolic-term rows**. `ENSEMBLE_SUMMARIES_VERIFIED.json` records
independent set/count checks of all paired-member rows and 5,400 ensemble
unions. `PLOTS_VERIFIED.json` binds plots and plotted arrays to the checked
summary tables. The final analysis receipt pins the source and output hashes.
The fitted HDF5 archives remain at their existing locations and are not
included in this analysis package.
