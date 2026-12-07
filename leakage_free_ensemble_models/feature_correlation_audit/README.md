# Correlations among selected descriptors and permutation importance

This analysis examines dependence among SFS-selected descriptors and its
effect on the interpretation of KRR permutation feature importance (PFI).
It uses the fitted D1 and D2 ensembles with corrected Cu/Ag d onsite energies,
corrected `r_pi`, unscaled descriptors and the common 33-candidate KRR grid.
The model protocol is defined in
[PROTOCOL.json](../rerun_cuag_d_corrected/code/PROTOCOL.json).

## Methods

Both datasets include AtomF and AtomF+Rec1–Rec8, 150 outer splits and 20 KRR
members per ensemble: 54,000 members and 2,700 ensembles in total.

| Dataset | Compounds | Outer training | Outer test | Member fitting | Member validation |
|---|---:|---:|---:|---:|---:|
| D1 | 82 | 73 | 9 | 65 | 8 |
| D2 | 78 | 70 | 8 | 63 | 7 |

Pearson and Spearman correlations are calculated between each member's
selected descriptors using its fitting compounds. Pair summaries report
co-selection counts separately from valid correlation counts. Constant and
near-constant columns have undefined correlations. Absolute correlations
of at least 0.90 are flagged, with 0.80 used as a sensitivity threshold.
Spearman correlations use average ranks for ties. Numerical and entropy
effective ranks are calculated by SVD of centered, unit-variance columns.
Effective rank describes the matrix spectrum; it does not count physical
mechanisms.

Ensemble-level correlations use the union of member selections and the
outer-training compounds. Within each outer split, complete-linkage
clustering uses distance `1 - abs(Spearman)` and a cut at 0.1. Every pair
within a group must therefore have absolute Spearman correlation of at
least 0.90. Groups are defined from training data before test evaluation.

Grouped PFI jointly permutes all columns of a group with the same row
permutation. It measures the increase in outer-test MAE using the original
20 permutations per split. Member models and validation calibration scales
remain fixed; query-dependent ensemble weights are recomputed for each
perturbed input. PFI therefore measures reliance of the complete weighted
ensemble. No model fitting or feature selection is repeated.

Groups can differ between splits. Results are summarized by exact group
membership and include the number of splits in which that group occurs.
All finite outcomes, including negative importances, are retained. Split
SDs are descriptive population SDs; the overlapping splits and members are
not independent replications.

## Results

SFS retains strongly correlated descriptors. Of 54,000 member selections,
52,221 (96.7%) contain a pair with absolute Pearson or Spearman correlation
at least 0.90. Every ensemble has a strongly correlated pair in its combined
selected set. No constant or near-constant selected columns were found.

| Case | Members containing a strong pair | Mean selected descriptors | Mean selected descriptors with a strong partner |
|---|---:|---:|---:|
| D1 Rec4 | 2,943/3,000 (98.1%) | 21.10 | 11.61 |
| D2 Rec6 | 2,927/3,000 (97.6%) | 20.43 | 8.04 |

The inputs also contain exact dependencies:

- `Val_elec_A + Val_elec_B = 8` for every compound in both datasets.
  Permuting either descriptor independently can violate this octet constraint.
- For difference descriptors a1–a4 and b1–b5, `ave = (min + max)/2`
  holds within 1e-12 in both datasets. This identity does not hold for every
  higher order or for the corresponding ratios. All 66 identity checks,
  including those that fail, are retained in
  [DATA_IDENTITY_CHECKS.csv](analysis/DATA_IDENTITY_CHECKS.csv).

Strongly correlated pairs also include IP/HOMO descriptors and difference/
ratio versions of recursion coefficients. In D1 Rec4, the averaged a3
difference and ratio are co-selected in 695 members, with median fitting-set
Spearman correlation approximately -0.980.

All 51,616 non-singleton group occurrences were evaluated across the 2,700
ensembles. Selected grouped-PFI results are shown below. Errors are in
eV/atom; means condition on the stated exact-group occurrences.

| Case and group | Occurrences | Joint PFI | Sum of individual PFI |
|---|---:|---:|---:|
| D1 Rec4: averaged a3 difference + ratio | 149/150 | 0.117877 | 0.112942 |
| D1 Rec4: b1 difference, average + minimum + maximum | 116/150 | 0.067259 | 0.035715 |
| D1 Rec4: IP_A + HOMO_A | 150/150 | 0.034321 | 0.052244 |
| D2 Rec6: averaged a3 difference + ratio | 121/150 | 0.078963 | 0.076330 |
| D2 Rec6: IP_A + HOMO_A | 150/150 | 0.024769 | 0.039420 |

The averaged a3 difference/ratio group remains prominent among recurrent
groups in these cases. Individual importances are not additive: differences
between joint PFI and the sum of individual values can reflect dependence,
interactions and changes in ensemble weights. These differences are not
estimates of bias or correction factors.

## Interpretation and limitations

SFS optimizes predictive performance without imposing descriptor independence.
Individual PFI therefore cannot establish separate physical contributions
of strongly dependent descriptors. Pearson and Spearman correlations also
do not capture every nonlinear or multivariate relationship.

Pairwise clustering leaves some exact dependencies between groups. For
example, the a3 difference average, minimum and maximum are all present in
every D1 Rec4 ensemble union, but they span different correlation groups.
Permuting the average/ratio group can still break the identity relating the
average to the minimum and maximum. Of the co-present verified constraint
occurrences, 784/1,084 in D1 Rec4 and 745/1,045 in D2 Rec6 span multiple
groups; these counts refer to split–constraint combinations.

Grouped PFI measures joint model reliance under the specified perturbation.
It does not identify unique causal contributions or guarantee physical
consistency with descriptors outside the group. Interpretation at the
descriptor-family level requires groups that preserve known construction
relationships and explicit consideration of remaining between-group
dependence. Conditional PFI would additionally require a defensible model
of the conditional descriptor distribution.

## Data and reproducibility

| Output | Contents |
|---|---|
| [LEVEL_SUMMARY.csv](analysis/LEVEL_SUMMARY.csv) | Correlation prevalence and rank diagnostics for all levels |
| [MEMBER_DIAGNOSTICS.csv.gz](analysis/MEMBER_DIAGNOSTICS.csv.gz) | Selected descriptors and diagnostics for every member |
| [SELECTED_PAIR_CORRELATIONS.csv.gz](analysis/SELECTED_PAIR_CORRELATIONS.csv.gz) | Conditional correlations and co-selection denominators |
| [FEATURE_CORRELATION_PFI.csv](analysis/FEATURE_CORRELATION_PFI.csv) | Per-feature PFI and correlation exposure |
| [GROUP_DEFINITIONS.jsonl.gz](analysis/GROUP_DEFINITIONS.jsonl.gz) | Training-defined group memberships |
| [GROUP_PFI_PER_SPLIT.csv.gz](analysis/GROUP_PFI_PER_SPLIT.csv.gz) | Grouped permutation losses |
| [GROUP_PFI_EXACT_MEMBERSHIP_SUMMARY.csv](analysis/GROUP_PFI_EXACT_MEMBERSHIP_SUMMARY.csv) | Group means, SDs and occurrence counts |
| [EXACT_CONSTRAINT_GROUP_COVERAGE.csv.gz](analysis/EXACT_CONSTRAINT_GROUP_COVERAGE.csv.gz) | Exact dependencies retained within or split across groups |
| [figures/](figures/) | Correlation prevalence, heatmaps and grouped-PFI comparisons |

Heatmaps display the 18 highest existing PFI features, with cells suppressed
when fewer than 30 valid co-selections are available. Grouped-PFI plots show
the ten highest conditional group means among exact groups occurring in at
least 30 splits. These display filters do not remove data from the tables.

All selected-feature lists and partition boundaries were checked, and all
1,296 saved feature/level PFI means and selection counts were reproduced.
Independent numerical checks and full-predictor comparisons are recorded in
[INDEPENDENT_VERIFICATION.json](analysis/INDEPENDENT_VERIFICATION.json) and
[GROUP_PFI_VERIFIED.json](analysis/GROUP_PFI_VERIFIED.json). Source archive
locations and checksums are in
[AUDIT_VERIFIED.json](analysis/AUDIT_VERIFIED.json); numerical settings and
package versions are in [SPECIFICATION.json](code/SPECIFICATION.json) and
[RUN_ENVIRONMENT.json](code/RUN_ENVIRONMENT.json).

From this directory, using the recorded Python environment and retained
model archives:

```bash
python code/audit.py
python code/grouped_pfi.py --workers 4
python code/verify_analysis.py
python code/render_diagnostics.py
```

`audit.py` and `grouped_pfi.py` accept `--archive-root` to specify the archive location.
The rendering script reproduces the diagnostic figures from the analysis
tables. Source and output checksums are recorded in
[FINAL_VERIFIED.json](analysis/FINAL_VERIFIED.json).

## References

- [Scikit-learn: permutation importance with correlated features](https://scikit-learn.org/stable/modules/permutation_importance.html#misleading-values-on-strongly-correlated-features).
- [Hooker, Mentch and Zhou (2021): unrestricted permutation and extrapolation](https://doi.org/10.1007/s11222-021-10057-z).
- [Au et al. (2022): grouped feature importance](https://doi.org/10.1007/s10618-022-00840-5).
