# Finalized leakage-corrected octet-binary KRR and SISSO ensembles

The completed KRR ensembles now use one HDF5 package per dataset and feature level, plus one fixed-three-descriptor benchmark package per dataset. The model and weighting definitions below are unchanged. See [HDF5 storage, inference and recovery](HDF5_STORAGE.md) for the file layout and commands.


## Published code, results and model records

This branch supplies the finalized common33 KRR and SISSO++1.2.6 code and
detailed results for both datasets, all nine levels and150 original splits.
Member settings, fitting/calibration compound IDs, training audits, per-split
predictions, weights and native SISSO archives are included. All finite
outcomes, including negative R², are retained. Targets/errors use eV/atom.

Fitted HDF5 packages remain local. SISSO query calibration can be rebuilt from
the published native archives and validation inputs without refitting. KRR
refitting can reuse the published feature lists and training audits. See
[model-data availability](MODEL_DATA_AVAILABILITY.md) for exact commands and
dependencies. Current KRR detailed files replace the superseded loose-file
snapshot, which remains recoverable from Git history.

[PDF version](README.pdf). Regenerate it with `python -B documentation/build_readme_pdf.py`.

D1 and D2 contain the adopted common-grid results, with separate code, models,
calibration factors, figures, all metrics and saved member/query weights. Every
feature level and the corrected fixed-three reference use the same grid:

| Kernel | alpha | gamma | degree | coef0 | Candidates |
| --- | --- | --- | --- | --- | ---: |
| RBF | 0.01, 0.1, 1 | 0.01, 0.1, 1 | — | — | 9 |
| Polynomial | 0.01, 0.1, 1 | 0.01, 0.1 | 2, 3 | 0, 0.1 | 24 |

The total is 33 candidates for each member in every D1/D2 level. Parameters are
chosen by training validation; the selected parameter values may differ between
members. All nine levels and 150 original outer splits are complete.

| Dataset | Code and results | Compounds | Native ensembles |
| --- | --- | ---: | ---: |
| [D1](D1/README.md) | [Code](D1/code), [metrics](D1/results/FINAL_TRAIN_TEST_METRICS.csv), [local model layout](D1/README.md) | 82 | 1,350 |
| [D2](D2/README.md) | [Code](D2/code), [metrics](D2/results/FINAL_TRAIN_TEST_METRICS.csv), [local model layout](D2/README.md) | 78 | 1,350 |

Each dataset also contains150 fixed-three-reference ensembles. Saved SFS lists
were reused for the identical fitting compounds. Added grid candidates were
evaluated, changed winners refitted, validation calibration recalculated, and all
query weights/predictions replayed. The common grid matched native GridSearchCV
in the pilot. The full independent audit, adoption and inference replay are in
[verification records](documentation/COMMON_GRID_VERIFICATION.md).

Checkpoint paths are relative. All active fitted model files are retained locally inside
this package; they are not included in the source/result Git update. Prediction
with those matching files requires no experiment or storage path.
Superseded corrected fitted models have been removed. Compact former metrics and
method records remain as historical evidence. The original submitted-paper
directories/results outside this package are preserved.

SFS is performed once per member before fixed-feature hyperparameter tuning,
using that member's fitting pool. Validation-calibrated query weights replace
the historical 70/30 rule. The complete method and assessment limitations are
included in each dataset's code directory.

The D1/D2 train/test comparison plots include both horizontal benchmarks:
purple dotted lines for the old three-descriptor KRR reference used in our paper,
and orange dashed lines for the corrected three-descriptor KRR without SFS.
Training and test panels use their respective saved metrics. Historical metrics
that were not saved have no line. These benchmarks are distinct from the paper
and finalized AtomF/Rec1-Rec8 feature-level curves.

The original project directories and original paper model/results remain in
their original locations outside this directory. Historical trial runners are
kept only as source provenance inside this package, not as active trial folders.

## Completed SISSO ensembles

The finalized symbolic models use SISSO++ 1.2.6 with the original fixed search
settings, fitting-only KRR-SFS input lists and the same fitting/calibration/test
compound partitions as KRR. Each dataset has 2,700 evaluated ensembles across
both2D/3D dimensions, with 20 members and 150 splits at every level. Selection,
native coefficient fitting and validation calibration exclude outer-test targets.

SISSO uses the same validation-scale and normalized-precision functions as KRR,
with conditional OLS observation leverage in place of kernel geometry. The rule,
interpretation and references are in the dataset READMEs. Current results and
portable inference source are in [D1/SISSO](D1/SISSO/README.md) and
[D2/SISSO](D2/SISSO/README.md). The combined [metrics report](documentation/SISSO_METRICS_D1_D2.pdf)
and [CSV](documentation/SISSO_METRICS_D1_D2.csv) give all train/test metrics.
The same development partitions were reused; no fresh independent method-selection
confirmation, unrestricted-primary SISSO comparison or calibrated interval is claimed.

## Weighting scheme: exact calculation and interpretation

The finalized rule is `validation_calibrated_query_precision`, version 1.
It combines the predictions of 20 fitted KRR members using positive weights
that sum to one. A member's held-out validation errors set its calibration;
its kernel supplies a score for the particular compound being predicted.
There is no fixed 70/30 blend and no weighting by training errors.

This section describes the implementation in
[D1/code/final_krr_weighting.py](D1/code/final_krr_weighting.py) and
[D2/code/final_krr_weighting.py](D2/code/final_krr_weighting.py).
Both copies have scientific-core SHA256
`3c0f0ef17f59202d6d41d636bfbe0d6385feae43c0fc0e6d61feea2c2802be66`.
The same weighting rule is used for the retained reference with all three published features fixed and no SFS.

### 1. Which samples enter each step?

For each of the 150 saved outer splits, the following partitions are used:

| Dataset | Outer fitting/development pool | Outer test | Each member's fitting pool, F_j | Each member's calibration pool, V_j | Inner KRR tuning split within F_j |
| --- | ---: | ---: | ---: | ---: | --- |
| D1, 82 compounds | 73 | 9 | 65 | 8 | 52 fitting / 13 validation, repeated 10 times |
| D2, 78 compounds | 70 | 8 | 63 | 7 | 50 fitting / 13 validation, repeated 10 times |

Each of the 20 members has its own resample of the outer development pool.
Within a member, F_j and V_j are disjoint. Different members' fitting pools
overlap, and a compound held out for one member can be a fitting compound for
another member.

For the finalized nine-level ensembles, SFS is performed once on F_j, before
KRR parameter tuning with the selected features fixed. The member is then
fitted on all of F_j. Its V_j targets enter only the subsequent calibration.
The reference run with all three published descriptors fixed omits SFS.

The 9/8 outer-test targets do not enter member SFS, parameter tuning, fitting
or calibration. They are used to assess the saved ensemble. The 150 splits
produce 150 separate 20-member ensembles per feature level; the method does
not combine 3,000 members into one prediction.

### 2. Symbols and quantities

| Symbol | Meaning |
| --- | --- |
| j | KRR member number, 1 through 20 |
| x | The descriptor values of the compound being predicted |
| f_j(x) | Member j's predicted energy difference, in eV/atom |
| X_j | The matrix of fitting inputs in F_j, after that member's selected features and saved preprocessing |
| k_j | That member's fitted kernel, with its chosen parameters |
| alpha_j | Its positive scalar KRR regularization parameter |
| u_j(x) | A positive kernel variance score, before validation calibration |
| e_j(v) | Prediction minus reference energy on a validation compound v |
| c_j | A positive scale fitted from that member's validation errors |
| r_j(x) | The calibrated score c_j u_j(x), in squared-energy units |
| w_j(x) | The normalized weight used to combine that member's prediction |

### 3. Calculating u_j(x) from the fitted kernel

The kernel used here is exactly the member's fitted KRR kernel. For example,
an RBF kernel uses exp(-gamma times squared feature distance), while the
polynomial kernel uses (gamma times the feature dot product + coef0)^degree.
The saved preprocessing is applied before evaluating these kernels.

For n_j fitting compounds, construct:

$$
(\mathbf K_j)_{ab}=k_j(X_{j,a},X_{j,b}),\qquad
(\mathbf q_j(x))_a=k_j(X_{j,a},x).
$$

K_j is n_j by n_j; q_j(x) has n_j entries. For D1, these dimensions are
65 by 65 and 65, respectively; for D2, they are 63 by 63 and 63.
I below is the n_j by n_j identity matrix.

First calculate:

$$
v_j(x)=k_j(x,x)-\mathbf q_j(x)^\mathsf{T}
(\mathbf K_j+\alpha_j\mathbf I)^{-1}\mathbf q_j(x).
$$

The score used by the weighting code is:

$$
\boxed{u_j(x)=\alpha_j+\max\{v_j(x),0\}.}
$$

The implementation uses a Cholesky factor L_j of K_j + alpha_j I, solves
L_j z = q_j(x), and evaluates v_j(x) = k_j(x,x) - z^T z. It does not form an
explicit matrix inverse. The maximum with zero handles numerical roundoff;
the code rejects negative v_j beyond its numerical tolerance. Positive
alpha_j keeps u_j positive.

**Illustrative arithmetic:** for an RBF member, k_j(x,x) = 1. If alpha_j = 0.01
and the quadratic matrix term is 0.97, then u_j(x) = 0.01 + (1 - 0.97) = 0.04.
This is an example in kernel-score units, not an observed error of 0.04 eV/atom.

Once the selected features, preprocessing and KRR settings are fixed, this
calculation needs fitting inputs and query inputs, but no query target or
validation target. Those features and settings were themselves chosen using
fitting data, so this statement is conditional on the already fitted member.

### 4. What does this kernel score mean?

The mathematical reference is Gaussian process regression: Eq. 2.26 in
[Rasmussen and Williams, Chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
gives the latent-function variance v_j. The discussion on pp. 18-19 adds the
observation-noise variance for a future observation. Substituting alpha_j for
that parameter gives u_j, apart from the roundoff safeguard.
The KRR/GP mean correspondence is stated in
[Kanagawa et al., Proposition 3.6](https://arxiv.org/html/1807.02582v1).
Their averaged-loss convention uses sigma^2 = n lambda; our matrix convention
uses K + alpha I, so the corresponding diagonal parameter is alpha.

Under that interpretation, the kernel defines possible descriptor-to-energy
functions. The fitting information constrains their values. The term k_j(x,x)
is the prior variance; the subtracted term is its reduction from conditioning
on fitting data. Thus v_j is the remaining spread at x under those assumptions.
The added alpha_j is a noise-like floor. It is the KRR regularization setting
in this implementation, not a measured noise variance.

For this study, the physical target is an energy difference between crystal
structures. The score concerns our limited knowledge of the descriptor-to-energy
relationship. It does not describe thermal energy fluctuations, phonons,
quantum fluctuations, or a measured uncertainty of the DFT calculation.
It is also not the variation of the fitted KRR curve across compounds, nor
the sample variance of the 20 KRR predictions.

The score depends on the chosen descriptors, kernel, regularization and input
coverage. It does not guarantee that a small score means a small actual error.
It omits uncertainty from feature selection and parameter selection.

### 5. Actual prediction errors and validation calibration c_j

An actual signed error requires a known reference energy:

$$
e_j(v)=f_j(v)-y(v),\qquad v\in V_j.
$$

For example, a prediction of 0.20 eV/atom and reference of 0.25 eV/atom give a signed
error of -0.05 eV/atom and an absolute error of 0.05 eV/atom. This error is an observed
prediction/reference difference. In contrast, u_j is calculated without the
query reference energy and is not directly an error in eV/atom. Raw u_j values can
have different scales between kernels and feature sets.

For m_j validation compounds, the implemented calibration is:

$$
\boxed{c_j=\frac{1}{m_j}\sum_{v\in V_j}
\frac{e_j(v)^2+\epsilon}{u_j(v)},\qquad
\epsilon=10^{-6}\;\mathrm{eV/atom}^2.}
$$

This compares each validation squared error with its own kernel score, then
averages the ratios. It is not simply the validation MSE or inverse MSE.
The constant epsilon is the declared squared-error floor, equivalent to
(0.001 eV/atom)^2. It ensures a positive calibration even for zero validation errors;
it is not an experimentally measured energy uncertainty.

The calibrated score for any query is:

$$
\boxed{r_j(x)=c_j u_j(x).}
$$

This has squared-energy units and is used as a relative squared-error score.
It is not a guarantee of the true error variance or of calibrated error bars.

There is an explicit fitting criterion for c_j. With the KRR and u_j fixed,
our expression minimizes the following stabilized Gaussian scale loss over c > 0:

$$
\mathcal L_j(c)=\frac12\sum_{v\in V_j}
\left[\log\{c u_j(v)\}+
\frac{e_j(v)^2+\epsilon}{c u_j(v)}\right].
$$

Differentiating this criterion and setting the derivative to zero gives the
stated c_j. With epsilon = 0 it is the Gaussian negative log-likelihood for
zero-mean residuals with variances c u_j(v), up to constants; positive epsilon
is our stabilization of that criterion. A scale fit does not correct systematic
prediction bias or establish that the assumed residual distribution is correct.

### 6. Calculating the final weights and prediction

For the particular compound x:

$$
\boxed{w_j(x)=\frac{1/r_j(x)}{\sum_{k=1}^{20}1/r_k(x)},\qquad
\widehat y_{\rm ensemble}(x)=\sum_{j=1}^{20}w_j(x)f_j(x).}
$$

Lower calibrated scores receive larger weights. Every member is retained;
the weights are positive and sum to one. The combined prediction therefore
lies between the smallest and largest member predictions for that query.

For illustration with only two members, scores 0.01 eV/atom^2 and 0.04 eV/atom^2 give
inverse scores 100 and 25, and normalized weights 0.8 and 0.2. These numbers
follow from those example scores; they are not fixed percentages in the method.
The real ensemble normalizes over all 20 members.

The inverse-score formula minimizes the declared diagonal surrogate
sum_j r_j(x) w_j(x)^2 subject to weights summing to one. If the scores were
the true variances of independent, unbiased prediction errors, this would also
minimize ensemble error variance. Our members share fitting compounds and can
have correlated errors; the calibration does not estimate their full error
covariance. Accordingly, the rule is not claimed to be optimal for the true
ensemble MSE or to define a calibrated ensemble posterior distribution.

### 7. What is saved, and what changes for a new compound?

After training and calibration, each member's feature list, preprocessing,
kernel parameters, fitted coefficients and c_j are saved. They are not fitted
again when predicting a query. For a new descriptor vector x, the program
calculates f_j(x), u_j(x), r_j(x), and then w_j(x).

The weighting formula stays fixed; the numerical weights can change between
compounds. This is the meaning of query-dependent weighting. A saved or
"frozen" ensemble means the trained/calibrated state was saved before scoring;
it does not mean using one constant vector of 20 weights for every compound.

```mermaid
flowchart LR
    F["Member fitting data"] --> M["Fitted KRR member j"]
    M --> U["Query features: calculate u_j(x)"]
    M --> V["Own validation predictions and u_j(v)"]
    Y["Own validation reference energies"] --> C["Fit calibration c_j"]
    V --> C
    U --> R["r_j(x) = c_j u_j(x)"]
    C --> R
    R --> W["Normalize inverse scores over 20 members"]
    M --> P["Member prediction f_j(x)"]
    P --> E["Weighted sum of 20 predictions"]
    W --> E
```

The query's true energy is not an input to this prediction procedure.
`descriptor_frame` rejects target columns; `calibrate_member` checks disjoint
fitting/calibration IDs; `combine` performs the positive inverse-score
normalization. These functions are in each dataset's `final_krr_weighting.py`.
The portable inference entry point is `code/predict_final_ensemble.py` within
the chosen dataset directory.

### 8. Scope of the method and of the references

The cited literature supports the kernel/GP variance calculation and the
KRR/GP connection. The complete procedure used here—member-specific validation
scales, the stated error floor, and inverse-score pooling of these 20 KRRs—is
our modeling adaptation. Neither reference is presented as a validation of
this exact ensemble or a derivation from the material's microscopic physics.

Within each outer split, supervised member fitting and calibration exclude
that split's test targets. Inner KRR tuning scores are conditional on features
selected using the full member fitting pool. The partitions have also been
used repeatedly during method development, so the saved outer scores do not
constitute a fresh independent confirmation of all development choices.
D2 is the paper's fixed subset of D1, not an independent external dataset.
These qualifications concern interpretation of the existing calculations;
this documentation does not change the model or results.

### References

1. C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine
   Learning*, MIT Press (2006), ISBN 026218253X. Chapter 2, Eq. 2.26, p. 17;
   discussion of observation-noise addition on pp. 18-19 and Algorithm 2.1.
   [Author-hosted chapter](https://gaussianprocess.org/gpml/chapters/RW2.pdf).
   Supports the variance expression and its Gaussian process interpretation.
2. M. Kanagawa, P. Hennig, D. Sejdinovic and B. K. Sriperumbudur,
   *Gaussian Processes and Kernel Methods: A Review on Connections and
   Equivalences* (2018), arXiv:1807.02582. Section 3.3, Proposition 3.6, and
   Section 3.4. DOI: [10.48550/arXiv.1807.02582](https://doi.org/10.48550/arXiv.1807.02582).
   [Full text](https://arxiv.org/html/1807.02582v1).
   Supports the KRR/GP correspondence and discusses uncertainty/error
   interpretations under the relevant kernel assumptions.
