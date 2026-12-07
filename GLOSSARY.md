# Octet binaries ML: model evaluation

Terms for how the octet AB-compound datasets are partitioned to train, combine and evaluate the KRR and SISSO ensembles. They are used in the manuscript, the SI and the referee response.

## Datasets and features

**Energy difference** ($\Delta E_{AB}$):
The target: the difference of the DFT total energies per atom of compound AB in the rocksalt (RS) and zincblende (ZB) structures, in eV/atom; negative means RS is more stable. ZB stands for the tetrahedrally coordinated ZB/WZ family. Always written as the symbol $\Delta E_{AB}$.
The electronic source divides the RS-minus-ZB energy difference of its two-atom cells by two. A value per AB pair would be twice the stored target.
_Avoid_: formation energy, formation enthalpy, formation energy difference, $\Delta E$ without subscript

**D1**:
The full set of 82 octet AB compounds with their RS–ZB energy difference.
_Avoid_: full dataset, original dataset

**D2**:
The 78-compound subset of D1 without BN, C₂, LiBr and LiCl. It is a sensitivity study, not an independent dataset.
_Avoid_: clean dataset, outlier-free dataset

**Feature level**:
One of the nine fixed candidate feature sets: AtomF alone, or AtomF plus the recursion coefficients up to order N (AtomF+RecN, N = 1…8).
_Avoid_: feature set (when meaning the level), recursion order (when meaning the whole set)

## Partitions

**Outer split**:
One of the 150 random 90/10 partitions of a dataset into an outer training set and an outer test set.
_Avoid_: fold, outer fold, CV split

**Outer training set**:
The 90 % of an outer split that is available for everything fitted or chosen for that split.
_Avoid_: training set (unqualified)

**Outer test set**:
The 10 % of an outer split that is used only to score the finished ensemble.
_Avoid_: test set (unqualified), held-out set, sub-test

**Ensemble member**:
One of the 20 models in an ensemble, each built from its own resample of the outer training set.
_Avoid_: base model, sub-model

**Member fitting set**:
The part of the outer training set that one ensemble member uses for feature selection, hyperparameter tuning and its final fit.
_Avoid_: sub-training set

**Member validation set**:
The part of the outer training set held out from one ensemble member and used only to set that member's weight in the ensemble.
_Avoid_: sub-test set, calibration set

**Tuning folds**:
The splits inside a member fitting set used to choose that member's hyperparameters.
_Avoid_: validation set (unqualified), inner CV

## Protocols

These names appear only where protocols are compared (referee response, SI comparison). The main text has a single method and needs no protocol label.

**Original protocol**:
The protocol of the submitted manuscript: one feature selection on the whole dataset, then fixed 70/30 weights per member. It has feature-selection leakage.
_Avoid_: published results, paper results, reference model

**Leakage-free protocol**:
Any protocol in which feature selection, tuning, fitting and weighting for an outer split use only its outer training set.
_Avoid_: corrected protocol, strict protocol

**Fixed weighting**:
Ensemble weights that are the same for every predicted compound; in this project, the original 70/30 rule.
_Avoid_: 70/30 heuristic, static weights

**Compound-dependent weighting**:
Ensemble weights recomputed for each predicted compound from each member's expected error on it, scaled on that member's validation set.
_Avoid_: query weights, query-precision weighting, kernel-risk weighting, adaptive weights

## Evaluation

**Leakage**:
Any path by which outer test set compounds influence something fitted or chosen for the same outer split, making the test error optimistic.
_Avoid_: data snooping, contamination

**Failed split**:
An outer split whose ensemble has negative test R².
_Avoid_: invalid split, catastrophic split

## Publication

**Data package**:
The published descriptor tables (atomic and recursion features, as finally computed) and targets of D1 and D2.
_Avoid_: dataset (when meaning the files), input data

**Model package**:
The published trained ensembles of all feature levels of D1 and D2, with the reader that predicts from them.
_Avoid_: checkpoints, model dump

**NOMAD upload**:
One NOMAD project holding the AI Toolkit notebook, the data package and the model package; it receives a DOI when published.
_Avoid_: dataset (NOMAD legacy term), deposit (reserved for the Zenodo record)

**Deposit**:
The Zenodo record with the complete reproduction archive of the reported results.
_Avoid_: upload (reserved for NOMAD)

## Results, models and reproduction

**Aggregate result**:
A table that summarizes an ensemble evaluation, such as the metrics of every outer split or the selection frequencies of a feature level. Every number, table and figure of the paper is computed from aggregate results.
_Avoid_: raw results, outputs

**Per-split record**:
The files that describe one outer split of one ensemble: its predictions, member weights, member descriptions and training audit.
_Avoid_: split folder, loose files

**Fitted model**:
A trained ensemble member, or a whole trained ensemble, that can predict new compounds without being refitted.
_Avoid_: checkpoint (when meaning the model), package

**Paper campaign**:
A complete evaluation whose aggregate results appear in the paper: the KRR ensembles, the SISSO ensembles, the confirmation on new outer splits and the orbital comparison.
_Avoid_: rerun, final run

**Supporting check**:
A smaller evaluation that the response letter or the SI cites to answer a question, but whose results are not part of the main comparison, such as the feature-scaling test or the SISSO search without preselection.
_Avoid_: test run, side study

**Replot**:
Regenerating the numbers, tables and figures of the paper from the aggregate results alone.

**Replay**:
Recomputing reported predictions and metrics from the fitted models, without refitting.

**Refit**:
Repeating the complete model construction from the precomputed features: feature selection, tuning, fitting and weighting.
_Avoid_: rerun (when meaning a refit of the paper campaigns)

**Model bundle**:
The downloadable file that holds the fitted models and per-split records of one paper campaign on one dataset, for one release. A replay starts from it, and a refit is compared against it.
_Avoid_: data dump, upload, archive (unqualified)

**Release**:
A fixed state of the public repository that corresponds to one version of the paper: the first submission or the revision.
_Avoid_: snapshot, version (unqualified)

