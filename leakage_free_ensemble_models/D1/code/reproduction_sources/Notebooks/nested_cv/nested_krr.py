"""Training-only feature, hyperparameter, and recursion-order selection.

The outer test set is deliberately absent from ``fit_ensembles``'s interface.
SFS is repeated on each inner training partition, not loaded from the historical
selected_features.txt files. See README.md for the full validation hierarchy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ParameterGrid, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RECURSION = re.compile(r"^(?:Diff|Ratio)_RS_ZB_[ab]_(\d+)_(?:ave|min|max)$")
LEGACY_EXCLUSIONS = ("BN", "C2", "LiBr", "LiCl")


@dataclass(frozen=True)
class ValidationConfig:
    outer_splits: int = 150
    outer_test_size: float = 0.10
    members: int = 20
    member_test_size: float = 0.10
    tuning_splits: int = 10
    tuning_test_size: float = 0.20
    sfs_folds: int = 10
    levels: tuple[int, ...] = tuple(range(9))
    max_features: int | None = None
    scale: bool = False
    seed: int = 42
    sfs_jobs: int = 1

    def __post_init__(self):
        if min(self.outer_splits, self.members, self.tuning_splits) < 1:
            raise ValueError("Split and ensemble counts must be positive")
        if self.sfs_folds < 2:
            raise ValueError("SFS must use at least two training-side folds")
        for value in (self.outer_test_size, self.member_test_size, self.tuning_test_size):
            if not 0 < value < 1:
                raise ValueError("All holdout fractions must lie between zero and one")
        if not self.levels or tuple(sorted(set(self.levels))) != self.levels:
            raise ValueError("Recursion levels must be a nonempty sorted unique tuple")
        if not all(0 <= level <= 8 for level in self.levels):
            raise ValueError("Available recursion levels are 0 (atomic) through 8")
        if self.max_features is not None and self.max_features < 1:
            raise ValueError("max_features must be positive or None")
        if not 1 <= self.sfs_jobs <= 4:
            raise ValueError("Use one to four SFS workers; unrestricted parallelism is disabled")


def original_parameter_grid(dataset: str) -> dict[int, list[dict]]:
    """Preserve the dataset- AND level-specific grids in all 18 old notebooks.

    D1's atomic notebook includes polynomial gamma=0.1; its recursion notebooks
    do not. D2 uses a third grid. Keep these existing choices explicit rather
    than attributing an additional grid change to the leakage correction.
    """
    if dataset not in ("D1", "D2"):
        raise ValueError("Expected D1 or D2")
    return {level: list(ParameterGrid([
            {"kernel": ["rbf"], "alpha": [0.01, 0.1, 1], "gamma": [0.01, 0.1, 1]},
            {"kernel": ["poly"],
             "alpha": [0.01, 0.1, 1] if dataset == "D1" else [0.01, 0.1],
             "gamma": [0.01] if dataset == "D1" and level > 0 else [0.01, 0.1],
             "degree": [2, 3], "coef0": [0, 0.1]},
        ])) for level in range(9)}


def load_dataset(repo: Path, dataset: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Load raw features without fitting a filter or reading globally selected features.

    D2 is explicitly a legacy, globally curated sensitivity analysis. It cannot
    provide an independent assessment of the original outlier-removal procedure.
    """
    atomic = pd.read_csv(repo / "data/all_atomic_features.csv", index_col=0)
    recursion = pd.read_csv(repo / "data/Diff_&_ratio_rec_coeff_wo.csv", index_col=0)
    if not atomic.index.is_unique or not recursion.index.is_unique:
        raise ValueError("Compound IDs must be unique")
    if set(atomic.index) != set(recursion.index):
        raise ValueError("Atomic and recursion feature tables have different compounds")
    if set(atomic.columns) & set(recursion.columns):
        raise ValueError("Atomic and recursion feature names overlap")
    df = atomic.join(recursion)
    if dataset == "D2":
        df = df.drop(index=list(LEGACY_EXCLUSIONS))
    elif dataset != "D1":
        raise ValueError("Expected D1 or D2")
    y = df.pop("energy_diff").astype(float)
    X = df.astype(float).replace([np.inf, -np.inf], np.nan)
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Targets must be finite; do not remove samples after inspecting test targets")
    metadata = {
        "dataset": dataset,
        "n_samples": len(X),
        "assessment_scope": "full_82_compound_dataset" if dataset == "D1" else
            "conditional_on_legacy_global_outlier_exclusions",
        "excluded_compounds": [] if dataset == "D1" else list(LEGACY_EXCLUSIONS),
        "raw_sources": ["data/all_atomic_features.csv", "data/Diff_&_ratio_rec_coeff_wo.csv"],
    }
    return X, y, metadata


def feature_names_for_level(columns, level: int) -> list[str]:
    """A deterministic descriptor definition; does not learn from any sample values."""
    names = []
    for name in columns:
        if name == "energy_diff":
            raise ValueError("The target must never be present in X")
        match = RECURSION.fullmatch(name)
        if match:
            if 1 <= int(match.group(1)) <= level:
                names.append(name)
        elif name.startswith(("Diff_", "Ratio_")):
            raise ValueError(f"Unrecognized recursion descriptor: {name}")
        else:
            names.append(name)
    if not names:
        raise ValueError("No candidate features at this recursion level")
    return names


def make_predictor(params: dict, scale: bool = False) -> Pipeline:
    """The imputer and optional scaler are refitted with each model, including SFS CV.

    Current level-1..8 features are finite. Median imputation is a training-only
    policy for future missing values; it has no effect on those current features.
    Scaling is off by default to retain the historical feature scale and grid.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("krr", KernelRidge(**params)),
    ])


def select_features(X: pd.DataFrame, y: pd.Series, level: int,
                    config: ValidationConfig) -> dict:
    """Fit floating SFS using ONLY the supplied training rows and their targets."""
    if not X.index.equals(y.index):
        raise ValueError("Training X and y are not aligned")
    if len(X) < config.sfs_folds:
        raise ValueError("Too few training rows for the requested SFS folds")
    names = feature_names_for_level(X.columns, level)
    cap = len(names) if config.max_features is None else min(config.max_features, len(names))
    selector = SequentialFeatureSelector(
        make_predictor({"kernel": "poly"}, config.scale),
        k_features="best" if cap == len(names) else (1, cap),
        forward=True, floating=True, scoring="neg_mean_squared_error",
        cv=KFold(n_splits=config.sfs_folds, shuffle=True, random_state=config.seed),
        n_jobs=config.sfs_jobs, verbose=0,
    )
    selector.fit(X.loc[:, names], y)
    score = float(selector.k_score_)
    if not np.isfinite(score):
        raise RuntimeError("SFS did not produce a finite training-side CV score")
    return {
        "features": list(selector.k_feature_names_),
        "sfs_cv_mse": -score,
        "fit_compounds": X.index.tolist(),
    }


def tune_training_only(X: pd.DataFrame, y: pd.Series, config: ValidationConfig,
                       parameter_grid: list[dict] | dict[int, list[dict]]) -> tuple[dict, list[dict]]:
    """Select features/parameters in inner folds, then refit on the supplied training set.

    SFS is independent of the final KRR grid, just as in the old workflow. It is
    evaluated once per (inner training partition, recursion level), then reused
    across hyperparameters for that SAME partition. No feature list is reused
    across different training partitions. This avoids a large redundant cost.
    """
    grids = {level: parameter_grid[level] if isinstance(parameter_grid, dict) else parameter_grid
             for level in config.levels}
    if not all(grids.values()):
        raise ValueError("The parameter grid cannot be empty")
    splitter = ShuffleSplit(n_splits=config.tuning_splits,
                            test_size=config.tuning_test_size, random_state=config.seed)
    splits = list(splitter.split(X))
    scores = {level: np.full((len(splits), len(grids[level])), np.inf)
              for level in config.levels}
    audit = []
    for fold, (train, validation) in enumerate(splits):
        X_train, y_train = X.iloc[train], y.iloc[train]
        X_validation, y_validation = X.iloc[validation], y.iloc[validation]
        entry = {"inner_fold": fold,
                 "fit_compounds": X_train.index.tolist(),
                 "validation_compounds": X_validation.index.tolist(),
                 "selections": {}}
        for level in config.levels:
            selection = select_features(X_train, y_train, level, config)
            features = selection["features"]
            entry["selections"][str(level)] = {
                "features": features, "sfs_cv_mse": selection["sfs_cv_mse"]}
            for candidate, params in enumerate(grids[level]):
                model = make_predictor(params, config.scale)
                # Every learned preprocessing step is fitted only on this training fold.
                model.fit(X_train.loc[:, features], y_train)
                prediction = model.predict(X_validation.loc[:, features])
                if np.isfinite(prediction).all():
                    scores[level][fold, candidate] = mean_squared_error(y_validation, prediction)
        audit.append(entry)
    fitted = {}
    for level in config.levels:
        means = scores[level].mean(axis=0)
        best = int(np.argmin(means))
        if not np.isfinite(means[best]):
            raise RuntimeError(f"No finite tuning candidate at recursion level {level}")
        selection = select_features(X, y, level, config)
        params = dict(grids[level][best])
        model = make_predictor(params, config.scale)
        model.fit(X.loc[:, selection["features"]], y)
        fitted[level] = {
            "model": model, "features": selection["features"],
            "best_params": params, "inner_cv_mse": float(means[best]),
            "candidate_mean_mse": means.tolist(),
            "sfs_cv_mse": selection["sfs_cv_mse"],
        }
    return fitted, audit


@dataclass
class FittedEnsembles:
    levels: dict
    selected_order: int
    level_selection_scores: dict
    audit: list[dict]
    config: ValidationConfig

    def predict_level(self, X: pd.DataFrame, level: int) -> np.ndarray:
        members = self.levels[level]
        mse = np.array([0.7 * m["inner_cv_mse"] + 0.3 * m["member_holdout_mse"]
                        for m in members])
        weights = 1.0 / (mse + 1e-6)
        weights /= weights.sum()
        predictions = np.vstack([m["model"].predict(X.loc[:, m["features"]]) for m in members])
        return np.average(predictions, axis=0, weights=weights)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_level(X, self.selected_order)

    def provenance(self) -> dict:
        members = []
        for number, item in enumerate(self.audit):
            levels = {}
            for level, models in self.levels.items():
                model = models[number]
                levels[str(level)] = {
                    key: value for key, value in model.items() if key != "model"}
            members.append({**item, "levels": levels})
        return {
            "selected_order": self.selected_order,
            "order_selection_rule": "minimum_mean_inner_validation_MSE_across_ensemble_members",
            "level_selection_scores": self.level_selection_scores,
            "members": members,
        }


def fit_ensembles(X: pd.DataFrame, y: pd.Series, config: ValidationConfig,
                  parameter_grid: list[dict] | dict[int, list[dict]]) -> FittedEnsembles:
    """Fit all predeclared levels and choose an order without access to outer test data.

    Hyperparameters may differ between ensemble members. A COMMON recursion order
    is chosen for the ensemble using the mean of members' inner-validation MSEs.
    The member holdouts are used for the historical inverse-MSE weighting only,
    not for selecting features, hyperparameters or the common recursion order.
    """
    if not X.index.equals(y.index) or not X.index.is_unique:
        raise ValueError("Training data must have aligned, unique compound IDs")
    levels = {level: [] for level in config.levels}
    audit = []
    splitter = ShuffleSplit(n_splits=config.members,
                            test_size=config.member_test_size, random_state=config.seed)
    for member, (train, holdout) in enumerate(splitter.split(X)):
        X_train, y_train = X.iloc[train], y.iloc[train]
        fitted, inner_audit = tune_training_only(X_train, y_train, config, parameter_grid)
        for level, model in fitted.items():
            prediction = model["model"].predict(X.iloc[holdout].loc[:, model["features"]])
            if not np.isfinite(prediction).all():
                raise RuntimeError(f"Nonfinite member-holdout prediction in member {member}")
            model["member_holdout_mse"] = float(mean_squared_error(y.iloc[holdout], prediction))
            levels[level].append(model)
        audit.append({
            "member": member, "fit_compounds": X_train.index.tolist(),
            "weighting_holdout_compounds": X.iloc[holdout].index.tolist(),
            "tuning_folds": inner_audit,
        })
    scores = {level: float(np.mean([m["inner_cv_mse"] for m in models]))
              for level, models in levels.items()}
    # Level order is fixed beforehand; ties favour the lower recursion order.
    selected = min(config.levels, key=lambda level: scores[level])
    return FittedEnsembles(levels, selected, scores, audit, config)


def calculate_metrics(y, prediction) -> dict:
    """Keep finite negative-R2 results; distinguish fold MAE from pointwise MaxAE."""
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if not np.isfinite(prediction).all():
        return {"R2": None, "MAE": None, "RMSE": None, "MaxAE": None,
                "status": "nonfinite_prediction", "negative_r2": None}
    r2 = float(r2_score(y, prediction))
    return {
        "R2": r2, "MAE": float(mean_absolute_error(y, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y, prediction))),
        "MaxAE": float(np.max(np.abs(y - prediction))),
        "status": "ok", "negative_r2": bool(r2 < 0),
    }


def evaluate_outer_split(X: pd.DataFrame, y: pd.Series, train, test,
                         config: ValidationConfig, parameter_grid: list[dict] | dict[int, list[dict]],
                         include_ladder: bool = False) -> dict:
    """All learning is completed before accessing outer test features or targets."""
    train, test = np.asarray(train), np.asarray(test)
    if set(train) & set(test):
        raise ValueError("Outer train and test partitions overlap")
    if len(test) < 2 or len(train) < 2:
        raise ValueError("At least two compounds are required in each outer partition")
    start = time.perf_counter()
    fitted = fit_ensembles(X.iloc[train], y.iloc[train], config, parameter_grid)
    # Outer data are first presented to the fitted predictor after selection is complete.
    test_predictions = {level: fitted.predict_level(X.iloc[test], level)
                        for level in config.levels
                        if include_ladder or level in (0, fitted.selected_order)}
    predictions = {"inner_selected_order": test_predictions[fitted.selected_order]}
    if 0 in test_predictions:
        predictions["atomic_only"] = test_predictions[0]
    if include_ladder:
        predictions.update({f"fixed_order_{level}": values for level, values in test_predictions.items()})
    outcomes = {}
    for method, prediction in predictions.items():
        outcomes[method] = {
            "metrics": calculate_metrics(y.iloc[test], prediction),
            "predictions": prediction.tolist(),
            "residuals": (prediction - y.iloc[test].to_numpy()).tolist(),
        }
    return {
        "train_compounds": X.iloc[train].index.tolist(),
        "test_compounds": X.iloc[test].index.tolist(),
        "test_targets": y.iloc[test].to_numpy().tolist(),
        "selection": fitted.provenance(), "outcomes": outcomes,
        "elapsed_seconds": time.perf_counter() - start,
        "config": asdict(config),
    }
