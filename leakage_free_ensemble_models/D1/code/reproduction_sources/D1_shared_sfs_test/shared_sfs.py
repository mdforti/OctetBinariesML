"""Shared training-only SFS followed by the original fixed-Rec4 KRR ensemble.

The outer test is protected. Member CV/calibration errors are training
diagnostics: the shared selector has seen their targets within outer training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'Notebooks/nested_cv'))
sys.path.insert(0, str(REPO / 'Notebooks/krr_persplit_regen'))
sys.path.insert(0, str(REPO / 'D1_best_model_test'))

import numpy as np
import pandas as pd
from joblib import parallel_config
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from nested_krr import calculate_metrics, feature_names_for_level, original_parameter_grid
from predict_ensemble import predict_ensemble
from regenerate_krr_persplit_metrics import KRREnsembleRegressor


@dataclass(frozen=True)
class SharedConfig:
    recursion_order: int = 4
    members: int = 20
    sfs_folds: int = 10
    tuning_splits: int = 10
    member_holdout_fraction: float = 0.10
    tuning_validation_fraction: float = 0.20
    seed: int = 42
    selection_jobs: int = 1

    def __post_init__(self):
        if self.recursion_order != 4:
            raise ValueError('This experiment fixes the paper-chosen Rec4 candidate')
        if self.members < 1 or self.tuning_splits < 1 or self.sfs_folds < 2:
            raise ValueError('Invalid training budget')
        if not 1 <= self.selection_jobs <= 8:
            raise ValueError('Use one to eight SFS workers per partition')
        if not all(0 < value < 1 for value in
                   (self.member_holdout_fraction, self.tuning_validation_fraction)):
            raise ValueError('Invalid holdout fraction')


def training_inputs(X, y, config):
    if 'energy_diff' in X:
        raise ValueError('The target must not be a feature')
    if not X.index.is_unique or not X.index.equals(y.index):
        raise ValueError('Training compounds must be unique and X/y aligned')
    columns = feature_names_for_level(X.columns, config.recursion_order)
    selected = X.loc[:, columns].astype(float)
    if not np.isfinite(selected.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError('The unchanged historical estimator requires finite training data')
    return selected


def select_shared_features(X, y, config):
    candidates = training_inputs(X, y, config)
    folds = list(KFold(config.sfs_folds, shuffle=True, random_state=config.seed).split(candidates))
    selector = SequentialFeatureSelector(
        KernelRidge(kernel='poly'), k_features='best', forward=True, floating=True,
        scoring='neg_mean_squared_error', cv=folds, n_jobs=config.selection_jobs, verbose=0)
    with threadpool_limits(1), parallel_config(backend='loky', inner_max_num_threads=1):
        selector.fit(candidates, y)
    if not np.isfinite(selector.k_score_):
        raise RuntimeError('Shared SFS did not find a finite score')
    return {
        'features': list(selector.k_feature_names_),
        'sfs_cv_mse': float(-selector.k_score_),
        'fit_compounds': X.index.tolist(),
        'candidate_features': candidates.columns.tolist(),
        'config': asdict(config),
        'sfs_folds': [{'fit_compounds': X.iloc[train].index.tolist(),
                      'validation_compounds': X.iloc[validation].index.tolist()}
                     for train, validation in folds],
        'best_subset_at_each_size': [
            {'n_features': int(size), 'features': list(record['feature_names']),
             'cv_mse': float(-record['avg_score'])}
            for size, record in sorted(selector.subsets_.items())],
    }


def fit_shared_ensemble(X, y, config, grid=None, selection=None):
    """Only outer-training inputs/targets are accepted by this fitting API."""
    candidates = training_inputs(X, y, config)
    if selection is None:
        selection = select_shared_features(candidates, y, config)
    if (selection['fit_compounds'] != X.index.tolist() or
            selection['candidate_features'] != candidates.columns.tolist() or
            selection['config'] != asdict(config)):
        raise ValueError('Cached selection belongs to different training inputs or protocol')
    features = selection['features']
    if not features or len(features) != len(set(features)) or not set(features) <= set(candidates):
        raise ValueError('Invalid shared feature list')
    points = original_parameter_grid('D1')[4] if grid is None else grid
    # The class is reused from the repository; only its inputs change from the
    # historical globally selected list to this training-only selected list.
    estimator = KRREnsembleRegressor(
        param_grid=[{key: [value] for key, value in point.items()} for point in points],
        n_regressor=config.members, test_size=config.member_holdout_fraction,
        inner_val_size=config.tuning_validation_fraction,
        inner_cv_splits=config.tuning_splits, random_state=config.seed)
    with threadpool_limits(1):
        estimator.fit(candidates.loc[:, features], y)
    cv_mse = -estimator.validation_scores_
    calibration_mse = -estimator.sub_test_scores_
    weights = 1 / (0.7 * cv_mse + (1 - 0.7) * calibration_mse + 1e-6)
    weights /= weights.sum()
    if not np.isfinite(weights).all():
        raise RuntimeError('Nonfinite ensemble weights')
    members, audit = [], []
    for number, ((train, calibration), model, weight) in enumerate(
            zip(estimator.outer_splits_, estimator.models_, weights)):
        fit_frame = candidates.iloc[train].loc[:, features]
        # The unchanged estimator fits numpy arrays. This standard transformer
        # preserves its array input and records column names without refitting KRR.
        adapter = FunctionTransformer(validate=True).fit(fit_frame)
        wrapped = Pipeline([('to_array', adapter), ('krr', model)])
        members.append({'member': number, 'model': wrapped,
                        'features': features.copy(), 'weight': float(weight)})
        inner = ShuffleSplit(config.tuning_splits,
                             test_size=config.tuning_validation_fraction,
                             random_state=config.seed)
        audit.append({
            'member': number, 'features': features.copy(), 'weight': float(weight),
            'best_params': model.get_params(), 'inner_cv_mse': float(cv_mse[number]),
            'member_calibration_mse': float(calibration_mse[number]),
            'fit_compounds': candidates.iloc[train].index.tolist(),
            'calibration_compounds': candidates.iloc[calibration].index.tolist(),
            'inner_folds': [{'fit_compounds': fit_frame.iloc[t].index.tolist(),
                             'validation_compounds': fit_frame.iloc[v].index.tolist()}
                            for t, v in inner.split(fit_frame)],
            'internal_errors_independent_of_shared_feature_selection': False,
        })
    bundle = {
        'format_version': 1, 'dataset': 'D1', 'recursion_order': 4,
        'training_compounds': X.index.tolist(), 'required_features': features.copy(),
        'candidate_features': candidates.columns.tolist(), 'members': members,
        'protocol': {'design': 'shared_outer_training_SFS_then_original_ensemble',
                     'config': asdict(config), 'shared_features': True,
                     'finite_prediction_inputs_required': True,
                     'internal_member_errors_are_independent_validation': False},
    }
    # Verify that saving members as portable standard sklearn pipelines changes
    # neither the original estimator's predictions nor its learned weights.
    with threadpool_limits(1):
        original_prediction = estimator.predict(candidates.loc[:, features])
        portable_prediction, _ = predict_ensemble(bundle, candidates)
    np.testing.assert_allclose(portable_prediction.predicted_energy_diff_eV,
                               original_prediction, rtol=1e-12, atol=1e-12)
    return bundle, {'shared_selection': selection, 'members': audit,
                    'portable_predictions_match_original_estimator': True}


def evaluate_split(X, y, train, test, config, grid=None):
    if set(train) & set(test):
        raise ValueError('Outer train and test overlap')
    bundle, audit = fit_shared_ensemble(X.iloc[train], y.iloc[train], config, grid)
    prediction, _ = predict_ensemble(bundle, X.iloc[test])
    return bundle, audit, calculate_metrics(y.iloc[test], prediction.predicted_energy_diff_eV)
