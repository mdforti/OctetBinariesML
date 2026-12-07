"""Cross-fitted convex weighting of the unchanged 20-member KRR recipe.

Each level-one prediction excludes its row from feature selection, tuning and
fitting. A member index denotes the same resampling-seed learning algorithm
across folds, rather than a fixed fitted KRR or a fixed hyperparameter setting.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'D1_shared_sfs_test'))
from shared_sfs import SharedConfig, fit_shared_ensemble, training_inputs
from run_shared_sfs import fit_case, fingerprint
from predict_ensemble import load_ensemble, predict_ensemble

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from joblib import Parallel, delayed, parallel_config


@dataclass(frozen=True)
class WeightingConfig:
    folds: int = 5
    seed: int = 42


def learn_convex_weights(predictions, targets):
    """Joint OOF squared-loss minimization on the simplex; no intercept/penalty.

The optimization scale and tolerances are numerical only. They introduce no
statistical mixing constant such as the historical 70/30 coefficient.
"""
    matrix = np.asarray(predictions, dtype=float)
    y = np.asarray(targets, dtype=float)
    if (matrix.ndim != 2 or y.ndim != 1 or matrix.shape[0] != len(y)
            or not len(y) or matrix.shape[1] < 1
            or not np.isfinite(matrix).all() or not np.isfinite(y).all()):
        raise ValueError('Finite, aligned OOF predictions and targets required')
    count = matrix.shape[1]
    uniform = np.full(count, 1.0 / count)
    errors = matrix - y[:, None]
    gram = errors.T @ errors / len(y)
    scale = max(float(uniform @ gram @ uniform), float(np.trace(gram) / count), 1e-15)
    normalized = gram / scale
    solution = minimize(
        lambda w: float(w @ normalized @ w), uniform,
        jac=lambda w: 2 * normalized @ w, method='SLSQP',
        bounds=[(0.0, 1.0)] * count,
        constraints=[{'type': 'eq', 'fun': lambda w: float(w.sum() - 1),
                      'jac': lambda w: np.ones(count)}],
        options={'ftol': 1e-12, 'maxiter': 2000})
    if (not solution.success or not np.isfinite(solution.x).all()
            or solution.x.min() < -1e-9 or abs(solution.x.sum() - 1) > 1e-8):
        raise RuntimeError('Convex optimizer failed: ' + str(solution.message))
    weights = np.maximum(solution.x, 0)
    weights /= weights.sum()
    mse = float(np.mean((matrix @ weights - y) ** 2))
    uniform_mse = float(np.mean((matrix @ uniform - y) ** 2))
    individual_mse = np.mean(errors ** 2, axis=0)
    # Convexity makes the simplex Frank-Wolfe gap a global optimality certificate.
    gradient = 2 * normalized @ weights
    gap = float(gradient @ weights - gradient.min())
    if (mse > min(uniform_mse, float(individual_mse.min())) + 1e-8 * scale
            or gap > 1e-5):
        raise RuntimeError('Optimizer did not reach a sufficiently accurate simplex minimum')
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return weights, {
        'method': 'cross_fitted_convex_squared_loss_stacking',
        'constraints': 'nonnegative weights; sum(weights)=1; no intercept',
        'loss': 'mean squared error', 'optimizer': 'SLSQP',
        'optimizer_success': bool(solution.success), 'optimizer_message': str(solution.message),
        'optimizer_iterations': int(solution.nit), 'scaled_optimality_gap': gap,
        'weights': weights.tolist(), 'effective_members': float(1 / (weights @ weights)),
        'n_weights_above_1e_minus_8': int((weights > 1e-8).sum()),
        'oof_fit_mse': mse, 'uniform_oof_mse': uniform_mse,
        'individual_oof_mse': individual_mse.tolist(),
        'oof_prediction_matrix_rank': int(np.linalg.matrix_rank(matrix)),
        'oof_prediction_singular_values': singular_values.tolist(),
        'scope': 'OOF loss used to fit weights; not an independent estimate of final stacked risk',
    }


def weighting_folds(X, y, config):
    if not X.index.is_unique or not X.index.equals(y.index):
        raise ValueError('Unique, aligned training compounds required')
    if 'energy_diff' in X or not 2 <= config.folds <= len(X):
        raise ValueError('Invalid descriptors or number of weighting folds')
    return list(KFold(config.folds, shuffle=True, random_state=config.seed).split(X))


def check_fold_boundaries(bundle, audit, fit_ids, heldout_ids):
    """Check every SFS, tuning, calibration and base-fit provenance boundary."""
    fit_ids, heldout_ids = list(fit_ids), set(heldout_ids)
    allowed = set(fit_ids)
    if allowed & heldout_ids or bundle['training_compounds'] != fit_ids:
        raise ValueError('Cross-fitting training/validation boundary mismatch')
    selection = audit['shared_selection']
    if selection['fit_compounds'] != fit_ids:
        raise ValueError('SFS was not rerun on this cross-fitting training fold')
    def check(ids):
        if not set(ids) <= allowed or set(ids) & heldout_ids:
            raise ValueError('A held-out compound reached supervised model construction')
    check(selection['fit_compounds'])
    for fold in selection['sfs_folds']:
        check(fold['fit_compounds']); check(fold['validation_compounds'])
    if len(audit['members']) != len(bundle['members']):
        raise ValueError('Member count mismatch')
    for number, (member, saved) in enumerate(zip(audit['members'], bundle['members'])):
        if member['member'] != number or saved['member'] != number:
            raise ValueError('Unstable member order across weighting folds')
        if member['features'] != selection['features'] or saved['features'] != selection['features']:
            raise ValueError('Base members do not share the fold-local selection')
        check(member['fit_compounds']); check(member['calibration_compounds'])
        for fold in member['inner_folds']:
            check(fold['fit_compounds']); check(fold['validation_compounds'])


def fit_oof_fold(number, X_fit, y_fit, X_validation, shared_config, grid=None,
                 folder=None, protocol_hash=None):
    """Validation targets are deliberately absent from this fitting API."""
    if set(X_fit.index) & set(X_validation.index):
        raise ValueError('Cross-fitting rows overlap')
    if folder is None:
        bundle, audit = fit_shared_ensemble(X_fit, y_fit, shared_config, grid)
    else:
        if grid is not None:
            raise ValueError('Production checkpoints use the unchanged original parameter grid')
        fit_case(number, X_fit, y_fit, shared_config, folder, protocol_hash)
        bundle = load_ensemble(Path(folder) / 'ensemble.joblib')
        audit = json.loads((Path(folder) / 'training_audit.json').read_text())
    check_fold_boundaries(bundle, audit, X_fit.index.tolist(), X_validation.index.tolist())
    _, components = predict_ensemble(bundle, X_validation)
    return number, components.to_numpy(), {
        'fold': number, 'fit_compounds': X_fit.index.tolist(),
        'validation_compounds': X_validation.index.tolist(),
        'training_data_sha256': fingerprint(X_fit, y_fit),
        'features': audit['shared_selection']['features'],
        'members': [{'member': member['member'], 'best_params': member['best_params']}
                    for member in audit['members']],
        'all_supervised_boundaries_checked': True,
        'n_validation_targets_passed_to_fitter': 0,
    }


def assemble_oof(X, folds, results, members):
    matrix = np.full((len(X), members), np.nan)
    seen = np.zeros(len(X), dtype=int)
    records = {}
    for number, predictions, record in results:
        if number in records or not 0 <= number < len(folds):
            raise ValueError('Duplicate or unknown OOF fold')
        train, validation = folds[number]
        if (record['fit_compounds'] != X.iloc[train].index.tolist()
                or record['validation_compounds'] != X.iloc[validation].index.tolist()
                or predictions.shape != (len(validation), members)):
            raise ValueError('OOF row order, provenance or prediction shape mismatch')
        matrix[validation] = predictions
        seen[validation] += 1
        records[number] = record
    if len(records) != len(folds) or not np.all(seen == 1) or not np.isfinite(matrix).all():
        raise ValueError('Every training compound requires one finite OOF prediction per member')
    return matrix, [records[number] for number in range(len(folds))]


def crossfit_weights(X, y, shared_config=SharedConfig(), weighting_config=WeightingConfig(),
                     grid=None, workers=1, output=None, protocol_hash=None, on_fold=None):
    """Fit weights using training data only; optionally checkpoint full-budget folds."""
    training_inputs(X, y, shared_config)
    folds = weighting_folds(X, y, weighting_config)
    def tasks():
        for number, (train, validation) in enumerate(folds):
            yield delayed(fit_oof_fold)(
                number, X.iloc[train], y.iloc[train], X.iloc[validation], shared_config,
                grid, None if output is None else Path(output) / f'fold_{number:02d}', protocol_hash)
    # loky avoids the five-minute stdlib ProcessPoolExecutor idle-pool cleanup
    # observed in the previous one-off audit when SFS itself used joblib workers.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        generated = Parallel(n_jobs=workers, return_as='generator_unordered')(tasks())
        results = []
        for result in generated:
            results.append(result)
            if on_fold is not None:
                on_fold(result[0], len(results), len(folds))
    matrix, records = assemble_oof(X, folds, results, shared_config.members)
    weights, learning = learn_convex_weights(matrix, y.to_numpy())
    return weights, matrix, {'folds': records, 'weight_learning': learning,
                            'training_compounds': X.index.tolist(),
                            'training_data_sha256': fingerprint(X, y)}


def reweight_bundle(bundle, weights, provenance):
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (len(bundle['members']),) or not np.isfinite(weights).all()
            or weights.min() < 0 or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError('Invalid convex member weights')
    if provenance['training_compounds'] != bundle['training_compounds']:
        raise ValueError('Weights belong to a different training partition')
    result = deepcopy(bundle)
    for member, weight in zip(result['members'], weights):
        member['weight'] = float(weight)
    result['protocol'].update(
        design='shared_training_SFS_and_cross_fitted_convex_stacking',
        weighting=deepcopy(provenance['weight_learning']),
        weight_training_data_sha256=provenance['training_data_sha256'],
        level_one_predictions_exclude_row_from_SFS_tuning_and_fitting=True)
    return result
