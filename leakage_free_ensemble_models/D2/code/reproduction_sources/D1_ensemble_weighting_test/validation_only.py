"""Single-stage validation-MSE weighting for the original twenty KRRs.

Member validation targets must be absent from selection, tuning and fitting.
Outer-test data are deliberately absent from ensemble construction APIs.
"""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from reviewer_protocol import OrderConfig, fingerprint, sha256, write_json
from nested_krr import feature_names_for_level, original_parameter_grid, calculate_metrics
from predict_ensemble import load_ensemble
from run_test import verify_fresh_process


def validation_mse_weights(predictions, targets):
    """Normalize inverse member-validation MSE; no CV mixture or fitted alpha.

NaN means a member did not hold out this training compound. Only actual
held-out predictions contribute to that member's error estimate.
"""
    matrix = np.asarray(predictions, dtype=float)
    y = np.asarray(targets, dtype=float)
    if (matrix.ndim != 2 or y.ndim != 1 or matrix.shape[0] != len(y)
            or not len(y) or not matrix.shape[1] or not np.isfinite(y).all()
            or np.isinf(matrix).any()):
        raise ValueError('Aligned finite targets and member validation predictions required')
    mask = np.isfinite(matrix)
    counts = mask.sum(axis=0)
    if (counts < 2).any():
        raise ValueError('Each member needs at least two held-out predictions')
    mse = np.array([np.mean((matrix[mask[:, j], j] - y[mask[:, j]]) ** 2)
                    for j in range(matrix.shape[1])])
    if not np.isfinite(mse).all():
        raise ValueError('Nonfinite validation error')
    # Same small numerical stabilizer as the submitted implementation.
    epsilon = 1e-6
    raw = 1.0 / (mse + epsilon)
    weights = raw / raw.sum()
    return weights, {
        'method': 'normalized_inverse_member_validation_MSE',
        'weights': weights.tolist(), 'member_validation_MSE': mse.tolist(),
        'member_validation_counts': counts.tolist(), 'epsilon_eV_squared': epsilon,
        'training_rows': len(y), 'training_rows_with_any_member_validation': int(mask.any(axis=1).sum()),
        'effective_members': float(1 / (weights @ weights)),
        'uses_member_CV_error_for_weighting': False,
        'uses_fixed_70_30_mixture': False, 'searches_mixing_coefficient': False,
        'scope': 'Weights fitted on member-held-out outer-training data; outer test excluded. No optimality or accuracy guarantee.'}


def assemble_ensemble(folder, X, y, config, protocol_hash, grid=None):
    """Verify member training boundaries, fit validation weights, freeze model."""
    folder = Path(folder)
    if not X.index.equals(y.index) or not X.index.is_unique:
        raise ValueError('Unique, aligned training rows required')
    points = original_parameter_grid('D1')[config.recursion_order] if grid is None else grid
    partitions = list(ShuffleSplit(config.members, test_size=config.member_holdout_fraction,
                                  random_state=config.seed).split(X))
    matrix = np.full((len(X), config.members), np.nan)
    members, audits = [], []
    checked = 0
    for number, (fit, validation) in enumerate(partitions):
        child = folder / f'member_{number:02d}'
        marker = json.loads((child / 'fit_complete.json').read_text())
        signature = marker['signature']
        if (signature['protocol_sha256'] != protocol_hash
                or signature['training_data_sha256'] != fingerprint(X.iloc[fit], y.iloc[fit])
                or signature['level'] != config.recursion_order or signature['member'] != number):
            raise RuntimeError('Member belongs to different data or protocol')
        for name, expected in marker['artifact_sha256'].items():
            if sha256(child / name) != expected:
                raise RuntimeError('Member artifact changed: ' + str(child / name))
        audit = json.loads((child / 'training_audit.json').read_text())
        fit_ids, val_ids = X.iloc[fit].index.tolist(), X.iloc[validation].index.tolist()
        if audit['fit_compounds'] != fit_ids or audit['calibration_compounds'] != val_ids:
            raise RuntimeError('Wrong member fitting/validation partition')
        if set(fit_ids) & set(val_ids) or set(fit_ids + val_ids) != set(X.index):
            raise RuntimeError('Invalid member boundary')
        if audit['best_params'] not in points:
            raise RuntimeError('Member parameters outside prescribed original grid')
        final = json.loads((child / 'final_selection.json').read_text())['selection']
        if final['fit_compounds'] != fit_ids or final['features'] != audit['features']:
            raise RuntimeError('Final SFS does not match member training')
        if len(final['sfs_folds']) != config.sfs_folds or len(audit['tuning_folds']) != config.tuning_splits:
            raise RuntimeError('Wrong feature-selection or tuning fold count')
        for sfold in final['sfs_folds']:
            sa, sb = set(sfold['fit_compounds']), set(sfold['validation_compounds'])
            if sa & sb or sa | sb != set(fit_ids):
                raise RuntimeError('Member validation reached final feature selection')
        for fold in audit['tuning_folds']:
            selected = json.loads((child / f"inner_{fold['fold']:02d}_selection.json").read_text())['selection']
            if selected['fit_compounds'] != fold['fit_compounds']:
                raise RuntimeError('SFS not refitted on tuning-training rows')
            if len(selected['sfs_folds']) != config.sfs_folds:
                raise RuntimeError('Wrong tuning-training SFS fold count')
            a, b = set(fold['fit_compounds']), set(fold['validation_compounds'])
            if a & b or a | b != set(fit_ids) or set(val_ids) & (a | b):
                raise RuntimeError('Member validation reached tuning')
            for sfold in selected['sfs_folds']:
                sa, sb = set(sfold['fit_compounds']), set(sfold['validation_compounds'])
                if sa & sb or sa | sb != a:
                    raise RuntimeError('Held-out row reached SFS criterion')
            checked += 1
        model = joblib.load(child / 'model.joblib')
        np.testing.assert_allclose(model.named_steps['imputer'].statistics_,
            np.median(X.loc[fit_ids, audit['features']], axis=0), rtol=1e-12, atol=1e-12)
        table = pd.read_csv(child / 'calibration_predictions.csv', index_col=0)
        if table.index.tolist() != val_ids:
            raise RuntimeError('Wrong member validation prediction order')
        actual = model.predict(X.loc[val_ids, audit['features']])
        np.testing.assert_allclose(actual, table.prediction_eV, rtol=1e-10, atol=1e-12)
        matrix[validation, number] = table.prediction_eV.to_numpy()
        members.append({'member': number, 'model': model, 'features': audit['features']})
        audits.append(audit)
    weights, weighting = validation_mse_weights(matrix, y)
    for member, weight in zip(members, weights):
        member['weight'] = float(weight)
    candidates = feature_names_for_level(X.columns, config.recursion_order)
    required = set().union(*(set(m['features']) for m in members))
    bundle = {'format_version': 1, 'dataset': 'D1', 'recursion_order': config.recursion_order,
        'training_compounds': X.index.tolist(), 'candidate_features': candidates,
        'required_features': [name for name in candidates if name in required], 'members': members,
        'protocol': {'design': 'strict_training_SFS_validation_MSE_weights_fixed_Rec4',
            'shared_features': False, 'weighting': weighting,
            'outer_test_used_for_fitting_or_selection': False,
            'order_scope': 'Prespecified paper Rec4 comparison; does not revalidate historical selection among nine orders.'}}
    model_path = folder / 'ensemble.joblib'
    frozen_path = folder / 'MODEL_FROZEN.json'
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if (sha256(model_path) != frozen['model_sha256'] or frozen['protocol_sha256'] != protocol_hash
                or frozen['training_data_sha256'] != fingerprint(X, y)):
            raise RuntimeError('Frozen ensemble changed')
        stored = load_ensemble(model_path)
        np.testing.assert_allclose([m['weight'] for m in stored['members']], weights, rtol=1e-12, atol=1e-12)
        return frozen
    joblib.dump(bundle, model_path, compress=3)
    pd.DataFrame(matrix, index=X.index, columns=[f'member_{i:02d}_eV' for i in range(config.members)]).to_csv(
        folder / 'MEMBER_VALIDATION_predictions.csv', index_label='compound')
    write_json(folder / 'training_audit.json', {'members': audits, 'weighting': weighting})
    pd.DataFrame(columns=bundle['required_features']).rename_axis('compound').to_csv(folder / 'new_case_template.csv')
    frozen = {'protocol_sha256': protocol_hash, 'training_data_sha256': fingerprint(X, y),
        'training_compounds': X.index.tolist(), 'recursion_order': config.recursion_order,
        'model_sha256': sha256(model_path), 'weighting': weighting,
        'n_nested_SFS_tuning_boundaries_checked': checked,
        'member_validation_excluded_from_selection_tuning_and_fitting': True,
        'outer_test_assessed': False}
    write_json(frozen_path, frozen)
    return frozen


def assess_ensemble(folder, X_test, y_test):
    """Assess only a model already frozen without outer-test data."""
    folder = Path(folder)
    frozen = json.loads((folder / 'MODEL_FROZEN.json').read_text())
    if sha256(folder / 'ensemble.joblib') != frozen['model_sha256']:
        raise RuntimeError('Frozen model changed before testing')
    if not X_test.index.equals(y_test.index) or set(X_test.index) & set(frozen['training_compounds']):
        raise RuntimeError('Outer test overlaps training or has misaligned targets')
    data_hash = fingerprint(X_test, y_test)
    marker = folder / 'OUTER_RESULT.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['model_sha256'] != frozen['model_sha256'] or previous['test_data_sha256'] != data_hash:
            raise RuntimeError('Stored assessment belongs to different model/test data')
        if sha256(folder / 'OUTER_test_predictions.csv') != previous['prediction_sha256']:
            raise RuntimeError('Stored test predictions changed')
        return previous
    bundle = load_ensemble(folder / 'ensemble.joblib')
    prediction = verify_fresh_process(bundle, folder, X_test)
    prediction['reference_eV'] = y_test
    prediction['absolute_error_eV'] = (prediction.predicted_energy_diff_eV - prediction.reference_eV).abs()
    prediction.to_csv(folder / 'OUTER_test_predictions.csv', index_label='compound')
    result = {'metrics': calculate_metrics(y_test, prediction.predicted_energy_diff_eV),
        'model_sha256': frozen['model_sha256'], 'test_data_sha256': data_hash,
        'prediction_sha256': sha256(folder / 'OUTER_test_predictions.csv'),
        'n_train': len(frozen['training_compounds']), 'n_test': len(y_test),
        'fresh_process_descriptor_only_prediction_matches': True,
        'outer_test_used_for_fitting_or_selection': False}
    write_json(marker, result)
    return result
