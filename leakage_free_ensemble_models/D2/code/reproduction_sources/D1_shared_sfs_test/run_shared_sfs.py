"""Six fixed D1 Rec4 checks: one familiar split and five additional splits."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits

from shared_sfs import (REPO, SharedConfig, KRREnsembleRegressor, fit_shared_ensemble,
                        select_shared_features, original_parameter_grid)
from nested_krr import calculate_metrics, load_dataset, feature_names_for_level
from predict_ensemble import load_ensemble
from run_test import write_json, sha256, verify_fresh_process


def fingerprint(X, y):
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    digest.update(json.dumps(X.columns.tolist()).encode())
    return digest.hexdigest()


def fit_case(number, X, y, config, folder, protocol_hash):
    """No outer-test descriptors or targets are passed into a training worker."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = {'protocol_sha256': protocol_hash, 'training_data_sha256': fingerprint(X, y),
                 'training_compounds': X.index.tolist()}
    with (folder / 'fit.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Split {number}: another worker is already fitting this partition')
        marker = folder / 'fit_complete.json'
        if marker.exists():
            previous = json.loads(marker.read_text())
            if previous['signature'] != signature:
                raise RuntimeError('Refusing a checkpoint from different training data or protocol')
            for name, expected in previous['artifact_sha256'].items():
                if sha256(folder / name) != expected:
                    raise RuntimeError(f'Checkpoint changed: {name}')
            return number
        start = time.perf_counter()
        selection_file = folder / 'shared_selection.json'
        if selection_file.exists():
            selection_record = json.loads(selection_file.read_text())
            if selection_record['signature'] != signature:
                raise RuntimeError('Shared feature checkpoint has different inputs')
            selection = selection_record['selection']
        else:
            write_json(folder / 'status.json', {'stage': 'selecting_shared_features', 'split': number,
                       'n_train': len(X), 'started_utc': datetime.now(timezone.utc).isoformat()})
            selection = select_shared_features(X, y, config)
            write_json(selection_file, {'signature': signature, 'selection': selection})
        write_json(folder / 'status.json', {'stage': 'fitting_original_ensemble', 'split': number,
                   'n_selected_features': len(selection['features'])})
        bundle, audit = fit_shared_ensemble(X, y, config, selection=selection)
        temporary = folder / 'ensemble.joblib.tmp'
        joblib.dump(bundle, temporary, compress=3)
        temporary.replace(folder / 'ensemble.joblib')
        audit['fit_seconds'] = time.perf_counter() - start
        write_json(folder / 'training_audit.json', audit)
        records = []
        for member in audit['members']:
            records.append({'member': member['member'], 'n_features': len(member['features']),
                            'features': ';'.join(member['features']), 'weight': member['weight'],
                            'inner_cv_mse': member['inner_cv_mse'],
                            'member_calibration_mse': member['member_calibration_mse'],
                            **member['best_params']})
        pd.DataFrame(records).to_csv(folder / 'selected_features_and_weights.csv', index=False)
        write_json(folder / 'input_schema.json', {
            'candidate_features': bundle['candidate_features'],
            'required_features': bundle['required_features'],
            'finite_prediction_inputs_required': True, 'target_required_at_prediction': False})
        pd.DataFrame(columns=bundle['required_features']).rename_axis('compound').to_csv(
            folder / 'new_case_template.csv')
        write_json(marker, {'signature': signature, 'artifact_sha256': {
            name: sha256(folder / name) for name in
            ('ensemble.joblib', 'training_audit.json', 'shared_selection.json',
             'selected_features_and_weights.csv', 'input_schema.json')},
            'fit_seconds': audit['fit_seconds']})
        write_json(folder / 'status.json', {'stage': 'fit_complete', 'split': number,
                   'n_selected_features': len(selection['features']),
                   'fit_seconds': audit['fit_seconds']})
    return number


def historical_reference(X, y, train, test, features):
    grid = original_parameter_grid('D1')[4]
    model = KRREnsembleRegressor(
        param_grid=[{key: [value] for key, value in point.items()} for point in grid],
        n_regressor=20, test_size=0.1, inner_val_size=0.2,
        inner_cv_splits=10, random_state=42)
    with threadpool_limits(1):
        model.fit(X.iloc[train].loc[:, features], y.iloc[train])
        prediction = model.predict(X.iloc[test].loc[:, features])
    return prediction, calculate_metrics(y.iloc[test], prediction)


def assess_case(number, output, X, y, split, historical_features):
    folder = output / f'split_{number:03d}'
    train, test = split
    bundle = load_ensemble(folder / 'ensemble.joblib')
    assert bundle['training_compounds'] == X.iloc[train].index.tolist()
    audit = json.loads((folder / 'training_audit.json').read_text())
    held_out = set(X.iloc[test].index)
    assert held_out.isdisjoint(audit['shared_selection']['fit_compounds'])
    for member in audit['members']:
        assert member['features'] == bundle['required_features']
        assert held_out.isdisjoint(member['fit_compounds'] + member['calibration_compounds'])
        for fold in member['inner_folds']:
            assert held_out.isdisjoint(fold['fit_compounds'] + fold['validation_compounds'])
    inputs = X.iloc[test].loc[:, bundle['candidate_features']]
    prediction = verify_fresh_process(bundle, folder, inputs)
    assert not prediction.in_training_dataset.any()
    assessment = prediction.copy()
    assessment['reference_energy_diff_eV'] = y.iloc[test]
    assessment['residual_eV'] = assessment.predicted_energy_diff_eV - assessment.reference_energy_diff_eV
    assessment['absolute_error_eV'] = assessment.residual_eV.abs()
    assessment.to_csv(folder / 'assessment.csv')
    metrics = calculate_metrics(y.iloc[test], prediction.predicted_energy_diff_eV)
    reference_pred, reference_metrics = historical_reference(X, y, train, test, historical_features)
    reference_folder = folder / 'historical_feature_reference'
    reference_folder.mkdir(exist_ok=True)
    pd.DataFrame({'reference_eV': y.iloc[test], 'prediction_eV': reference_pred}).to_csv(
        reference_folder / 'predictions.csv', index_label='compound')
    role = 'familiar_split_diagnostic' if number == 0 else 'additional_prespecified_resampling_check'
    result = {'split': number, 'role': role, 'n_train': len(train), 'n_test': len(test),
              'n_selected_features': len(bundle['required_features']), 'metrics': metrics,
              'held_out_compounds': X.iloc[test].index.tolist(),
              'fresh_process_predictions_match': True, 'outer_partition_boundaries_checked': True,
              'historical_feature_reference': {'metrics': reference_metrics,
                  'feature_selection_used_test_targets': True,
                  'scope': 'Contaminated diagnostic reference only; not independent validation'}}
    write_json(folder / 'assessment_result.json', result)
    write_json(folder / 'status.json', {'stage': 'assessed', 'split': number, 'metrics': metrics})
    logging.info('Split %d (%s): %d shared features; MAE=%.6f RMSE=%.6f R2=%.6f MaxAE=%.6f',
                 number, role, result['n_selected_features'], metrics['MAE'], metrics['RMSE'],
                 metrics['R2'], metrics['MaxAE'])
    summarize(output)


def summarize(output):
    rows = []
    for path in sorted(output.glob('split_*/assessment_result.json')):
        result = json.loads(path.read_text())
        for method, metrics in [('shared_training_only_SFS', result['metrics']),
                                ('historical_global_features_REFERENCE', result['historical_feature_reference']['metrics'])]:
            rows.append({'split': result['split'], 'role': result['role'], 'method': method,
                         'n_selected_features': result['n_selected_features'] if method.startswith('shared') else 19,
                         **metrics})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(output / 'per_split_metrics.csv', index=False)
    summary = []
    for method, values in table.loc[table.split != 0].groupby('method'):
        item = {'method': method, 'n_completed_splits': len(values),
                'expected_additional_splits': 5, 'n_negative_r2': int((values.R2 < 0).sum())}
        for metric in ('MAE', 'RMSE', 'R2', 'MaxAE'):
            item[metric + '_mean'] = float(values[metric].mean())
            item[metric + '_std'] = float(values[metric].std(ddof=0))
        item['maximum_split_MAE'] = float(values.MAE.max())
        item['maximum_split_RMSE'] = float(values.RMSE.max())
        item['maximum_individual_error'] = float(values.MaxAE.max())
        summary.append(item)
    pd.DataFrame(summary).to_csv(output / 'additional_five_split_summary.csv', index=False)


def run(args, output):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(output / 'training.log'), logging.StreamHandler()])
    X, y, dataset = load_dataset(REPO, 'D1')
    candidates = feature_names_for_level(X.columns, 4)
    assert len(X) == 82 and len(candidates) == 72 and not dataset['excluded_compounds']
    X = X.loc[:, candidates]
    assert np.isfinite(X.to_numpy()).all()
    config = SharedConfig(selection_jobs=args.sfs_jobs)
    sources = [
        'data/all_atomic_features.csv', 'data/Diff_&_ratio_rec_coeff_wo.csv',
        'Notebooks/nested_cv/nested_krr.py',
        'Notebooks/krr_persplit_regen/regenerate_krr_persplit_metrics.py',
        'D1_best_model_test/predict_ensemble.py', 'D1_best_model_test/run_test.py',
        'D1_shared_sfs_test/shared_sfs.py', 'D1_shared_sfs_test/run_shared_sfs.py',
        'D1_shared_sfs_test/plot_results.py',
        'KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble/selected_features.txt',
    ]
    splits = list(ShuffleSplit(n_splits=6, test_size=0.1, random_state=42).split(X))
    protocol = {
        'dataset': dataset, 'candidate': 'paper_fixed_D1_AtomF_Rec4', 'config': asdict(config),
        'workers': args.workers, 'SFS_runs_per_outer_training_partition': 1,
        'execution_host': platform.node(), 'logical_cpus': os.cpu_count(),
        'maximum_SFS_workers': args.workers * args.sfs_jobs,
        'outer_split_generator': {'kind': 'ShuffleSplit', 'seed': 42, 'test_size': 0.1,
                                 'indices': list(range(6))},
        'partitions': [{'split': number, 'role': 'familiar_split_diagnostic' if number == 0 else
                       'additional_prespecified_resampling_check',
                       'training_compounds': X.iloc[train].index.tolist(),
                       'test_compounds': X.iloc[test].index.tolist()}
                      for number, (train, test) in enumerate(splits)],
        'source_sha256': {name: sha256(REPO / name) for name in sources},
        'versions': {name: importlib.metadata.version(name) for name in
                     ('numpy', 'pandas', 'scikit-learn', 'mlxtend', 'joblib', 'scipy')},
        'internal_member_errors_independent_of_feature_selection': False,
        'scope': 'Outer-test leakage control; fixed historically chosen order, not strict per-member nested selection, not fresh nine-way model selection or a prospective independent dataset',
    }
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['protocol'] != protocol:
            raise RuntimeError('Code, data, split plan or protocol changed; refusing resume')
    else:
        manifest = {'protocol': protocol, 'started_utc': datetime.now(timezone.utc).isoformat()}
    manifest.update(status='running')
    write_json(manifest_path, manifest)
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    content = (REPO / sources[-1]).read_text()
    historical_features = [line.strip() for line in content.split('Selected Features of model with ab4:', 1)[1]
                          .split('---', 1)[0].strip().splitlines() if line.strip()]
    assert len(historical_features) == 19 and 'energy_diff' not in historical_features
    pending = []
    for number, (train, test) in enumerate(splits):
        folder = output / f'split_{number:03d}'
        marker = folder / 'fit_complete.json'
        if marker.exists():
            fit_case(number, X.iloc[train], y.iloc[train], config, folder, protocol_hash)
        else:
            pending.append(number)
    logging.info('D1 Rec4, shared SFS CV10, 20-member original ensemble CV10; %d completed, %d pending; %d workers',
                 6 - len(pending), len(pending), args.workers)
    # All six training partitions were fixed above, before any new result is read.
    assessed = set()
    if pending:
        with parallel_config(backend='loky', inner_max_num_threads=1):
            completed = Parallel(n_jobs=args.workers, return_as='generator_unordered')(
                delayed(fit_case)(number, X.iloc[splits[number][0]], y.iloc[splits[number][0]],
                                  config, output / f'split_{number:03d}', protocol_hash)
                for number in pending)
            for number in completed:
                logging.info('Split %d training complete and checkpointed', number)
                assess_case(number, output, X, y, splits[number], historical_features)
                assessed.add(number)
    for number, split in enumerate(splits):
        if number not in assessed:
            assess_case(number, output, X, y, split, historical_features)
    from plot_results import plot_results
    plot_results(output)
    manifest.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(manifest_path, manifest)
    (output / 'RUN_SUMMARY.txt').write_text(
        'Completed fixed D1 Rec4 shared-training-SFS experiment.\n'
        'Six splits: familiar split 0 is diagnostic; splits 1..5 are additional predeclared resampling checks.\n'
        'Every split fits shared SFS on 73 training compounds only: full best-subset floating search, CV10.\n'
        'All 20 KRR members share that list; original 21-setting grid, 10 tuning splits and weights retained.\n'
        'Member internal errors are training diagnostics, not independent of shared feature selection.\n'
        'Outer test boundaries and descriptor-only fresh-process predictions checked for every saved model.\n'
        'Historical globally selected-feature references are contaminated diagnostics.\n'
        'Five overlapping resampling checks are not an independent dataset or the full 150-split manuscript comparison.\n')
    logging.info('Complete. All six outer fits assessed and saved.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3, choices=(1, 2, 3, 4, 5, 6))
    parser.add_argument('--sfs-jobs', type=int, default=1, choices=range(1, 9))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.resume:
        parser.error('Output exists; use another directory or --resume')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This experiment is already running; refusing a duplicate launch')
        try:
            run(args, output)
        except Exception:
            (output / 'failure_traceback.txt').write_text(traceback.format_exc())
            manifest_path = output / 'run_manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                manifest.update(status='failed', failed_utc=datetime.now(timezone.utc).isoformat())
                write_json(manifest_path, manifest)
            raise


if __name__ == '__main__':
    main()
