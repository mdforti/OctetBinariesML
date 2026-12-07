"""Reuse native SISSO models; calibrate all query weights before test scoring."""
from pathlib import Path
import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_name] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
import time

import h5py
import numpy as np
import pandas as pd

import query_precision as precision

ROOT = Path(__file__).resolve().parents[1]
DATASET = precision.DATASET


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def put(group, name, array):
    group.create_dataset(name, data=array, compression='gzip', compression_opts=6,
                         shuffle=True, fletcher32=True)


def prepare(level, split, dimension, X):
    source = precision.source_root()
    level_root = source / f'level_{level:02d}'
    partition = read(level_root / f'inputs/split_{split:03d}.json')
    source_spec = read(level_root / f'models/{dimension}D/split_{split:03d}/ENSEMBLE.json')
    source_details = level_root / f'results/{dimension}D/split_{split:03d}/DETAILS.npz'
    with np.load(source_details, allow_pickle=False) as details:
        assert list(details['compounds']) == list(X.index)
        components = details['components'].copy()
    assert components.shape == (len(X), 20) and np.isfinite(components).all()
    members = []
    scores = []
    scales = []
    for j, original in enumerate(source_spec['members']):
        model, digest = precision.read_model(level, split, j, dimension)
        if original['member'] != j or digest != original['model_sha256']:
            raise ValueError('Native SISSO model changed')
        member = partition['members'][j]
        assert model['features'] == member['features']
        assert model['fit_compounds'] == member['fit_compounds']
        assert model['validation_compounds'] == member['validation_compounds']
        assert not (set(model['fit_compounds']) | set(model['validation_compounds'])) & set(partition['test_compounds'])
        validation_y = pd.Series(member['validation_targets'], index=member['validation_compounds'])
        calibration = precision.calibrate(model, X.loc[model['fit_compounds']],
                                           X.loc[model['validation_compounds']], validation_y)
        native_prediction, basis = precision.model_values(model, X)
        np.testing.assert_allclose(native_prediction, components[:, j], rtol=1e-9, atol=1e-8)
        u = precision.predictive_score(calibration['score_geometry'], basis)
        members.append(dict(member=j, source_model_sha256=digest, **calibration))
        scores.append(u)
        scales.append(calibration['calibration_scale'])
    U = np.asarray(scores).T
    prediction, weights, risks = precision.combine(components, U, scales)
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=1e-13, atol=1e-14)
    metadata = dict(kind='sisso_validation_calibrated_query_precision_v1', dataset=DATASET,
                    level=level, split=split, dimension=dimension, members=members,
                    training_compounds=partition['training_compounds'], test_compounds=partition['test_compounds'],
                    method=precision.METHOD, score=precision.SCORE, core_sha256=precision.CORE_SHA256,
                    EPS_eV_squared=1e-6, fixed70_30_used=False, query_dependent_weights=True,
                    source_ensemble_before_reweighting_sha256=sha(level_root / f'models/{dimension}D/split_{split:03d}/ENSEMBLE.json'),
                    source_detail_sha256=sha(source_details), native_predictions_changed=False)
    return metadata, U, weights, prediction


def calibrate(pilot=False):
    start = time.monotonic()
    source = precision.source_root()
    specification = read(ROOT / 'RUN_SPECIFICATION.json')
    assert specification['core_sha256'] == precision.CORE_SHA256
    assert sha(ROOT / 'code/query_precision.py') == specification['code_sha256']['query_precision.py']
    assert sha(ROOT / 'code/run_reweighting.py') == specification['code_sha256']['run_reweighting.py']
    results = []
    # Hard guard: the calibration phase must never load an assessment target table
    # or a predictions.csv file containing reference/test labels.
    ordinary_read_csv = pd.read_csv
    def no_assessment(path, *args, **kwargs):
        name = str(path)
        if 'assessment_targets' in name or name.endswith('predictions.csv'):
            raise AssertionError('Outer assessment targets forbidden during calibration')
        return ordinary_read_csv(path, *args, **kwargs)
    pd.read_csv = no_assessment
    try:
        X = pd.read_csv(source / 'inputs/descriptors.csv', index_col=0)
        assert not {'energy_diff', 'target', 'y', 'reference_eV'} & set(X.columns)
        for level in range(9):
            path = ROOT / f'level_{level:02d}.h5'
            if not pilot and path.exists():
                raise FileExistsError('Refusing to overwrite calibration package: ' + str(path))
            handle = None
            if not pilot:
                handle = h5py.File(path.with_suffix('.h5.tmp'), 'w')
                handle.attrs.update(format='sisso_query_precision_v1', dataset=DATASET, level=level,
                                    calibration_complete=False, outer_targets_loaded=False,
                                    core_sha256=precision.CORE_SHA256, query_dependent_weights=True,
                                    protocol_sha256=sha(ROOT / 'RUN_SPECIFICATION.json'))
                handle.create_dataset('compounds', data=np.asarray(X.index.tolist(), dtype=object), dtype=h5py.string_dtype())
            try:
                for split in ([0] if pilot else range(150)):
                    for dimension in [2, 3]:
                        meta, U, W, pred = prepare(level, split, dimension, X)
                        if pilot:
                            # Independent least-squares geometry for every actual pilot member.
                            for j, record in enumerate(meta['members']):
                                model, _ = precision.read_model(level, split, j, dimension)
                                _, fit = precision.model_values(model, X.loc[model['fit_compounds']])
                                _, query = precision.model_values(model, X)
                                geometry = record['score_geometry']
                                D = np.column_stack([np.ones(len(fit)), (fit-np.asarray(geometry['center']))/np.asarray(geometry['scale'])])
                                Q = np.column_stack([np.ones(len(query)), (query-np.asarray(geometry['center']))/np.asarray(geometry['scale'])])
                                coordinates = np.linalg.lstsq(D.T, Q.T, rcond=None)[0]
                                independent = 1 + np.sum(coordinates**2, axis=0)
                                np.testing.assert_allclose(U[:, j], independent, rtol=5e-9, atol=1e-8)
                        else:
                            group = handle.create_group(f'{dimension}D/split_{split:03d}')
                            put(group, 'calibration_json', np.frombuffer(json.dumps(meta, separators=(',', ':'), allow_nan=False).encode(), dtype='u1'))
                            put(group, 'scores', U)
                            put(group, 'weights', W)
                            put(group, 'prediction', pred)
                        results.append(dict(level=level, split=split, dimension=dimension,
                                            members=20, maximum_condition=max(m['score_geometry']['condition_number'] for m in meta['members']),
                                            minimum_weight=float(W.min()), maximum_weight=float(W.max())))
                if handle is not None:
                    handle.attrs['calibration_complete'] = True
            finally:
                if handle is not None:
                    handle.close()
            if not pilot:
                path.with_suffix('.h5.tmp').replace(path)
            precision.close_archives()
            progress = dict(dataset=DATASET, stage='pilot' if pilot else 'calibration', complete_ensembles=len(results),
                            planned_ensembles=18 if pilot else 2700, members=len(results)*20,
                            seconds=time.monotonic()-start, outer_targets_loaded=False)
            write(ROOT / ('PILOT_PROGRESS.json' if pilot else 'PROGRESS.json'), progress)
            print(DATASET, 'PILOT' if pilot else 'CALIBRATED', level, len(results), 'ensembles', 'seconds',round(progress['seconds'],1), flush=True)
    finally:
        pd.read_csv = ordinary_read_csv
    if pilot:
        write(ROOT / 'PILOT_PASSED.json', dict(passed=True, dataset=DATASET, members=360,
                                               ensembles=18, independent_geometry_checked=True,
                                               outer_targets_loaded=False, results=results))
    else:
        write(ROOT / 'CALIBRATION_FROZEN.json', dict(passed=True, dataset=DATASET, method=precision.METHOD,
                score=precision.SCORE, complete_ensembles=2700, members=54000, outer_targets_loaded=False,
                query_dependent_weights=True, fixed70_30_used=False,
                native_models_refitted=0, new_SFS_searches=0,
                packages={f'level_{i:02d}.h5':sha(ROOT/f'level_{i:02d}.h5') for i in range(9)},
                protocol_sha256=sha(ROOT/'RUN_SPECIFICATION.json'), frozen_UTC=datetime.now(timezone.utc).isoformat(),
                maximum_condition=max(x['maximum_condition'] for x in results), seconds=time.monotonic()-start))


def metric(truth, prediction):
    error = prediction-truth
    denominator = float(np.sum((truth-truth.mean())**2))
    return dict(MAE=float(np.mean(abs(error))), RMSE=float(np.sqrt(np.mean(error**2))),
                R2=float(1-np.sum(error**2)/denominator), MaxAE=float(max(abs(error))))


def assess():
    frozen = read(ROOT / 'CALIBRATION_FROZEN.json')
    assert frozen['passed'] and frozen['outer_targets_loaded'] is False and frozen['complete_ensembles'] == 2700
    for name, digest in frozen['packages'].items():
        assert sha(ROOT / name) == digest
    source = precision.source_root()
    expected = read(source / 'CAMPAIGN_SPECIFICATION.json')['assessment_targets_sha256']
    assert sha(source/'inputs/assessment_targets.csv') == expected
    truth = pd.read_csv(source/'inputs/assessment_targets.csv', index_col=0).iloc[:, 0]
    rows = []
    maximum_constant_weight_difference = 0.0
    for level in range(9):
        with h5py.File(ROOT/f'level_{level:02d}.h5', 'r') as h:
            compounds = list(h['compounds'].asstr()[()])
            y = truth.loc[compounds]
            for dimension in [2, 3]:
                for split in range(150):
                    group = h[f'{dimension}D/split_{split:03d}']
                    meta = json.loads(group['calibration_json'][()].tobytes())
                    prediction = pd.Series(group['prediction'][()], index=compounds)
                    W = group['weights'][()]
                    maximum_constant_weight_difference = max(maximum_constant_weight_difference,
                                                             float(np.max(abs(W-W[0]))))
                    for partition, ids in [('train', meta['training_compounds']), ('test', meta['test_compounds'])]:
                        rows.append(dict(dataset=DATASET, level=level, split=split, dimension=dimension,
                                         partition=partition, **metric(y.loc[ids].to_numpy(), prediction.loc[ids].to_numpy())))
        print(DATASET, 'ASSESSED_LEVEL',level, flush=True)
    frame = pd.DataFrame(rows)
    (ROOT/'results').mkdir(exist_ok=True)
    frame.to_csv(ROOT/'results/PER_SPLIT_METRICS.csv', index=False)
    summaries = []
    for (level, dimension, partition), group in frame.groupby(['level','dimension','partition']):
        assert len(group) == 150
        row = dict(dataset=DATASET, level=level, dimension=dimension, partition=partition,
                   completed_splits=150, negative_R2_count=int((group.R2<0).sum()))
        for name in ['MAE','RMSE','R2','MaxAE']:
            row[name+'_mean'] = float(group[name].mean())
            row[name+'_std'] = float(group[name].std(ddof=0))
        row.update(maximum_split_MAE=float(group.MAE.max()), maximum_split_RMSE=float(group.RMSE.max()),
                   maximum_individual_error=float(group.MaxAE.max()))
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(ROOT/'results/SUMMARY_ALL_METRICS.csv', index=False)
    baseline = pd.read_csv(source/'results/SUMMARY_ALL_METRICS.csv')
    baseline.merge(summary, on=['dataset','level','dimension','partition'], suffixes=('_validation_MSE','_query_precision'), validate='one_to_one').to_csv(ROOT/'results/WEIGHT_RULE_COMPARISON.csv', index=False)
    assert maximum_constant_weight_difference > 0
    write(ROOT/'ASSESSMENT_COMPLETE.json', dict(passed=True, dataset=DATASET, all150_splits=True,
           levels=9, dimensions=[2,3], ensembles=2700, per_partition_metrics=len(frame),
           query_dependent_weights_verified=True, all_negative_R2_retained=True,
           maximum_query_weight_difference=maximum_constant_weight_difference,
           weighting_protocol_chosen_before_this_rescoring=True,
           model_fits=0, new_SFS_searches=0, performance_SD_ddof=0,
           completed_UTC=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['pilot','calibrate','assess'], required=True)
    arguments = parser.parse_args()
    if arguments.stage == 'assess':
        assess()
    else:
        calibrate(pilot=arguments.stage=='pilot')
