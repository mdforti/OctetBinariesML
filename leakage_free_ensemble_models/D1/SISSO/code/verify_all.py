"""Independently verify all saved SISSO geometry, calibration and weighted predictions."""
from pathlib import Path
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_name] = '1'
import hashlib
import json
import time

import h5py
import numpy as np
import pandas as pd

import query_precision as precision

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def verify():
    start = time.monotonic()
    source = precision.source_root()
    X = pd.read_csv(source/'inputs/descriptors.csv', index_col=0)
    frozen = read(ROOT/'CALIBRATION_FROZEN.json')
    assert frozen['passed'] and not frozen['outer_targets_loaded']
    model_count = ensemble_count = 0
    maximum = dict(independent_score_relative=0., calibration_relative=0., native_component_absolute=0.,
                   stored_weight_absolute=0., stored_prediction_absolute=0.)
    for level in range(9):
        package = ROOT/f'level_{level:02d}.h5'
        with h5py.File(package, 'r') as h:
            assert h.attrs['calibration_complete'] and h.attrs['query_dependent_weights']
            assert not h.attrs['outer_targets_loaded']
            assert h.attrs['core_sha256'] == precision.CORE_SHA256
            assert len(h['2D']) == 150 and len(h['3D']) == 150
            for dim in [2, 3]:
                for split in range(150):
                    group = h[f'{dim}D/split_{split:03d}']
                    meta = json.loads(group['calibration_json'][()].tobytes())
                    partition = read(source/f'level_{level:02d}/inputs/split_{split:03d}.json')
                    U = group['scores'][()]
                    W = group['weights'][()]
                    prediction = group['prediction'][()]
                    with np.load(source/f'level_{level:02d}/results/{dim}D/split_{split:03d}/DETAILS.npz') as details:
                        components = details['components'].copy()
                    scales = []
                    for j, record in enumerate(meta['members']):
                        model, digest = precision.read_model(level, split, j, dim)
                        assert digest == record['source_model_sha256'] and record['member'] == j
                        assert model['fit_compounds'] == partition['members'][j]['fit_compounds']
                        assert model['validation_compounds'] == partition['members'][j]['validation_compounds']
                        assert not (set(model['fit_compounds'])|set(model['validation_compounds'])) & set(meta['test_compounds'])
                        actual, basis = precision.model_values(model, X)
                        np.testing.assert_allclose(actual, components[:, j], rtol=1e-9, atol=1e-8)
                        maximum['native_component_absolute'] = max(maximum['native_component_absolute'], float(max(abs(actual-components[:, j]))))
                        fitting = X.index.get_indexer(model['fit_compounds'])
                        val = X.index.get_indexer(model['validation_compounds'])
                        center = basis[fitting].mean(0)
                        scale = basis[fitting].std(0)
                        g = record['score_geometry']
                        np.testing.assert_allclose(center, g['center'], rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(scale, g['scale'], rtol=1e-12, atol=1e-12)
                        Z = np.column_stack([np.ones(len(X)), (basis-center)/scale])
                        coordinates = np.linalg.lstsq(Z[fitting].T, Z.T, rcond=None)[0]
                        independent_u = 1+np.sum(coordinates**2, axis=0)
                        np.testing.assert_allclose(U[:, j], independent_u, rtol=5e-9, atol=1e-8)
                        maximum['independent_score_relative'] = max(maximum['independent_score_relative'], float(np.max(abs(U[:, j]-independent_u)/independent_u)))
                        native_own = np.asarray(model['validation_predictions'])
                        errors = (native_own-np.asarray(partition['members'][j]['validation_targets']))**2
                        independent_c = float(np.mean((errors+1e-6)/independent_u[val]))
                        np.testing.assert_allclose(independent_c, record['calibration_scale'], rtol=5e-9, atol=1e-15)
                        maximum['calibration_relative'] = max(maximum['calibration_relative'], abs(independent_c-record['calibration_scale'])/independent_c)
                        scales.append(record['calibration_scale'])
                        model_count += 1
                    risks = U*np.asarray(scales)[None, :]
                    independent_w = 1/risks
                    independent_w /= independent_w.sum(axis=1, keepdims=True)
                    independent_prediction = np.sum(components*independent_w, axis=1)
                    np.testing.assert_allclose(W, independent_w, rtol=1e-14, atol=1e-15)
                    np.testing.assert_allclose(prediction, independent_prediction, rtol=1e-13, atol=1e-13)
                    assert (W>0).all() and np.isfinite(W).all()
                    maximum['stored_weight_absolute'] = max(maximum['stored_weight_absolute'],float(np.max(abs(W-independent_w))))
                    maximum['stored_prediction_absolute'] = max(maximum['stored_prediction_absolute'],float(np.max(abs(prediction-independent_prediction))))
                    ensemble_count += 1
        precision.close_archives()
        print(precision.DATASET, 'VERIFIED_LEVEL',level,'member models',model_count,flush=True)
    # New query IDs, single-row batches, row permutations and forbidden target input.
    for dim in [2, 3]:
        package = ROOT/'level_04.h5'
        query = X.iloc[[0, 4, 10]].copy()
        baseline = precision.predict(package, dim, 0, query)
        renamed = query.copy()
        renamed.index = ['new_case_a', 'new_case_b', 'new_case_c']
        other = precision.predict(package, dim, 0, renamed)
        np.testing.assert_allclose(baseline[0], other[0], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(baseline[2], other[2], rtol=1e-13, atol=1e-13)
        reversed_result = precision.predict(package, dim, 0, query.iloc[::-1])
        np.testing.assert_allclose(baseline[0], reversed_result[0][::-1], rtol=1e-12, atol=1e-12)
        for j in range(len(query)):
            singleton = precision.predict(package, dim, 0, query.iloc[[j]])
            np.testing.assert_allclose(baseline[0][j], singleton[0][0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(baseline[2][j], singleton[2][0], rtol=1e-12, atol=1e-12)
        try:
            precision.predict(package, dim, 0, query.assign(energy_diff=0.0))
        except ValueError:
            pass
        else:
            raise AssertionError('Target-bearing query accepted')
    precision.close_archives()
    assert model_count == 54000 and ensemble_count == 2700
    record = dict(passed=True, dataset=precision.DATASET, member_dimension_models=model_count,
                  ensembles=ensemble_count, all150_splits_all9_levels=True,
                  independent_linear_solve_scores_verified=True, own_validation_calibration_verified=True,
                  shared_KRR_calibration_and_pooling=True, new_query_ids_supported=True,
                  query_batch_and_order_invariance=True, target_bearing_queries_rejected=True,
                  model_fits=0, changed_fitted_models=0, maximum_differences=maximum,
                  seconds=time.monotonic()-start)
    (ROOT/'FULL_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
    print('FULL_VERIFICATION_PASSED',json.dumps(record),flush=True)


if __name__ == '__main__':
    verify()
