"""Verify the portable package against saved predictions, with every fit blocked."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import argparse
import json
import os
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import final_krr_weighting as core
import portable_ensemble
import hdf5_ensemble as storage
from data_loader import load_dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASET = 'D2'


def verify(all_splits=False, recalibrate=False, checksums=False):
    start = time.monotonic()
    lock = core.read_json(HERE/'MODEL_SPECIFICATION.json')
    assert core.sha256(Path(core.__file__)) == lock['core_sha256']
    if checksums:
        inventory = core.read_json(ROOT.parent/'PACKAGE_SHA256.json')
        local = {relative: value for relative, value in inventory.items() if relative.startswith(DATASET+'/')}
        for relative, expected in local.items():
            assert core.sha256(ROOT.parent/relative) == expected, relative
        print('PACKAGE_CHECKSUMS_PASSED', len(local), flush=True)
    records = []
    maxima = dict(prediction_eV=0., component_eV=0., weight=0., calibrated_risk=0.)
    for dataset in (DATASET,):
        X, y = load_dataset(dataset)
        expected_metrics = pd.read_csv(ROOT/'results/PER_SPLIT_METRICS.csv')
        for level in range(9):
            for split in (range(150) if all_splits else (0,)):
                model_path = ROOT/f'models/level_{level:02d}/split_{split:03d}/ENSEMBLE.json'
                folder = ROOT/f'results/level_{level:02d}/split_{split:03d}'
                expected = storage.read_csv(folder/'predictions.csv', index_col=0)
                with storage.load_npz(folder/'DETAILS.npz') as values:
                    source_components = values['components']
                    source_weights = values['weights']
                    source_risk = values['calibrated_variance' if dataset == 'D1' else 'calibrated_risk']
                with ExitStack() as stack, threadpool_limits(1):
                    for cls in (KernelRidge, StandardScaler, SimpleImputer, SequentialFeatureSelector):
                        stack.enter_context(patch.object(cls, 'fit', side_effect=AssertionError('No fitting in verification')))
                    stack.enter_context(patch.object(pd, 'read_csv', side_effect=AssertionError('Inference cannot load targets or dataset CSVs')))
                    spec, runtime = portable_ensemble.runtime_from_spec(model_path)
                    train = spec['training_compounds']
                    test = spec['test_compounds']
                    assert set(train).isdisjoint(test) and set(train+test) == set(X.index)
                    for member, saved in zip(runtime, spec['members']):
                        np.testing.assert_array_equal(member['model'][:-1].transform(X.loc[saved['fit_compounds'], saved['features']]), member['model'].named_steps['krr'].X_fit_)
                        if recalibrate:
                            own = saved['own_validation_compounds']
                            replay = core.calibrate_member(member, X.loc[own], y.loc[own], saved['fit_compounds'])
                            for key in ('calibration_scale', 'own_predictions', 'own_kernel_variance', 'own_squared_errors'):
                                np.testing.assert_allclose(replay[key], saved[key], rtol=1e-10, atol=1e-10)
                    offset = 0
                    for partition, ids in (('train', train), ('test', test)):
                        prediction, components, weights, risk = core.predict_runtime(runtime, X.loc[ids])
                        saved = expected.loc[ids]
                        assert (saved.partition == partition).all()
                        np.testing.assert_allclose(prediction, saved.prediction_eV, rtol=0, atol=1e-6)
                        sl = slice(offset, offset+len(ids))
                        np.testing.assert_allclose(components, source_components[sl], rtol=1e-9, atol=1e-7)
                        np.testing.assert_allclose(weights, source_weights[sl], rtol=1e-9, atol=1e-7)
                        np.testing.assert_allclose(risk, source_risk[sl], rtol=1e-9, atol=1e-6)
                        maxima['prediction_eV'] = max(maxima['prediction_eV'], float(np.max(abs(prediction-saved.prediction_eV))))
                        maxima['component_eV'] = max(maxima['component_eV'], float(np.max(abs(components-source_components[sl]))))
                        maxima['weight'] = max(maxima['weight'], float(np.max(abs(weights-source_weights[sl]))))
                        maxima['calibrated_risk'] = max(maxima['calibrated_risk'], float(np.max(abs(risk-source_risk[sl]))))
                        np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=1e-12, atol=1e-12)
                        assert (weights > 0).all()
                        truth = y.loc[ids].to_numpy()
                        np.testing.assert_allclose(truth, saved.reference_eV.to_numpy(), rtol=0, atol=1e-14)
                        metric = expected_metrics[(expected_metrics.level == level) & (expected_metrics.split == split) & (expected_metrics.partition == partition)].iloc[0]
                        actual = dict(MAE=mean_absolute_error(truth, prediction), RMSE=np.sqrt(mean_squared_error(truth, prediction)),
                                      R2=r2_score(truth, prediction), MaxAE=float(np.max(abs(prediction-truth))))
                        for key, value in actual.items():
                            np.testing.assert_allclose(value, metric[key], rtol=1e-5, atol=1e-7)
                        offset += len(ids)
                    if split == 0:
                        query = X.loc[test]
                        base = core.predict_runtime(runtime, query)[0]
                        reversed_prediction = core.predict_runtime(runtime, query.iloc[::-1])[0][::-1]
                        np.testing.assert_allclose(reversed_prediction, base, rtol=0, atol=1e-6)
                        renamed = query.copy()
                        renamed.index = [f'new_compound_{i}' for i in range(len(query))]
                        np.testing.assert_array_equal(core.predict_runtime(runtime, renamed)[0], base)
                        single = np.array([core.predict_runtime(runtime, query.iloc[[i]])[0][0] for i in range(len(query))])
                        np.testing.assert_allclose(single, base, rtol=0, atol=1e-6)
                        try:
                            core.predict_runtime(runtime, query.assign(energy_diff=0.))
                        except ValueError:
                            pass
                        else:
                            raise AssertionError('Target column accepted')
                records.append(dict(dataset=dataset, level=level, split=split))
                if len(records) % 150 == 0:
                    print('PORTABLE_ENSEMBLES_VERIFIED', len(records), flush=True)
    return dict(passed=True, ensembles_verified=len(records), native_member_loads=len(records)*20, train_test_metric_groups_verified=len(records)*2,
                all_fits_and_dataset_reading_blocked_during_inference=True, calibration_replayed=recalibrate,
                row_name_order_and_single_batch_checks_at_all_nine_levels=True,
                maximum_differences=maxima, core_sha256=lock['core_sha256'], seconds=time.monotonic()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-splits', action='store_true')
    parser.add_argument('--recalibrate', action='store_true')
    parser.add_argument('--checksums', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('Use a new output path')
    result = verify(args.all_splits, args.recalibrate, args.checksums)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
