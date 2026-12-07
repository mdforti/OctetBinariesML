"""Paired averaged/orbital-resolved rerun of the finalized common33 KRR.

The stored orbital-study avg/sp inputs share the same BOPfox calculations.
They are intentionally not substituted for the main-paper descriptor table.
SFS sees only a member's fitting rows. Its list is fixed during parameter CV.
Only the separate member calibration labels set the unchanged query weights.
One coordinator writes each dataset's compact HDF5 packages; workers never do.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types

sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import h5py
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, ShuffleSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]   # feature_checks/cuag_d_onsite/orbital/code
CODE = REPO / 'leakage_free_ensemble_models/D1/code'
ACCEL = CODE / 'reproduction_sources/D1_ensemble_weighting_test'
OUT = HERE.parent / 'results'   # corrected Cu/Ag d level run (untracked)
sys.path.insert(0, str(CODE))
import final_krr_weighting as core
import hdf5_ensemble as final_storage
from data_loader import load_dataset


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def table_hash(X, y):
    return digest(X.to_csv().encode() + y.to_csv().encode())


def data(dataset, variant, level):
    atomic = pd.read_csv(REPO / 'data/all_atomic_features.csv', index_col=0)
    # Corrected r_pi (Zunger): the stored column has |r_p^B + r_s^B|; same fix as fair_test --fix-rpi.
    atomic['r_pi'] = (atomic.r_p_A - atomic.r_s_A).abs() + (atomic.r_p_B - atomic.r_s_B).abs()
    orbital = pd.read_csv(REPO / f'feature_checks/cuag_d_onsite/sp/Diff_ratio_rec_coeff_wo_{variant}_cuag_d_fixed.csv', index_col=0)
    assert atomic.index.is_unique and orbital.index.is_unique
    assert set(atomic.index) == set(orbital.index)
    if dataset == 'D2':
        atomic = atomic.drop(index=['BN', 'C2', 'LiBr', 'LiCl'])
    elif dataset != 'D1':
        raise ValueError(dataset)
    # Filter by the predefined recursion order, never by whole-dataset statistics.
    import re
    pattern = r'(?:Diff|Ratio)_RS_ZB_[ab]_(?:[sp]_)?(\d+)_(?:ave|min|max)'
    columns = []
    for name in orbital:
        match = re.fullmatch(pattern, name)
        if match is None:
            raise ValueError('Unexpected orbital-study feature: ' + name)
        if 1 <= int(match.group(1)) <= level:
            columns.append(name)
    y = atomic.pop('energy_diff').astype(float)
    X = atomic.join(orbital.loc[:, columns]).astype(float)
    assert X.index.equals(y.index) and len(X) == (82 if dataset == 'D1' else 78)
    assert np.isfinite(X.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
    assert not core.FORBIDDEN_TARGET_COLUMNS.intersection(X.columns)
    return X, y


@dataclass(frozen=True)
class SFSConfig:
    recursion_order: int
    sfs_folds: int = 10
    seed: int = 42
    selection_jobs: int = 1


def training_inputs(X, y, config):
    """Adapter for the preserved scorer; candidate columns are already filtered."""
    assert X.index.is_unique and X.index.equals(y.index)
    assert not core.FORBIDDEN_TARGET_COLUMNS.intersection(X.columns)
    assert np.isfinite(X.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
    assert config.sfs_folds == 10 and config.seed == 42 and config.selection_jobs == 1
    return X


# The old shared_sfs module imports historical, deleted trial directories. Only
# its input-validator interface is needed by the preserved fast/algebraic scorer.
# The adapter does not change folds, search, kernel parameters or candidate order.
_bridge = types.ModuleType('shared_sfs')
_bridge.training_inputs = training_inputs
sys.modules['shared_sfs'] = _bridge
sys.path.insert(0, str(ACCEL))
import algebraic_sfs
from mlxtend.feature_selection import SequentialFeatureSelector


def sources():
    paths = [Path(__file__), CODE/'final_krr_weighting.py', CODE/'KRR_GRID.json',
        CODE/'MODEL_SPECIFICATION.json', CODE/'ENVIRONMENT.json', CODE/'hdf5_ensemble.py', CODE/'data_loader.py',
        ACCEL/'algebraic_sfs.py', ACCEL/'fast_sfs.py',
        REPO/'data/all_atomic_features.csv', REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',
        REPO/'feature_checks/cuag_d_onsite/sp/sp_RocksaltsResultsBondSpecific_wOnsites_cuag_d_fixed.pkl',
        REPO/'feature_checks/cuag_d_onsite/sp/sp_ZincblendsResultsBondSpecific_wOnsites_cuag_d_fixed.pkl',
        REPO/'sp_orbital_study/featurize_sp.py',
        REPO/'feature_checks/cuag_d_onsite/sp/Diff_ratio_rec_coeff_wo_avg_cuag_d_fixed.csv',
        REPO/'feature_checks/cuag_d_onsite/sp/Diff_ratio_rec_coeff_wo_sp_cuag_d_fixed.csv']
    paths += [REPO/f'leakage_free_ensemble_models/{d}/reference_fixed_three_features/run_manifest.json' for d in ('D1','D2')]
    return {str(p.relative_to(REPO)): core.sha256(p) for p in paths}


def versions():
    return {name: importlib.metadata.version(name) for name in
        ['numpy', 'pandas', 'scipy', 'scikit-learn', 'mlxtend', 'joblib', 'h5py', 'threadpoolctl']}


def verify_inputs():
    """Reproduce both study tables from saved raw orbital calculations, in memory."""
    tree = ast.parse((REPO/'sp_orbital_study/featurize_sp.py').read_text())
    namespace = dict(np=np, pd=pd, LEVELS=range(10), STATS=['max','min','range','ave'])
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != 'diff_ratio':
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'featurize_sp.py', 'exec'), namespace)
    class SavedNumpyUnpickler(pickle.Unpickler):
        # Saved raw files used NumPy2's private module spelling. The pinned
        # finalized NumPy1 environment has the same array reconstruction API.
        def find_class(self, module, name):
            if module.startswith('numpy._core.'):
                module = module.replace('numpy._core.', 'numpy.core.', 1)
            return super().find_class(module, name)
    raw = {}
    for structure,name in [('RS','Rocksalts'),('ZB','Zincblends')]:
        with (REPO/f'feature_checks/cuag_d_onsite/sp/sp_{name}ResultsBondSpecific_wOnsites_cuag_d_fixed.pkl').open('rb') as handle:
            raw[structure] = SavedNumpyUnpickler(handle).load()
    audit = {}
    for variant, function in [('avg','descriptors_avg'),('sp','descriptors_sp')]:
        rs, zb = [namespace[function](raw[s], s) for s in ('RS','ZB')]
        columns = {}
        for col in rs:
            if col.endswith('_range'):
                continue
            body = col[3:]
            columns['Diff_RS_ZB_'+body] = rs[col] - zb['ZB_'+body]
            columns['Ratio_RS_ZB_'+body] = rs[col] / zb['ZB_'+body].replace(0, np.nan)
        fresh = pd.DataFrame(columns)
        saved = pd.read_csv(REPO/f'feature_checks/cuag_d_onsite/sp/Diff_ratio_rec_coeff_wo_{variant}_cuag_d_fixed.csv', index_col=0)
        assert fresh.index.equals(saved.index) and fresh.columns.equals(saved.columns)
        np.testing.assert_allclose(fresh, saved, rtol=1e-12, atol=1e-12, equal_nan=True)
        audit[variant] = dict(shape=list(fresh.shape), reproduced_from_saved_raw_orbital_runs=True,
            maximum_absolute_roundtrip_difference=float(np.nanmax(abs(fresh.to_numpy()-saved.to_numpy()))))
    main, _ = load_dataset('D1', REPO)
    study, _ = data('D1','avg',8)
    differences = {}
    for level in (1,4,8):
        names = [n for n in data('D1','avg',level)[0] if n.startswith(('Diff_','Ratio_'))]
        differences[str(level)] = float(np.max(abs(main.loc[study.index,names].to_numpy()-study[names].to_numpy())))
    audit['main_vs_paired_study_averages_max_abs_difference'] = differences
    audit['interpretation'] = ('The paired avg/sp tables share saved BOPfox runs. The main-paper averaged '
        'table is numerically different, so it is not used as the orbital-resolution control. '
        'This does not revise the main-paper models or establish physical input provenance beyond the saved runs.')
    return audit


def prepare():
    expected = read(CODE/'ENVIRONMENT.json')
    assert all(versions()[name] == value for name,value in expected.items())
    lock = read(CODE/'MODEL_SPECIFICATION.json')
    grid = read(CODE/'KRR_GRID.json')['param_grid']
    assert lock['core_sha256'] == core.sha256(CODE/'final_krr_weighting.py')
    assert len(list(ParameterGrid(grid))) == 33 and lock['rule']['fixed70_30_used'] is False
    d2code = REPO/'leakage_free_ensemble_models/D2/code'
    assert read(d2code/'KRR_GRID.json')['param_grid'] == grid
    assert core.sha256(d2code/'final_krr_weighting.py') == lock['core_sha256']
    protocol = dict(kind='paired_orbital_resolution_common33_v1_cuag_d_fixed_rpi_fixed', r_pi_corrected=True, created_UTC=now(),
        output=str(OUT), datasets=['D1','D2'], variants=['avg','sp'], levels=list(range(1,9)),
        outer_splits=150, members=20, seed=42, SFS_once_on_member_fit_before_fixed_feature_tuning=True,
        SFS=dict(folds=10, forward=True, floating=True, k_features='best', scoring='neg_mean_squared_error',
            estimator=dict(kernel='poly',alpha=1.,gamma=None,degree=3,coef0=1.)),
        tuning=dict(splits=10,validation_fraction=.2,grid=grid,candidate_count=33),
        member_calibration_fraction=.1, weighting_method=core.METHOD,
        error_floor_eV_squared=core.ERROR_FLOOR_EV2, fixed70_30_used=False,
        input_audit=verify_inputs(), versions=versions(), source_sha256=sources(),
        internal_tuning_scores='Conditional on SFS selected on full member-fitting pool; calibration and outer tests excluded from SFS/tuning.',
        AtomicF_control='Verified unchanged finalized level00 metrics reused; no duplicate atomic fits.',
        interpretation='All150 existing development splits retained; not independent fresh-split confirmation.',
        partitions={})
    for dataset in ('D1','D2'):
        reference = read(REPO/f'leakage_free_ensemble_models/{dataset}/reference_fixed_three_features/run_manifest.json')
        X,y = data(dataset,'avg',1)
        parts = reference['partitions']
        assert len(parts) == 150
        records = []
        for number,part in enumerate(parts):
            assert part['split'] == number
            train,test = part['training_compounds'],part['test_compounds']
            assert set(train).isdisjoint(test) and set(train)|set(test) == set(X.index)
            members = []
            for fi,vi in ShuffleSplit(20,test_size=.1,random_state=42).split(train):
                members.append(dict(fit_compounds=[train[i] for i in fi],
                    own_validation_compounds=[train[i] for i in vi]))
            # Check every original level and split. This protects actual compound
            # order and member partitions, rather than assuming a matching seed.
            for level in range(9):
                original = final_storage.read_json(REPO/f'leakage_free_ensemble_models/{dataset}/models/level_{level:02d}/split_{number:03d}/ENSEMBLE.json')
                assert original['training_compounds'] == train and original['test_compounds'] == test
                for current,saved in zip(members,original['members']):
                    assert current['fit_compounds'] == saved['fit_compounds']
                    assert current['own_validation_compounds'] == saved['own_validation_compounds']
                assert len(original['members']) == 20
            records.append(dict(split=number,training_compounds=train,test_compounds=test,members=members))
        protocol['partitions'][dataset] = records
        print(dataset, 'all nine existing levels: 150 outer / 3000 member partitions verified', flush=True)
    raw = json.dumps(protocol,sort_keys=True,allow_nan=False).encode()
    protocol['protocol_sha256'] = digest(raw)
    destination = HERE/'PROTOCOL.json'
    if destination.exists():
        raise FileExistsError('Protocol already prepared; do not replace a running campaign.')
    write(destination, protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    print('Prepared paired protocol', protocol['protocol_sha256'], flush=True)


def protocol():
    p = read(HERE/'PROTOCOL.json')
    assert p['source_sha256'] == sources(), 'Scientific source/input changed after preparation'
    assert p['versions'] == versions(), 'Runtime differs from the prepared environment'
    unsigned = {k:v for k,v in p.items() if k != 'protocol_sha256'}
    assert digest(json.dumps(unsigned,sort_keys=True,allow_nan=False).encode()) == p['protocol_sha256']
    return p


def fit_member(fit_X, fit_y, calibration_X, calibration_y, query_X, level, grid):
    """Training boundary: no outer-test labels or outer-level target vector."""
    started = time.perf_counter()
    assert set(fit_X.index).isdisjoint(calibration_X.index)
    selection = algebraic_sfs.select_features(fit_X, fit_y, SFSConfig(level))
    names = selection['features']
    selected = np.array([fit_X.columns.get_loc(n) for n in names], dtype=np.int16)
    assert list(selected) == sorted(selected.tolist()) and len(set(names)) == len(names)
    assert selection['fit_compounds'] == fit_X.index.tolist()
    search = GridSearchCV(KernelRidge(), grid, scoring='neg_mean_squared_error',
        cv=ShuffleSplit(10,test_size=.2,random_state=42),n_jobs=1,error_score='raise')
    search.fit(fit_X.loc[:,names].to_numpy(), fit_y.to_numpy())
    model = Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale','passthrough'),('krr',KernelRidge(**search.best_params_))]).fit(fit_X.loc[:,names],fit_y)
    runtime = core.prepare_member(model,names)
    calibration = core.calibrate_member(runtime,calibration_X,calibration_y,fit_X.index.tolist())
    prediction, score = core.member_prediction_and_score(runtime,query_X)
    path = selection['best_subset_at_each_size']
    assert [r['n_features'] for r in path] == list(range(1,len(fit_X.columns)+1))
    mask = np.zeros((len(path),len(fit_X.columns)),dtype=np.uint8)
    for i,record in enumerate(path):
        mask[i,[fit_X.columns.get_loc(n) for n in record['features']]] = 1
    cv = np.array([-search.cv_results_[f'split{i}_test_score'] for i in range(10)]).T
    assert cv.shape == (33,10) and np.isfinite(cv).all()
    assert int(np.argmin(cv.mean(axis=1))) == search.best_index_
    result = dict(selected=selected,dual=model.named_steps['krr'].dual_coef_,
        statistics=model.named_steps['imputer'].statistics_,candidate=int(search.best_index_),
        calibration_scale=calibration['calibration_scale'],prediction=prediction,score=score,
        cv_mse=cv,sfs_cv_mse=np.array([r['cv_mse'] for r in path]),
        sfs_path=np.packbits(mask,axis=1),sfs_selected_mse=selection['sfs_cv_mse'],
        execution=selection['execution'],training_data_sha256=table_hash(fit_X,fit_y),
        elapsed_seconds=time.perf_counter()-started)
    assert np.isfinite(result['dual']).all() and result['calibration_scale'] > 0
    return result, selection, model


_WORK = {}


def initialize_worker(dataset, p):
    threadpool_limits(1)
    _WORK.update(dataset=dataset,protocol=p,cache={})


def task_worker(task):
    variant,level,split,member = task
    key = (variant,level)
    if key not in _WORK['cache']:
        _WORK['cache'][key] = data(_WORK['dataset'],variant,level)
    X,y = _WORK['cache'][key]
    p = _WORK['protocol']
    partition = p['partitions'][_WORK['dataset']][split]
    record = partition['members'][member]
    fi,vi = record['fit_compounds'],record['own_validation_compounds']
    assert (set(fi)|set(vi)).isdisjoint(partition['test_compounds'])
    result,_,_ = fit_member(X.loc[fi],y.loc[fi],X.loc[vi],y.loc[vi],X,level,p['tuning']['grid'])
    result['fit_index'] = X.index.get_indexer(fi).astype(np.int16)
    result['calibration_index'] = X.index.get_indexer(vi).astype(np.int16)
    return task,result


def preflight():
    p = protocol()
    reports = []
    # Check accelerated selection against native sklearn/mlxtend searches on
    # real fitting pools, with both feature variants and both dataset sizes.
    for dataset,variant in [('D1','avg'),('D1','sp'),('D2','sp')]:
        X,y = data(dataset,variant,1)
        record = p['partitions'][dataset][0]['members'][0]
        fi,vi = record['fit_compounds'],record['own_validation_compounds']
        result,selected,model = fit_member(X.loc[fi],y.loc[fi],X.loc[vi],y.loc[vi],X,1,p['tuning']['grid'])
        native = SequentialFeatureSelector(KernelRidge(kernel='poly'),k_features='best',
            forward=True,floating=True,scoring='neg_mean_squared_error',
            cv=KFold(10,shuffle=True,random_state=42),n_jobs=1)
        begin = time.perf_counter()
        with threadpool_limits(1):
            native.fit(X.loc[fi],y.loc[fi])
        assert list(native.k_feature_names_) == selected['features'], 'Accelerated/native feature path mismatch'
        np.testing.assert_allclose(-native.k_score_,selected['sfs_cv_mse'],rtol=1e-8,atol=1e-10)
        # Rebuild the compact numerical model and compare both its prediction
        # and kernel score with the original fitted sklearn pipeline.
        compact = final_storage.ArrayPipeline(model.named_steps['krr'].X_fit_,result['dual'],result['statistics'],model.named_steps['krr'].get_params())
        runtime = core.prepare_member(compact,selected['features'])
        prediction,score = core.member_prediction_and_score(runtime,X)
        np.testing.assert_allclose(prediction,result['prediction'],rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(score,result['score'],rtol=1e-10,atol=1e-10)
        report = dict(dataset=dataset,variant=variant,level=1,native_selection_and_score_match=True,
            compact_prediction_and_score_match=True,selected_features=selected['features'],
            selected_CV_MSE=selected['sfs_cv_mse'],seconds=result['elapsed_seconds'],
            native_SFS_seconds=time.perf_counter()-begin,
            algebraic_verification=selected['execution'].get('algebraic_CV_verification'))
        if dataset == 'D1' and variant == 'sp':
            result['fit_index'] = X.index.get_indexer(fi).astype(np.int16)
            result['calibration_index'] = X.index.get_indexer(vi).astype(np.int16)
            with tempfile.TemporaryDirectory(prefix='hdf_preflight_',dir=OUT) as temporary:
                path = Path(temporary)/'probe.h5'
                create_package(path,dataset,variant,1,p)
                with h5py.File(path,'r+') as handle:
                    # Serialization/aggregation probe only: the same real fitted
                    # member is copied with distinct positive calibration scales.
                    # These temporary copies are never campaign model results.
                    scales = []
                    for j in range(20):
                        copy = dict(result)
                        copy['calibration_scale'] = result['calibration_scale']*(1+j/20)
                        scales.append(copy['calibration_scale'])
                        store_result(handle,(variant,1,0,j),copy,p)
                    truth = np.asarray(y)
                    expected_prediction,expected_weights = core.combine(
                        np.tile(result['prediction'][:,None],(1,20)),
                        result['score'][:,None]*np.asarray(scales)[None,:])
                    assert handle['ensemble_complete'][0] and handle['complete'][0].all()
                    np.testing.assert_allclose(handle['ensemble_prediction'][0],expected_prediction,rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(handle['ensemble_weights'][0],expected_weights,rtol=1e-12,atol=1e-12)
                    for k,key in enumerate(('training_compounds','test_compounds')):
                        indices = X.index.get_indexer(p['partitions'][dataset][0][key])
                        np.testing.assert_allclose(handle['metrics'][0,k],metrics(truth[indices],expected_prediction[indices]),rtol=1e-12,atol=1e-12)
                    # Reconstruct the deployable state solely from the package.
                    indices = np.flatnonzero(handle['selected_mask'][0,0])
                    raw = handle['raw_descriptors'][:]
                    compact = final_storage.ArrayPipeline(raw[handle['fit_index'][0,0]][:,indices],
                        handle['dual'][0,0],handle['statistics'][0,0][indices],
                        list(ParameterGrid(p['tuning']['grid']))[int(handle['candidate'][0,0])])
                    runtime = core.prepare_member(compact,[X.columns[i] for i in indices])
                    rebuilt_prediction,rebuilt_score = core.member_prediction_and_score(runtime,X)
                    np.testing.assert_allclose(rebuilt_prediction,handle['prediction'][0,0],rtol=1e-11,atol=1e-11)
                    np.testing.assert_allclose(rebuilt_score,handle['score'][0,0],rtol=1e-10,atol=1e-10)
                    # Recover an interrupted final write without touching the
                    # other 19 already-completed member records.
                    handle['complete'][0,0] = False
                    handle['ensemble_complete'][0] = False
                    store_result(handle,(variant,1,0,0),result,p)
                    assert handle['ensemble_complete'][0] and handle['complete'][0].all()
            report['HDF_roundtrip_aggregation_metrics_and_resume_passed'] = True
        reports.append(report)
        print(json.dumps(report),flush=True)
    # Replay one unchanged original member using fresh SFS/tuning/calibration.
    X,y = load_dataset('D1',REPO)
    import re
    cols = [n for n in X if (m:=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',n)) is None or 1<=int(m.group(1))<=1]
    X = X.loc[:,cols]
    saved = final_storage.read_json(REPO/'leakage_free_ensemble_models/D1/models/level_01/split_000/ENSEMBLE.json')['members'][0]
    fi,vi = saved['fit_compounds'],saved['own_validation_compounds']
    result,selected,_ = fit_member(X.loc[fi],y.loc[fi],X.loc[vi],y.loc[vi],X,1,p['tuning']['grid'])
    assert selected['features'] == saved['features'], 'Original-model feature selection not reproduced'
    assert list(ParameterGrid(p['tuning']['grid']))[result['candidate']] == saved['params']
    np.testing.assert_allclose(result['calibration_scale'],saved['calibration_scale'],rtol=1e-8,atol=1e-10)
    reports.append(dict(dataset='D1',variant='original_main',level=1,member=0,split=0,
        original_features_parameters_and_calibration_reproduced=True,seconds=result['elapsed_seconds']))
    write(HERE/'PREFLIGHT.json',dict(protocol_sha256=p['protocol_sha256'],passed=True,UTC=now(),checks=reports))
    print('PREFLIGHT PASSED: native selection, compact inference and original finalized member reproduced.',flush=True)


def package_path(dataset,variant,level):
    return OUT/dataset/variant/f'level_{level:02d}.h5'


def create_package(path,dataset,variant,level,p):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with h5py.File(path,'r') as h:
            assert h.attrs['protocol_sha256'] == p['protocol_sha256']
            assert h.attrs['dataset'] == dataset and h.attrs['variant'] == variant and h.attrs['level'] == level
        return
    X,y = data(dataset,variant,level)
    n,d = X.shape
    nfit,ncal,ntrain,ntest = (65,8,73,9) if dataset=='D1' else (63,7,70,8)
    temporary = path.with_suffix('.h5.creating')
    with h5py.File(temporary,'w') as h:
        h.attrs.update(format='paired_orbital_common33_compact_v1',protocol_sha256=p['protocol_sha256'],
            dataset=dataset,variant=variant,level=level,created_UTC=now(),
            source_inputs_sha256=table_hash(X,y),fixed70_30_used=False,
            weighting_method=core.METHOD,error_floor_eV_squared=core.ERROR_FLOOR_EV2,
            core_sha256=core.sha256(CODE/'final_krr_weighting.py'),
            candidate_grid_json=json.dumps(list(ParameterGrid(p['tuning']['grid']))))
        h.create_dataset('feature_names',data=np.asarray(X.columns,dtype=object),dtype=h5py.string_dtype())
        h.create_dataset('compound_ids',data=np.asarray(X.index,dtype=object),dtype=h5py.string_dtype())
        h.create_dataset('raw_descriptors',data=X.to_numpy(),compression='gzip',shuffle=True,fletcher32=True)
        h.create_dataset('reference_targets_eV_per_atom',data=y.to_numpy(),fletcher32=True)
        h.create_dataset('protocol_json',data=json.dumps(p),dtype=h5py.string_dtype())
        # One row per independently resumable fitted member. Compression is at
        # member granularity, avoiding millions of tiny datasets/joblib files.
        shapes = dict(complete=((150,20),'?',False),selected_mask=((150,20,d),'?',False),
            dual=((150,20,nfit),'f8',np.nan),statistics=((150,20,d),'f8',np.nan),
            fit_index=((150,20,nfit),'i2',-1),calibration_index=((150,20,ncal),'i2',-1),
            candidate=((150,20),'i2',-1),calibration_scale=((150,20),'f8',np.nan),
            prediction=((150,20,n),'f8',np.nan),score=((150,20,n),'f8',np.nan),
            cv_mse=((150,20,33,10),'f8',np.nan),sfs_cv_mse=((150,20,d),'f8',np.nan),
            sfs_path=((150,20,d,(d+7)//8),'u1',0),sfs_selected_mse=((150,20),'f8',np.nan),
            elapsed_seconds=((150,20),'f8',np.nan),
            ensemble_complete=((150,),'?',False),ensemble_prediction=((150,n),'f8',np.nan),
            ensemble_weights=((150,n,20),'f8',np.nan),metrics=((150,2,4),'f8',np.nan))
        for name,(shape,dtype,fill) in shapes.items():
            chunks = (1,1)+shape[2:] if shape[:2] == (150,20) and len(shape)>2 else True
            h.create_dataset(name,shape=shape,dtype=dtype,fillvalue=fill,chunks=chunks,
                compression='gzip',compression_opts=3,shuffle=True,fletcher32=True)
        h.create_dataset('sfs_execution_json',shape=(150,20),dtype=h5py.string_dtype())
        h.create_dataset('training_data_sha256',shape=(150,20),dtype='S64')
        h['metrics'].attrs.update(partitions=json.dumps(['train','test']),metric_names=json.dumps(['MAE','RMSE','R2','MaxAE']))
        h.flush()
    temporary.replace(path)


def metrics(y,prediction):
    return [float(mean_absolute_error(y,prediction)),float(np.sqrt(mean_squared_error(y,prediction))),
        float(r2_score(y,prediction)),float(np.max(abs(y-prediction)))]


def finish_ensemble(h,split,p):
    if h['ensemble_complete'][split] or not h['complete'][split].all():
        return
    pred = h['prediction'][split].T
    risks = (h['score'][split]*h['calibration_scale'][split][:,None]).T
    prediction,weights = core.combine(pred,risks)
    np.testing.assert_allclose(weights.sum(axis=1),1.,rtol=1e-13,atol=1e-13)
    ids = h['compound_ids'].asstr()[:].tolist()
    reference = h['reference_targets_eV_per_atom'][:]
    part = p['partitions'][h.attrs['dataset']][split]
    values = []
    for key in ('training_compounds','test_compounds'):
        indices = [ids.index(n) for n in part[key]]
        values.append(metrics(reference[indices],prediction[indices]))
    h['ensemble_prediction'][split] = prediction
    h['ensemble_weights'][split] = weights
    h['metrics'][split] = values
    h.flush()
    h['ensemble_complete'][split] = True
    h.flush()


def store_result(h,task,result,p):
    _,_,split,member = task
    assert not h['complete'][split,member]
    selected = result['selected']
    d = h['selected_mask'].shape[2]
    mask = np.zeros(d,dtype=bool); mask[selected] = True
    statistics = np.full(d,np.nan); statistics[selected] = result['statistics']
    h['selected_mask'][split,member] = mask
    h['statistics'][split,member] = statistics
    for name in ['dual','fit_index','calibration_index','candidate','calibration_scale','prediction','score',
        'cv_mse','sfs_cv_mse','sfs_path','sfs_selected_mse','elapsed_seconds']:
        h[name][split,member] = result[name]
    h['sfs_execution_json'][split,member] = json.dumps(result['execution'],allow_nan=False)
    h['training_data_sha256'][split,member] = result['training_data_sha256'].encode()
    h.flush()
    h['complete'][split,member] = True
    h.flush()
    finish_ensemble(h,split,p)


def work(dataset,workers,maximum=None):
    p = protocol()
    check = read(HERE/'PREFLIGHT.json')
    assert check['passed'] and check['protocol_sha256'] == p['protocol_sha256']
    host = os.uname().nodename.split('.')[0]   # this copy: aberdeen, mlaptop or an Elysium cpu node
    assert host in ('aberdeen','mlaptop') or re.fullmatch(r'cpu\d{3}', host), host
    folder = OUT/dataset; folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handles = {}
        try:
            for level in range(1,9):
                for variant in ('avg','sp'):
                    path = package_path(dataset,variant,level)
                    create_package(path,dataset,variant,level,p)
                    handles[variant,level] = h5py.File(path,'r+')
                    for split in range(150):
                        finish_ensemble(handles[variant,level],split,p)
            # Paired levels/splits are interleaved. The scheduling order never
            # uses any validation or outer-test metric.
            tasks = [(v,l,s,j) for s in range(150) for l in range(1,9) for v in ('avg','sp') for j in range(20)
                if not handles[v,l]['complete'][s,j]]
            if maximum is not None:
                tasks = tasks[:maximum]
            stopped = [False]
            for sig in (signal.SIGTERM,signal.SIGINT):
                signal.signal(sig,lambda *args: stopped.__setitem__(0,True))
            total_before = sum(int(h['complete'][:].sum()) for h in handles.values())
            started = time.monotonic(); saved = 0; failures = 0
            print(now(),dataset,'START',workers,'workers;',total_before,'completed;',len(tasks),'pending',flush=True)
            iterator = iter(tasks)
            context = mp.get_context('spawn')
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=initialize_worker,initargs=(dataset,p)) as pool:
                pending = {}
                def fill():
                    while not stopped[0] and len(pending)<2*workers:
                        try:
                            task = next(iterator)
                        except StopIteration:
                            break
                        pending[pool.submit(task_worker,task)] = task
                fill()
                while pending:
                    done,_ = cf.wait(pending,timeout=45,return_when=cf.FIRST_COMPLETED)
                    for future in done:
                        task = pending.pop(future)
                        try:
                            received,result = future.result()
                            assert received == task
                            store_result(handles[task[0],task[1]],task,result,p)
                            saved += 1
                        except Exception:
                            failures += 1
                            print(now(),'FAILED',task,traceback.format_exc(),flush=True)
                            if failures >= 3:
                                stopped[0] = True
                        if saved%20 == 0:
                            print(now(),dataset,'saved',total_before+saved,'/48000; elapsed_hours',round((time.monotonic()-started)/3600,4),flush=True)
                    fill()
                    status = dict(dataset=dataset,host=os.uname().nodename,UTC=now(),pid=os.getpid(),
                        completed_members=total_before+saved,total_members=48000,failures_this_run=failures,
                        workers=workers,elapsed_seconds=time.monotonic()-started,stopping=stopped[0],
                        completed_ensembles={f'{v}_Rec{l}':int(h['ensemble_complete'][:].sum()) for (v,l),h in handles.items()})
                    write(folder/'STATUS.json',status)
            print(now(),dataset,'STOP',saved,'new completions;',failures,'failures',flush=True)
        finally:
            for h in handles.values():
                h.close()


def start(dataset,workers):
    protocol()
    folder = OUT/dataset; folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    log = folder/'run.log'
    with log.open('ab',buffering=0) as output:
        process = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'work','--dataset',dataset,
            '--workers',str(workers)],stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    write(folder/'LAUNCH.json',dict(pid=process.pid,host=os.uname().nodename,UTC=now(),log=str(log),workers=workers))
    print(dataset,'started coordinator',process.pid,'log',log,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','preflight','start','work','status'])
    parser.add_argument('--dataset',choices=['D1','D2'])
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--maximum',type=int)
    a = parser.parse_args()
    if a.action == 'prepare':
        prepare()
    elif a.action == 'preflight':
        preflight()
    elif a.action in ('start','work'):
        assert a.dataset and 1<=a.workers<=47   # up to one 48-core Elysium node
        if a.action == 'start':
            start(a.dataset,a.workers)
        else:
            work(a.dataset,a.workers,a.maximum)
    else:
        for dataset in ('D1','D2'):
            path = OUT/dataset/'STATUS.json'
            print(json.dumps(read(path)) if path.exists() else dataset+' not started')


if __name__ == '__main__':
    main()
