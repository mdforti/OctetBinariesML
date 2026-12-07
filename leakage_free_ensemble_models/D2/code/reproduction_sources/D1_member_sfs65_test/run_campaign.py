"""Distributed D1: one member SFS65, fixed-feature KRR CV, validation-learned weights.

All1350 fixed-level/split tasks are mandatory. Existing65-row SFS checkpoints may
be referenced after exact data/config/hash checks; existing KRR fits are not reused.
The internal tuning CV is conditional on a feature list selected using all65 rows.
Only member-held-out validation and outer tests are isolated from that selection.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
REPO = Path('/home/users/kumarrn7/2025_octetbinaryiesml')
OLD = Path('/home/storage/kumarrn7/octet_binaries_ml/d1_nine_fixed_levels_150_20261030')
SOURCE = REPO / 'D1_ensemble_weighting_test'
sys.path.insert(0, str(SOURCE))
import stacking
import joblib
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold, ShuffleSplit
from threadpoolctl import threadpool_limits
from nested_krr import load_dataset, feature_names_for_level, original_parameter_grid, make_predictor, calculate_metrics
from reviewer_protocol import OrderConfig, fingerprint, descriptor_hash
from compact_artifacts import artifact_bytes
from algebraic_sfs import select_features
from validation_weight_shrinkage import learn_weights
from predict_level_trial import load_reference_ensemble
from predict_ensemble import predict_ensemble

HOSTS = ('ancona','marauder')
LEVELS = tuple(range(9))
METRICS = ('MAE','RMSE','R2','MaxAE')
PACKAGES = ('numpy','pandas','scikit-learn','mlxtend','scipy','joblib')
METHOD = 'member_SFS65_fixed_features_then_KRR_CV_validation_learned_weights'
STOP = False

def now():
    return datetime.now(timezone.utc).isoformat()

def host():
    name = os.uname().nodename.split('.')[0]
    if name not in HOSTS:
        raise RuntimeError('Host not authorized: '+name)
    return name

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def logical_sha(path):
    return hashlib.sha256(artifact_bytes(Path(path))).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{host()}.{os.getpid()}')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)

def bytes_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name+f'.tmp.{host()}.{os.getpid()}')
    temporary.write_bytes(data)
    temporary.replace(path)

@contextmanager
def locked(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
            return
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def sources():
    names = [Path(__file__).resolve(),
        SOURCE/'algebraic_sfs.py',SOURCE/'fast_sfs.py',SOURCE/'validation_weight_shrinkage.py',
        SOURCE/'validation_only.py',SOURCE/'predict_level_trial.py',
        REPO/'Notebooks/nested_cv/nested_krr.py',
        REPO/'D1_best_model_test/predict_ensemble.py',
        REPO/'data/all_atomic_features.csv',REPO/'data/Diff_&_ratio_rec_coeff_wo.csv']
    for level in LEVELS:
        token = 'none' if level==0 else f'ab{level}'
        names.append(REPO/f'KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble/SFS_RecCoeff_{token}.ipynb')
    return {str(p):sha(p) for p in names}

def verify_runtime(out):
    manifest = read(out/'run_manifest.json')
    protocol = manifest['protocol']
    assert sources()==protocol['source_sha256'], 'Scientific source or data changed'
    assert {p:importlib.metadata.version(p) for p in PACKAGES}==protocol['versions']
    assert protocol['allowed_hosts']==list(HOSTS)
    assert protocol['feature_levels']==list(LEVELS) and protocol['outer_splits_per_level']==150
    return manifest

def cache_member(level, number, member):
    if level==2:
        base = SOURCE/'runs/rec2_member_specific_full150_20261030'
    elif level==4:
        base = SOURCE/'runs/rec4_validation_only_150_20261028'
    else:
        base = OLD/f'level_{level:02d}'
    return base/f'split_{number:03d}'/f'member_{member:02d}'

def check_selection(selection, X, y, config):
    assert len(X)==65 and X.index.equals(y.index)
    assert selection['fit_compounds']==X.index.tolist()
    assert selection['candidate_features']==X.columns.tolist()
    from dataclasses import asdict
    assert selection['config']==asdict(config)
    names = selection['features']
    assert names and len(names)==len(set(names)) and set(names)<=set(X.columns)
    criterion = selection['criterion']
    assert criterion['forward'] and criterion['floating'] and criterion['repeats']==1
    assert criterion['kernel_grid']==[{'kernel':'poly','alpha':1.,'gamma':None,'degree':3,'coef0':1.}]
    assert np.isfinite(selection['sfs_cv_mse'])
    for fold,(a,b) in zip(selection['sfs_folds'],KFold(10,shuffle=True,random_state=42).split(X)):
        assert fold['fit_compounds']==X.iloc[a].index.tolist()
        assert fold['validation_compounds']==X.iloc[b].index.tolist()
    assert len(selection['sfs_folds'])==10
    path = selection['best_subset_at_each_size']
    assert [r['n_features'] for r in path]==list(range(1,len(X.columns)+1))
    assert names==path[int(np.argmin([r['cv_mse'] for r in path]))]['features']
    return names

def selection65(folder, X, y, config, level, number, member):
    """No calibration targets or outer data can enter this API."""
    reference = folder/'SELECTION_REFERENCE.json'
    if reference.exists():
        ref = read(reference)
        assert ref['training_data_sha256']==fingerprint(X,y)
        selected_path = Path(ref['selection_path'])
        assert logical_sha(selected_path)==ref['selection_logical_sha256']
        selection = json.loads(artifact_bytes(selected_path))['selection']
    else:
        old = cache_member(level,number,member)
        marker = old/'fit_complete.json'
        if marker.exists():
            cached = read(marker)
            signature = cached['signature']
            assert signature['training_data_sha256']==fingerprint(X,y)
            assert signature['level']==level and signature['member']==member
            selected_path = old/'final_selection.json'
            assert logical_sha(selected_path)==cached['artifact_sha256']['final_selection.json']
            selection = json.loads(artifact_bytes(selected_path))['selection']
            ref = {'kind':'existing_exact_same_65_row_SFS','selection_path':str(selected_path),
                'cache_completion_marker':str(marker),'cache_completion_marker_sha256':sha(marker),
                'new_SFS_searches_for_this_member':0}
        else:
            selection = select_features(X,y,config)
            selected_path = folder/'selection_65.json'
            payload = json.dumps({'selection':selection},allow_nan=False).encode()
            bytes_atomic(Path(str(selected_path)+'.gz'),gzip.compress(payload,compresslevel=6,mtime=0))
            ref = {'kind':'new_one_time_65_row_SFS','selection_path':str(selected_path),
                'new_SFS_searches_for_this_member':1}
        ref.update(training_data_sha256=fingerprint(X,y),selection_logical_sha256=logical_sha(selected_path))
        check_selection(selection,X,y,config)
        write(reference,ref)
    check_selection(selection,X,y,config)
    if ref['kind']=='existing_exact_same_65_row_SFS':
        assert sha(Path(ref['cache_completion_marker']))==ref['cache_completion_marker_sha256']
    return selection,ref

def member_fit(folder, X, y, validation_X, level, number, member, signature):
    """Exactly one SFS65, then fixed-feature parameter CV and final KRR fit."""
    folder.mkdir(parents=True,exist_ok=True)
    expected = {'protocol_sha256':signature,'training_data_sha256':fingerprint(X,y),
        'validation_descriptors_sha256':descriptor_hash(validation_X),
        'level':level,'outer_split':number,'member':member}
    marker = folder/'fit_complete.json'
    if marker.exists():
        record = read(marker)
        assert record['signature']==expected
        for name,checksum in record['artifact_sha256'].items():
            assert sha(folder/name)==checksum
        audit = read(folder/'training_audit.json')
        reference = read(folder/'SELECTION_REFERENCE.json')
        assert logical_sha(Path(reference['selection_path']))==reference['selection_logical_sha256']
        model = joblib.load(folder/'model.joblib')
        return model,audit
    started = time.perf_counter()
    config = OrderConfig(recursion_order=level,selection_jobs=1)
    selected,ref = selection65(folder,X,y,config,level,number,member)
    names = selected['features']
    points = original_parameter_grid('D1')[level]
    arrays = X.loc[:,names].to_numpy()
    targets = y.to_numpy()
    scores = np.empty((10,len(points)))
    splits = list(ShuffleSplit(10,test_size=.2,random_state=42).split(X))
    folds = []
    with threadpool_limits(1):
        for k,(a,b) in enumerate(splits):
            assert len(a)==52 and len(b)==13
            for j,params in enumerate(points):
                candidate = KernelRidge(**params).fit(arrays[a],targets[a])
                scores[k,j] = np.mean((candidate.predict(arrays[b])-targets[b])**2)
            folds.append({'fold':k,'fit_compounds':X.iloc[a].index.tolist(),
                'validation_compounds':X.iloc[b].index.tolist()})
        assert np.isfinite(scores).all()
        mean = scores.mean(axis=0)
        best = int(np.argmin(mean))
        model = make_predictor(points[best],scale=False).fit(X.loc[:,names],y)
    assert not set(validation_X.index)&set(selected['fit_compounds'])
    audit = {'member':member,'outer_split':number,'level':level,
        'fit_compounds':X.index.tolist(),'member_validation_compounds':validation_X.index.tolist(),
        'features':names,'SFS_fit_compounds':selected['fit_compounds'],'SFS_fit_rows':65,
        'SFS_feature_lists_per_member':1,'SFS_before_parameter_tuning':True,
        'features_held_fixed_for_all_tuning_folds_and_candidates':True,
        'SFS_refitted_inside_parameter_CV':False,'selection_reference':ref,
        'best_params':points[best],'best_candidate_index':best,'inner_cv_mse':float(mean[best]),
        'candidate_mean_CV_MSE':mean.tolist(),'candidate_fold_CV_MSE':scores.tolist(),
        'tuning_folds':folds,'internal_CV_is_conditional_on_65_row_feature_selection':True,
        'internal_CV_is_not_independent_accuracy':True,'member_validation_targets_passed_to_fitter':False,
        'outer_test_passed_to_fitter':False,'host':host(),'completed_utc':now(),
        'elapsed_seconds':time.perf_counter()-started}
    tmp = folder/f'model.joblib.tmp.{os.getpid()}'
    joblib.dump(model,tmp,compress=3)
    tmp.replace(folder/'model.joblib')
    write(folder/'training_audit.json',audit)
    write(marker,{'signature':expected,'artifact_sha256':{name:sha(folder/name) for name in
        ['model.joblib','training_audit.json','SELECTION_REFERENCE.json']}})
    return model,audit

def independent_weights(P,y):
    mask = np.isfinite(P)
    assert (mask.sum(axis=0)==8).all()
    risks = np.array([np.mean((P[mask[:,j],j]-y[mask[:,j]])**2) for j in range(20)])
    inverse = 1/(risks+1e-6)
    inverse /= inverse.sum()
    uniform = []
    weighted = []
    truth = []
    for i in np.flatnonzero(mask.any(axis=1)):
        members = np.flatnonzero(mask[i])
        risks_other = []
        for j in members:
            others = np.flatnonzero(mask[:,j])
            others = others[others!=i]
            risks_other.append(np.mean((P[others,j]-y[others])**2))
        raw = 1/(np.asarray(risks_other)+1e-6)
        uniform.append(P[i,members].mean())
        weighted.append(P[i,members]@raw/raw.sum())
        truth.append(y[i])
    uniform,weighted,truth = map(np.asarray,(uniform,weighted,truth))
    delta = weighted-uniform
    trust = float(np.clip(delta@(truth-uniform)/(delta@delta),0,1)) if delta@delta>0 else 0.
    return (1-trust)/20+trust*inverse,trust

def freeze(folder,X,y,members,audits,signature,level):
    """Weights receive member-held-out predictions only; no outer-test arguments."""
    P = np.full((73,20),np.nan)
    rows = []
    for j,(a,b) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(X)):
        model,names = members[j]
        audit = audits[j]
        assert audit['fit_compounds']==X.iloc[a].index.tolist()
        assert audit['member_validation_compounds']==X.iloc[b].index.tolist()
        assert audit['SFS_fit_compounds']==audit['fit_compounds']
        assert audit['SFS_feature_lists_per_member']==1 and audit['features_held_fixed_for_all_tuning_folds_and_candidates']
        np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,X.iloc[a].loc[:,names])
        assert model.named_steps['scale']=='passthrough'
        points = original_parameter_grid('D1')[level]
        cv = np.asarray(audit['candidate_fold_CV_MSE'])
        np.testing.assert_allclose(cv.mean(axis=0),audit['candidate_mean_CV_MSE'],rtol=1e-12,atol=1e-12)
        assert audit['best_params']==points[int(np.argmin(cv.mean(axis=0)))]
        assert model.named_steps['krr'].get_params()==KernelRidge(**audit['best_params']).get_params()
        P[b,j] = model.predict(X.iloc[b].loc[:,names])
        model_path = folder/f'member_{j:02d}/model.joblib'
        rows.append({'member':j,'features':names,'model_path':str(model_path),'model_sha256':sha(model_path)})
    weights,learning,_ = learn_weights(P,y)
    independent,trust = independent_weights(P,y.to_numpy())
    np.testing.assert_allclose(weights,independent,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(trust,learning['inverse_weight_trust'],rtol=1e-11,atol=1e-12)
    assert learning['method']=='validation_learned_shrinkage_of_individual_inverse_MSE_weights'
    assert learning['fixed_70_30_error_mix_used'] is False
    for row,w in zip(rows,weights):
        row['weight'] = float(w)
    frozen = folder/'ENSEMBLE_FROZEN.json'
    record = {'kind':'original_KRR_feature_level_trial','method':METHOD,'dataset':'D1','recursion_order':level,
        'training_compounds':X.index.tolist(),'members':rows,'weight_learning':learning,
        'protocol_sha256':signature,'frozen_utc':now(),'heldout_targets_used_in_learning':False,
        'outer_test_used_in_learning':False,'member_SFS_scope':'65 fitting compounds,once before fixed-feature KRR CV',
        'member_validation_targets_used_for_weights_only':True}
    if frozen.exists():
        existing = read(frozen)
        for key in ['members','training_compounds','weight_learning','protocol_sha256']:
            assert existing[key]==record[key]
    else:
        write(frozen,record)
    pd.DataFrame(P,index=X.index,columns=[f'member_{j:02d}' for j in range(20)]).to_csv(
        folder/'MEMBER_VALIDATION_predictions.csv',index_label='compound')
    return weights,learning,frozen

def evaluate_frozen(folder,frozen,train_X,train_y,test_X,test_y,members,weights):
    """Outer features/targets enter only after the complete model is frozen."""
    checksum = sha(frozen)
    assert len(train_X)==73 and len(test_X)==9
    assert not set(train_X.index)&set(test_X.index)
    record = read(frozen)
    assert record['training_compounds']==train_X.index.tolist()
    loaded = load_reference_ensemble(frozen)
    outputs = {}
    for partition,X,y in [('Train',train_X,train_y),('Test',test_X,test_y)]:
        prediction,components = predict_ensemble(loaded,X)
        raw = np.column_stack([model.predict(X.loc[:,names]) for model,names in members])
        direct = raw@weights
        np.testing.assert_allclose(components.to_numpy(),raw,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(prediction.predicted_energy_diff_eV,direct,rtol=1e-11,atol=1e-12)
        metrics = calculate_metrics(y,direct)
        assert metrics['status']=='ok' and all(np.isfinite(metrics[k]) for k in METRICS)
        frame = pd.DataFrame({'reference_eV':y,'prediction_eV':direct},index=X.index)
        frame['absolute_error_eV'] = abs(frame.prediction_eV-frame.reference_eV)
        frame.to_csv(folder/f'{partition}_predictions.csv',index_label='compound')
        if partition=='Test':
            components.to_csv(folder/'Test_member_predictions.csv',index_label='compound')
        outputs[partition.lower()+'_metrics'] = metrics
    assert sha(frozen)==checksum
    return outputs,checksum

def completed_path(out,index):
    number,level = divmod(index,9)
    return out/'completed'/f'level_{level:02d}_split_{number:03d}.json'

def run_task(out,index,signature,Xfull,yfull):
    number,level = divmod(index,9)
    folder = out/f'level_{level:02d}'/f'split_{number:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    done = completed_path(out,index)
    if done.exists():
        result = read(done)
        assert result['protocol_sha256']==signature
        return result
    X = Xfull.loc[:,feature_names_for_level(Xfull.columns,level)]
    train,test = list(ShuffleSplit(150,test_size=.1,random_state=42).split(X))[number]
    Xt,yt = X.iloc[train],yfull.iloc[train]
    assert Xt.shape==(73,24+12*level)
    members = []
    audits = []
    for j,(a,b) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(Xt)):
        write(out/'worker_status'/f'{host()}_{os.getpid()}.json',{
            'host':host(),'pid':os.getpid(),'level':level,'split':number,'member':j,
            'stage':'SFS65_then_fixed_features_KRR_tuning','updated_utc':now()})
        model,audit = member_fit(folder/f'member_{j:02d}',Xt.iloc[a],yt.iloc[a],Xt.iloc[b],level,number,j,signature)
        members.append((model,audit['features']))
        audits.append(audit)
    weights,learning,frozen = freeze(folder,Xt,yt,members,audits,signature,level)
    outputs,frozen_sha = evaluate_frozen(folder,frozen,Xt,yt,X.iloc[test],yfull.iloc[test],members,weights)
    verification = {'passed':True,'protocol_sha256':signature,'members_verified':20,
        'all_SFS_fit_sets_are_exact_member_65_rows':True,
        'one_fixed_feature_list_per_member_reused_for_all_10_tuning_splits':True,
        'original_level_specific_grid_and_CV_mean_argmin_verified':True,
        'native_model_parameters_and_65_row_fit_matrices_verified':True,
        'all8_member_validation_rows_excluded_from_SFS_tuning_fit':True,
        'weights_independently_recomputed_from_member_validation':True,'fixed70_30_used':False,
        'saved_native_ensemble_reloaded_and_train_test_predictions_verified':True,
        'outer9_test_excluded_until_after_freeze':True,'frozen_manifest_sha256':frozen_sha,
        'verified_utc':now(),'host':host()}
    write(folder/'VERIFICATION.json',verification)
    result = {'level':level,'split':number,'feature_set':'AtomF' if level==0 else f'AtomF+Rec{level}',
        'method':METHOD,'protocol_sha256':signature,'host':host(),'completed_utc':now(),
        **outputs,'new_SFS_searches':sum(a['selection_reference']['new_SFS_searches_for_this_member'] for a in audits),
        'reused_SFS65_selections':sum(a['selection_reference']['new_SFS_searches_for_this_member']==0 for a in audits),
        'verification_sha256':sha(folder/'VERIFICATION.json'),'frozen_manifest_sha256':frozen_sha,
        'train_prediction_sha256':sha(folder/'Train_predictions.csv'),
        'test_prediction_sha256':sha(folder/'Test_predictions.csv')}
    write(folder/'RESULT.json',result)
    write(done,result)
    return result

def initialize(out):
    assert host()=='ancona'
    out.mkdir(parents=True,exist_ok=True)
    for name in ['completed','task_locks','worker_status','errors','host_status','source_snapshot']:
        (out/name).mkdir(exist_ok=True)
    X,y,data = load_dataset(REPO,'D1')
    assert len(X)==82 and not data['excluded_compounds']
    grids = original_parameter_grid('D1')
    prior = read(OLD/'run_manifest.json')
    proof = read(OLD/'ORIGINAL_NOTEBOOK_GRIDS_VERIFIED.json')
    assert proof['passed']
    parts = []
    for (a,b),old in zip(ShuffleSplit(150,test_size=.1,random_state=42).split(X),prior['protocol']['partitions']):
        assert old['training_compounds']==X.iloc[a].index.tolist()
        assert old['test_compounds']==X.iloc[b].index.tolist()
        parts.append(old)
    for level in LEVELS:
        assert grids[level]==prior['protocol']['candidate_grids'][str(level)]
        assert len(feature_names_for_level(X.columns,level))==24+12*level
    protocol = {'name':METHOD,'dataset':'D1','n_compounds':82,'feature_levels':list(LEVELS),
        'outer_splits_per_level':150,'members_per_split':20,'expected_outer_ensembles':1350,
        'expected_native_KRR_members':27000,'expected_member_SFS65_feature_lists':27000,
        'candidate_grids':grids,'partitions':parts,'full_data_sha256':fingerprint(X,y),
        'allowed_hosts':list(HOSTS),'source_sha256':sources(),
        'versions':{p:importlib.metadata.version(p) for p in PACKAGES},
        'selection':'One default-polynomial ten-fold floating SFS on each65-row fitting set, BEFORE KRR parameter tuning. Fixed selected features reused in all10 original52/13 tuning splits and final65-row fit.',
        'SFS_fit_rows':65,'SFS_folds':10,'SFS_count_per_member':1,
        'SFS_refitted_inside_KRR_parameter_CV':False,
        'member_validation_rows':8,'outer_test_rows':9,
        'weighting':'Unchanged validation-learned shrinkage of20 individual inverse-member-validation-MSE weights toward uniform. No fixed70/30.',
        'original_grids_notebook_proof_sha256':sha(OLD/'ORIGINAL_NOTEBOOK_GRIDS_VERIFIED.json'),
        'cache_policy':'Reuse only an existing final65-row SFS with identical X,y,candidate order,settings and completed-source logical hash. All new KRR tuning and fitting follow this frozen protocol.',
        'interpretation':'Outer-test and member-validation isolation. Internal parameter-CV scores are conditional on65-row supervised selection; they are tuning criteria,not independent accuracy estimates.',
        'scope':'All nine fixed-level comparisons,all150 splits,no early stopping,no test-driven settings/order/weight choice. Retain all adverse errors and negative-R2 splits.'}
    protocol = json.loads(json.dumps(protocol))
    signature = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    path = out/'run_manifest.json'
    if path.exists():
        previous = read(path)
        assert previous['protocol']==protocol and previous['protocol_sha256']==signature
        return previous
    record = {'protocol':protocol,'protocol_sha256':signature,'status':'prepared','created_utc':now()}
    write(path,record)
    write(out/'queue.json',{'next_index':0})
    bytes_atomic(out/'source_snapshot/run_campaign.py',Path(__file__).read_bytes())
    text = '\n'.join([
        'D1 MEMBER SFS65 THEN FIXED-FEATURE KRR CV — 2026-11-01','',
        'Authorized: all9 levels(AtomF,Rec1..Rec8),all150 original splits,20 members each.',
        'Hosts:Ancona,Marauder only. All bulk outputs in persistent storage.',
        '82 ->73 outer training +9 untouched outer test.',
        'Each member:73 ->65 fitting +8 unused member-validation compounds.',
        'SFS ONCE on65(default polynomial KRR,tenfold shuffled CV,floating forward,best feature count).',
        'Keep its selected feature list fixed for all original10 KRR tuning splits(52/13).',
        'Choose original-grid parameters by mean CV-MSE,then fit final KRR on65.',
        'After20 members,learn existing validation-only individual weights from their8-row holdouts.',
        'Freeze ensemble before accessing the9 outer-test compounds.',
        'No70/30,no new parameter settings,no scaling,no changes to earlier models.',
        'Existing same65-row SFS caches may be referenced after exact hash/data/config checks.',
        'Internal tuning CV is conditional on the65-row selection;report outer-test accuracy.',
        'All1350 ensembles mandatory. Retain all compounds,errors and negative-R2 splits.',
        'No recursion-order selection or claim of an independently validated winning order.',''])
    (out/'PROTOCOL.txt').write_text(text)
    return record

def preflight(out):
    manifest = verify_runtime(out)
    signature = manifest['protocol_sha256']
    X,y,_ = load_dataset(REPO,'D1')
    a,b = next(ShuffleSplit(150,test_size=.1,random_state=42).split(X))
    fit,held = next(ShuffleSplit(20,test_size=.1,random_state=42).split(X.iloc[a]))
    records = []
    for level in [0,4,8]:
        cols = feature_names_for_level(X.columns,level)
        train = X.iloc[a].loc[:,cols]
        train_y = y.iloc[a]
        folder = out/f'level_{level:02d}/split_000/member_00'
        model,audit = member_fit(folder,train.iloc[fit],train_y.iloc[fit],train.iloc[held],level,0,0,signature)
        names = audit['features']
        points = original_parameter_grid('D1')[level]
        grid = [{k:[v] for k,v in p.items()} for p in points]
        split = list(ShuffleSplit(10,test_size=.2,random_state=42).split(fit))
        with threadpool_limits(1):
            reference = GridSearchCV(KernelRidge(),grid,scoring='neg_mean_squared_error',cv=split,error_score='raise').fit(
                train.iloc[fit].loc[:,names].to_numpy(),train_y.iloc[fit].to_numpy())
        np.testing.assert_allclose(-reference.cv_results_['mean_test_score'],audit['candidate_mean_CV_MSE'],rtol=1e-9,atol=1e-11)
        assert reference.best_params_==audit['best_params']
        np.testing.assert_allclose(model.named_steps['krr'].dual_coef_,reference.best_estimator_.dual_coef_,rtol=1e-10,atol=1e-10)
        # Descriptor-only predictions are unchanged when hypothetical heldout
        # labels change: labels are absent from the member-fitting API entirely.
        assert not set(X.iloc[b].index)&set(audit['SFS_fit_compounds'])
        assert not set(train.iloc[held].index)&set(audit['SFS_fit_compounds'])
        records.append({'level':level,'native_GridSearchCV_all_candidate_scores_match':True,
            'native_GridSearchCV_best_parameters_and_refit_coefficients_match':True,
            'SFS_fit_rows':65,'one_fixed_feature_list_for_all_tuning_folds':True,
            'SFS_source':audit['selection_reference']['kind'],
            'member_wall_seconds':audit['elapsed_seconds']})
        print('PREFLIGHT_MEMBER_PASSED',json.dumps(records[-1]),flush=True)
    # First complete ensemble is a production task,retained and not refitted.
    with locked(out/'task_locks/task_0000.lock'):
        result = run_task(out,0,signature,X,y)
    directory = out/'level_00/split_000'
    csv_path = directory/'PREFLIGHT_descriptors_only.csv'
    X.iloc[b].to_csv(csv_path,index_label='compound')
    output = directory/'PREFLIGHT_fresh_predictions.csv'
    if not output.exists():
        subprocess.run([sys.executable,'-B',str(SOURCE/'predict_level_trial.py'),
            '--model',str(directory/'ENSEMBLE_FROZEN.json'),'--input',str(csv_path),'--output',str(output)],check=True)
    fresh = pd.read_csv(output,index_col=0)
    stored = pd.read_csv(directory/'Test_predictions.csv',index_col=0)
    np.testing.assert_allclose(fresh.predicted_energy_diff_eV,stored.prediction_eV,rtol=1e-11,atol=1e-12)
    record = {'passed':True,'verified_utc':now(),'host':host(),'protocol_sha256':signature,
        'member_checks':records,'first_full_twenty_member_ensemble_and_weights_verified':True,
        'fresh_process_descriptor_only_inference_matches':True,'completed_production_task_reused':0}
    write(out/'PREFLIGHT_PASSED.json',record)
    print('FULL PREFLIGHT PASSED',flush=True)

def claim_index(out):
    with locked(out/'queue.lock'):
        queue = read(out/'queue.json')
        index = queue['next_index']
        if index<1350:
            write(out/'queue.json',{'next_index':index+1})
            return index
    return None

def signal_stop(signum,frame):
    global STOP
    STOP = True

def worker_loop(out,slot):
    out = Path(out)
    host()
    signal.signal(signal.SIGTERM,signal_stop)
    signal.signal(signal.SIGINT,signal_stop)
    manifest = verify_runtime(out)
    signature = manifest['protocol_sha256']
    X,y,_ = load_dataset(REPO,'D1')
    assert fingerprint(X,y)==manifest['protocol']['full_data_sha256']
    errors = 0
    done_count = 0
    with threadpool_limits(1):
        while not STOP and not (out/'STOP_REQUESTED.json').exists():
            index = claim_index(out)
            if index is None:
                # Resume/orphan recovery:task locks are automatically released
                # by the OS on exit. No completed task can be claimed again.
                candidates = (i for i in range(1350) if not completed_path(out,i).exists())
            else:
                candidates = [index]
            obtained = False
            for index in candidates:
                if completed_path(out,index).exists():
                    continue
                with locked(out/'task_locks'/f'task_{index:04d}.lock',blocking=False) as guard:
                    if guard is None or completed_path(out,index).exists():
                        continue
                    obtained = True
                    try:
                        run_task(out,index,signature,X,y)
                        done_count += 1
                        print('TASK_DONE',host(),os.getpid(),index,flush=True)
                    except Exception:
                        errors += 1
                        write(out/'errors'/f'{host()}_{os.getpid()}_task_{index:04d}_{time.time_ns()}.json',{
                            'host':host(),'pid':os.getpid(),'task':index,'utc':now(),'traceback':traceback.format_exc()})
                        traceback.print_exc()
                        if errors>=3:
                            raise
                break
            if index is None or not obtained:
                if not obtained and read(out/'queue.json')['next_index']>=1350:
                    break
    write(out/'worker_status'/f'{host()}_{os.getpid()}.json',{
        'host':host(),'pid':os.getpid(),'stage':'exited','completed_tasks_this_worker':done_count,
        'errors':errors,'updated_utc':now()})

def summarize(out):
    with locked(out/'summary.lock',blocking=False) as guard:
        if guard is None:
            return None
        records = [read(p) for p in sorted((out/'completed').glob('*.json'))]
        counts = Counter(r['level'] for r in records)
        complete = len(records)==1350 and all(counts[l]==150 for l in LEVELS)
        progress = {'status':'complete' if complete else 'running','updated_utc':now(),
            'expected_feature_levels':9,'expected_outer_splits_per_level':150,
            'completed_ensembles':len(records),'expected_ensembles':1350,
            'completed_KRR_members':20*len(records),'expected_KRR_members':27000,
            'levels':{str(l):{'completed_splits':counts[l],'expected_splits':150,
                'status':'complete' if counts[l]==150 else 'running'} for l in LEVELS},
            'completed_tasks_by_host':dict(Counter(r['host'] for r in records)),
            'SFS65_selections_reused_in_completed_tasks':sum(r['reused_SFS65_selections'] for r in records),
            'new_SFS65_searches_in_completed_tasks':sum(r['new_SFS_searches'] for r in records),
            'error_records':len(list((out/'errors').glob('*.json')))}
        write(out/'progress.json',progress)
        rows = []
        per_split = []
        for l in LEVELS:
            rr = [r for r in records if r['level']==l]
            for partition in ['train','test']:
                for r in rr:
                    per_split.append({'level':l,'split':r['split'],'partition':partition,**r[partition+'_metrics']})
                if len(rr)!=150:
                    continue
                row = {'level':l,'feature_set':'AtomF' if l==0 else f'AtomF+Rec{l}',
                    'partition':partition,'protocol':METHOD,'outer_splits':150}
                for key in METRICS:
                    values = np.array([r[partition+'_metrics'][key] for r in rr])
                    assert np.isfinite(values).all()
                    row[key+'_mean'] = float(values.mean())
                    row[key+'_std'] = float(values.std(ddof=0))
                row.update(maximum_split_MAE=max(r[partition+'_metrics']['MAE'] for r in rr),
                    maximum_split_RMSE=max(r[partition+'_metrics']['RMSE'] for r in rr),
                    maximum_individual_error=max(r[partition+'_metrics']['MaxAE'] for r in rr),
                    negative_R2_splits=sum(r[partition+'_metrics']['R2']<0 for r in rr))
                rows.append(row)
        pd.DataFrame(per_split).to_csv(out/'per_split_metrics.csv',index=False)
        pd.DataFrame(rows).to_csv(out/'COMPLETED_LEVELS_ALL_METRICS.csv',index=False)
        if complete:
            signature = read(out/'run_manifest.json')['protocol_sha256']
            for record in records:
                assert record['protocol_sha256']==signature
                folder = out/f"level_{record['level']:02d}"/f"split_{record['split']:03d}"
                assert sha(folder/'VERIFICATION.json')==record['verification_sha256']
                assert sha(folder/'ENSEMBLE_FROZEN.json')==record['frozen_manifest_sha256']
                assert sha(folder/'Train_predictions.csv')==record['train_prediction_sha256']
                assert sha(folder/'Test_predictions.csv')==record['test_prediction_sha256']
            manifest = read(out/'run_manifest.json')
            manifest.update(status='complete',finished_utc=now(),completed_outer_ensembles=1350,
                completed_native_KRR_members=27000,all_per_split_verifications_passed=True)
            write(out/'run_manifest.json',manifest)
            write(out/'ALL_1350_VERIFIED.json',{'passed':True,'verified_utc':now(),'protocol_sha256':signature,
                'ensembles':1350,'native_KRR_members':27000,'all150_splits_at_all9_levels':True,
                'all_predictions_and_model_manifests_match_verified_results':True,
                'all_compounds_and_negative_R2_splits_retained':True,'fixed70_30_used':False})
            comparison = []
            for level in LEVELS:
                token = 'rec_none' if level==0 else f'ab{level}'
                original = pd.read_csv(REPO/f'KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble/ensemble_cv_metrics_{token}.csv')
                for part in ['Train','Test']:
                    old = original.loc[original.Set==part].iloc[0]
                    new = next(r for r in rows if r['level']==level and r['partition']==part.lower())
                    original_row = {'level':level,'feature_set':new['feature_set'],'partition':part.lower(),
                        'protocol':'original_saved_global_SFS_70_30_REFERENCE','outer_splits':150}
                    for metric in ['MAE','RMSE','R2']:
                        for statistic in ['mean','std']:
                            original_row[metric+'_'+statistic] = float(old[metric+'_'+statistic])
                    original_row.update(maximum_split_MAE=float(old.Max_MAE),maximum_split_RMSE=float(old.Max_RMSE))
                    comparison.extend([original_row,new])
            pd.DataFrame(comparison).to_csv(out/'ORIGINAL_SAVED_VS_SFS65_ALL_NINE.csv',index=False)
            lines = ['D1 SFS65 fixed-feature tuning: all9 levels completed,all150 splits each.','',
                '27000 final KRR members,1350 frozen ensembles. All per-split verifications passed.',
                'Original grids,splits,20 members,ten-fold SFS and validation-learned weights retained.',
                'SFS once on65 before fixed-feature tuning. No SFS inside52/13 CV.',
                'Internal CV scores are tuning criteria conditional on the65-row selection.',
                'All adverse errors and negative-R2 splits retained. No outer-test-based order selection.','',
                pd.DataFrame(rows).to_string(index=False),'']
            (out/'RESULTS.txt').write_text('\n'.join(lines))
        return progress

def host_run(out,workers,nice):
    name = host()
    assert 1<=workers<=len(os.sched_getaffinity(0))
    if nice:
        os.nice(nice)
    with locked(out/'host_status'/f'{name}.lock',blocking=False) as guard:
        if guard is None:
            raise RuntimeError('A coordinator already runs on '+name)
        manifest = verify_runtime(out)
        assert read(out/'PREFLIGHT_PASSED.json')['passed']
        context = mp.get_context('spawn')
        processes = [context.Process(target=worker_loop,args=(str(out),j),name=f'sfs65-{j}') for j in range(workers)]
        for process in processes:
            process.start()
        manifest_path = out/'run_manifest.json'
        if name=='ancona':
            manifest.update(status='running',started_utc=now())
            write(manifest_path,manifest)
        while any(p.is_alive() for p in processes):
            write(out/'host_status'/f'{name}.json',{'host':name,'coordinator_pid':os.getpid(),
                'workers_requested':workers,'live_worker_pids':[p.pid for p in processes if p.is_alive()],
                'worker_exit_codes':{str(p.pid):p.exitcode for p in processes if not p.is_alive()},
                'nice':os.getpriority(os.PRIO_PROCESS,0),'updated_utc':now(),'status':'running'})
            if name=='ancona':
                summarize(out)
            time.sleep(15)
        for process in processes:
            process.join()
        codes = [p.exitcode for p in processes]
        write(out/'host_status'/f'{name}.json',{'host':name,'coordinator_pid':os.getpid(),
            'workers_requested':workers,'live_worker_pids':[],'worker_exit_codes':codes,
            'updated_utc':now(),'status':'workers_finished' if all(c==0 for c in codes) else 'worker_errors'})
        if any(c!=0 for c in codes):
            raise RuntimeError('Worker failure on '+name+':'+str(codes))
        if name=='ancona':
            while not (out/'ALL_1350_VERIFIED.json').exists() and not (out/'STOP_REQUESTED.json').exists():
                summarize(out)
                time.sleep(20)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--initialize',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--host-run',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--nice',type=int,default=5)
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.parent==Path('/home/storage/kumarrn7/octet_binaries_ml')
    assert out.name=='d1_member_sfs65_fixed_features_150_20261101'
    if args.initialize:
        initialize(out)
        print('INITIALIZED',out,flush=True)
    if args.preflight:
        preflight(out)
    if args.host_run:
        host_run(out,args.workers,args.nice)
    if args.summarize:
        print(json.dumps(summarize(out)),flush=True)

if __name__=='__main__':
    main()
