"""D1 Rec4: member-specific scaled SFS65 before scaled KRR tuning,all150 splits."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import argparse,gzip,hashlib,importlib.metadata,json,multiprocessing as mp,os,sys,time,traceback,statistics,math,subprocess
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/octet_scaled_sfs65_mpl')
REPO=Path('/home/users/kumarrn7/2025_octetbinaryiesml')
sys.path.insert(0,str(REPO/'D1_rec4_standardization_test'))
sys.path.insert(0,str(REPO/'D1_rec4_scaled_sfs65_test'))
import run_standardization150 as h
import scaled_member_sfs as fs
import joblib,numpy as np,pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import GridSearchCV,ShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
s=h.s
OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_rec4_scaled_sfs65_full150_20261103')
METHOD='scaled_member_SFS65_then_scaled_original21_KRR'
RAW=h.RAW21;AFTER=h.STD21;PAPER=h.PAPER
POINTS=s.ORIGINAL
MANIFEST=None
PRECASES=((0,0),(2,17))


def source_init():
    """Read-only original source setup with both explicitly allowed CPU hosts.

    The old parameter-study init restricts that old job to Ancona. Here its
    identical hash/version/data checks are retained under this new protocol's
    Ancona/Marauder host policy;no host identity or original source is altered.
    """
    assert s.b.host() in ('ancona','marauder')
    s.OUT=s.DEFAULT_OUT;s.MANIFEST=s.read(s.OUT/'run_manifest.json')
    assert s.sources()==s.MANIFEST['protocol']['source_sha256']
    assert s.MANIFEST['protocol']['versions']=={p:importlib.metadata.version(p) for p in s.b.PACKAGES}
    assert s.sha(s.OUT/'SOURCE_INDEX.json.gz')==s.MANIFEST['protocol']['source_index_sha256']
    s.INDEX=json.loads(gzip.decompress((s.OUT/'SOURCE_INDEX.json.gz').read_bytes()))
    A,s.Y,_=s.b.load_dataset(s.REPO,'D1')
    assert s.b.fingerprint(A,s.Y)==s.MANIFEST['protocol']['full_data_sha256']
    s.X=A.loc[:,s.b.feature_names_for_level(A.columns,4)]
    assert s.X.shape==(82,72) and np.isfinite(s.X.to_numpy()).all()


def sources():
    paths=[Path(__file__),Path(fs.__file__),Path(h.__file__),Path(s.__file__),Path(s.b.__file__),
        s.REPO/'Notebooks/nested_cv/nested_krr.py',s.b.SOURCE/'validation_weight_shrinkage.py',
        s.b.SOURCE/'predict_level_trial.py',s.REPO/'D1_best_model_test/predict_ensemble.py',
        s.REPO/'data/all_atomic_features.csv',s.REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',
        s.DEFAULT_OUT/'run_manifest.json',s.DEFAULT_OUT/'SOURCE_INDEX.json.gz',s.BASE/'run_manifest.json',
        s.BASE/'ALL_1350_VERIFIED.json',h.OUT/'RESULTS_READY.json',s.PAPER,s.PAPER_METRICS,
        Path(__file__).parent/'coordinate_campaign.py',Path(__file__).parent/'benchmark_scaled_sfs_case.py']
    paths += [OUT/f'preflight/selection_{n:03d}_{j:02d}.joblib' for n,j in PRECASES]
    return {str(p):s.sha(p) for p in paths}


def prepare():
    source_init()
    assert s.read(h.OUT/'RESULTS_READY.json')['passed']
    for n,j in PRECASES:
        saved=joblib.load(OUT/f'preflight/selection_{n:03d}_{j:02d}.joblib')
        _,fit,own,source,audit=s.context(n,j)
        assert saved['selector_source_sha256']==s.sha(Path(fs.__file__))
        assert saved['training_data_sha256']==s.b.fingerprint(s.X.loc[fit],s.Y.loc[fit])
        assert saved['full_native_comparison']['passed'] and saved['selection']['verification']['passed']
    protocol=dict(authorization='User:Let us try this.Full proposed member-specific scaled SFS65 workflow on all150 original Rec4 outer splits.',
        dataset='D1',level=4,compounds=82,outer_splits=150,members_per_split=20,outer_training=73,outer_test=9,member_fit=65,member_validation=8,
        partitions=s.MANIFEST['protocol']['partitions'],full_data_sha256=s.MANIFEST['protocol']['full_data_sha256'],original_grid=POINTS,
        feature_selection='One original10fold forward-floating best-size SFS on each member65.Default polynomial KRR(alpha1,gammaNone,degree3,coef0_1);median imputer+StandardScaler fitted separately on each58/59 SFS-training fold,then applied to6/7 validation rows.',
        tuning='Freeze that member selected feature list.Original21 KRR points,ten original52/13 ShuffleSplit folds,seed42;imputer/scaler fitted separately on each52 only.Recompute every scaled candidate loss;minimum mean MSE,original candidate order breaks ties.',
        final_fit='One complete native imputer+StandardScaler+chosen KRR pipeline fitted65 only.Target remains raw eV.Persist pipeline for direct prediction.',
        weighting='Exactly existing own8 validation-learned individual inverse-MSE/equal-weight shrinkage.No fixed70/30,no kernel quotas,intercept or added prediction layer.',
        execution='Cache fold-specific per-column preprocessing across SFS subsets;retain native Cholesky and mlxtend search.Every72-step best path is replayed through720 native pipeline CV predictions;full native-search fallback on disagreement.Preflight requires two complete native selector/path matches and all210 native original-grid fold scores per preflight member.',
        assessment='All3000 member checkpoints and150 complete weighted ensembles freeze before any new outer assessment.Complete all150 regardless of interim accuracy.Report all train/test paper metrics,SD,maxima and negativeR2;no automatic adoption.',
        boundary='Own8/outer9 excluded from all member SFS,preprocessing,tuning and final fits.ParameterCV remains conditional on SFS65.These previously exposed partitions are development evidence,not fresh independent method selection.',
        primary_SFS_searches=3000,preflight_primary_selections_reused=2,extra_native_full_SFS_reference_searches=2,
        initial_layout_debug_primary_searches=1,initial_layout_debug_native_reference_searches=1,
        allowed_hosts=['ancona','marauder'],workers_per_host=8,BLAS_threads=1,nice=15,load_limit_fraction=.75,minimum_available_RAM_GiB=4,
        versions={p:importlib.metadata.version(p) for p in s.b.PACKAGES},source_sha256=sources())
    digest=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (OUT/'run_manifest.json').exists():assert s.read(OUT/'run_manifest.json')['protocol']==protocol
    else:s.write(OUT/'run_manifest.json',dict(protocol=protocol,protocol_sha256=digest,status='prepared',created_utc=s.b.now()))
    for p in protocol['source_sha256']:
        if Path(p).suffix=='.py':s.atomic(OUT/'source_snapshot'/Path(p).name,Path(p).read_bytes())
    s.atomic(OUT/'PROTOCOL.txt',(json.dumps(protocol,indent=2)+'\n').encode())
    if not (OUT/'queue.json').exists():s.write(OUT/'queue.json',dict(next_member=0))
    print('PREPARED_SCALED_MEMBER_SFS65',digest,flush=True)


def init():
    global MANIFEST
    source_init();MANIFEST=s.read(OUT/'run_manifest.json')
    assert sources()==MANIFEST['protocol']['source_sha256']
    assert s.b.host() in MANIFEST['protocol']['allowed_hosts']
    assert MANIFEST['protocol']['versions']=={p:importlib.metadata.version(p) for p in s.b.PACKAGES}


def status(index,stage):
    s.write(OUT/f'worker_status/{s.b.host()}_{os.getpid()}.json',dict(index=index,split=index//20,member=index%20,stage=stage,utc=s.b.now()))


def marker_path(index):return OUT/f'completed/member_{index:04d}.json'
def checkpoint_path(index):return OUT/f'members/member_{index:04d}.joblib'


def context(index):
    n,j=divmod(index,20);part,fit,own,source,audit=s.context(n,j)
    assert len(fit)==65 and len(own)==8 and len(part['test_compounds'])==9
    assert set(fit).isdisjoint(own) and set(fit+own).isdisjoint(part['test_compounds'])
    signature=dict(protocol_sha256=MANIFEST['protocol_sha256'],index=index,fit_data_sha256=s.b.fingerprint(s.X.loc[fit],s.Y.loc[fit]),
        own_descriptors_sha256=s.b.descriptor_hash(s.X.loc[own]))
    return n,j,part,fit,own,signature


def parameter_scores(T,y):
    result=np.empty((10,21));statistics=[];groups={}
    for i,p in enumerate(POINTS):
        geometry={k:v for k,v in p.items() if k!='alpha'}
        groups.setdefault(json.dumps(geometry,sort_keys=True),[]).append(i)
    for fold,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        assert (len(a),len(c))==(52,13)
        prep=s.b.make_predictor(POINTS[0],scale=True)[:-1]
        A=prep.fit_transform(T.iloc[a],y.iloc[a]);B=prep.transform(T.iloc[c]);h.check_scaler(prep,T.iloc[a],52)
        for geometry,indices in groups.items():
            params=json.loads(geometry);kernel=params.pop('kernel')
            K=pairwise_kernels(A,metric=kernel,filter_params=True,**params);cross=pairwise_kernels(B,A,metric=kernel,filter_params=True,**params)
            for i in indices:
                dual=_solve_cholesky_kernel(K.copy(),y.iloc[a].to_numpy()[:,None],np.asarray([POINTS[i]['alpha']]),copy=False).ravel()
                result[fold,i]=float(np.mean((cross@dual-y.iloc[c].to_numpy())**2))
        scaler=prep.named_steps['scale']
        statistics.append(dict(fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist(),samples=52,
            mean=scaler.mean_.tolist(),var=scaler.var_.tolist(),scale=scaler.scale_.tolist()))
    assert np.isfinite(result).all()
    return result,statistics


def verify_selection(record,T,y):
    assert record['fit_compounds']==T.index.tolist() and record['candidate_features']==T.columns.tolist()
    assert record['config']==asdict(s.b.OrderConfig(recursion_order=4,selection_jobs=1))
    assert record['criterion']['kernel_grid']==[fs.DEFAULT_POINT] and record['criterion']['forward'] and record['criterion']['floating']
    assert record['verification']['passed'] and record['verification']['native_path_fold_predictions']==720
    assert len(record['best_subset_at_each_size'])==72
    assert record['features']==min(record['best_subset_at_each_size'],key=lambda v:v['cv_mse'])['features']
    np.testing.assert_allclose(record['sfs_cv_mse'],min(v['cv_mse'] for v in record['best_subset_at_each_size']),rtol=1e-8,atol=1e-10)
    assert len(record['verification']['steps'])==72
    for step,proof in zip(record['best_subset_at_each_size'],record['verification']['steps']):
        assert proof['n_features']==step['n_features'] and len(proof['native_fold_MSE'])==10
        np.testing.assert_allclose(np.mean(proof['native_fold_MSE']),step['cv_mse'],rtol=1e-8,atol=1e-10)
    for saved,(a,c) in zip(record['sfs_folds'],fs.folds_for(T)):
        assert saved==dict(fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist())
    if 'SFS_fold_preprocessing' not in record:
        record['SFS_fold_preprocessing']=fs.FoldScaledScore(T,y,s.b.make_predictor).statistics
    assert len(record['SFS_fold_preprocessing'])==10
    for saved,(a,c) in zip(record['SFS_fold_preprocessing'],fs.folds_for(T)):
        assert saved['fit_compounds']==T.iloc[a].index.tolist() and saved['validation_compounds']==T.iloc[c].index.tolist()
        values=T.to_numpy(dtype=float)
        prep=s.b.make_predictor(fs.DEFAULT_POINT,scale=True)[:-1].fit(values[a],y.iloc[a].to_numpy())
        assert int(prep.named_steps['scale'].n_samples_seen_)==len(a)
        np.testing.assert_array_equal(prep.named_steps['imputer'].transform(values[a]),values[a])
        for field,attribute in [('mean','mean_'),('var','var_'),('scale','scale_')]:np.testing.assert_array_equal(saved[field],getattr(prep.named_steps['scale'],attribute))


def verify_member(index,record):
    n,j,part,fit,own,signature=context(index)
    assert record['signature']==signature and record['fit_compounds']==fit and record['own_validation_compounds']==own
    X=s.X.loc[fit];y=s.Y.loc[fit];selection=record['selection'];verify_selection(selection,X,y)
    names=selection['features'];T=X.loc[:,names]
    scores=np.asarray(record['candidate_fold_MSE']);assert scores.shape==(10,21)
    best=int(np.argmin(scores.mean(axis=0)));assert best==record['best_point'] and record['params']==POINTS[best]
    assert len(record['tuning_preprocessing'])==10
    for k,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        saved=record['tuning_preprocessing'][k]
        assert saved['fit_compounds']==T.iloc[a].index.tolist() and saved['validation_compounds']==T.iloc[c].index.tolist()
        reference=s.b.make_predictor(record['params'],scale=True).fit(T.iloc[a],y.iloc[a]);h.check_scaler(reference,T.iloc[a],52)
        for field,attribute in [('mean','mean_'),('var','var_'),('scale','scale_')]:np.testing.assert_array_equal(saved[field],getattr(reference.named_steps['scale'],attribute))
        loss=float(np.mean((reference.predict(T.iloc[c])-y.iloc[c].to_numpy())**2))
        np.testing.assert_allclose(loss,scores[k,best],rtol=1e-9,atol=1e-10)
    model=record['model'];_,expected=h.check_scaler(model,T,65)
    assert model.named_steps['krr'].get_params()==KernelRidge(**record['params']).get_params()
    np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,expected)
    native=KernelRidge(**record['params']).fit(expected,y.to_numpy())
    np.testing.assert_allclose(native.dual_coef_,model.named_steps['krr'].dual_coef_,rtol=1e-8,atol=1e-9)
    own_values=model[:-1].transform(s.X.loc[own,names]);pred=model.predict(s.X.loc[own,names])
    np.testing.assert_allclose(pred,native.predict(own_values),rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(pred,record['own_prediction'],rtol=1e-11,atol=1e-12)
    return dict(passed=True,native_SFS_path_fold_checks=720,native_selected_HPO_fold_checks=10,
        SFS_scaler58_59_checks=10,HPO_scaler52_checks=10,final_scaler65_checks=1,final_native_KRR_rebuilt=True,
        own8_outer9_excluded_from_all_member_learning=True,utc=s.b.now())


def fit_member(index):
    if marker_path(index).exists():
        marker=s.read(marker_path(index));assert marker['protocol_sha256']==MANIFEST['protocol_sha256']
        assert marker['checkpoint_sha256']==s.sha(checkpoint_path(index));return index
    start=time.monotonic()
    try:
        n,j,part,fit,own,signature=context(index);X=s.X.loc[fit];y=s.Y.loc[fit]
        config=s.b.OrderConfig(recursion_order=4,selection_jobs=1)
        status(index,'scaled_SFS65')
        if (n,j) in PRECASES:
            saved=joblib.load(OUT/f'preflight/selection_{n:03d}_{j:02d}.joblib')
            assert saved['selector_source_sha256']==s.sha(Path(fs.__file__)) and saved['training_data_sha256']==s.b.fingerprint(X,y)
            selection=saved['selection'];origin='preflight_primary_selection_reused'
        else:selection=fs.select_features(X,y,config,s.b.make_predictor);origin='new_member65_scaled_selection'
        status(index,'scaled_original21_tuning52_13')
        names=selection['features'];T=X.loc[:,names];scores,folds=parameter_scores(T,y)
        best=int(np.argmin(scores.mean(axis=0)));params=POINTS[best]
        model=s.b.make_predictor(params,scale=True).fit(T,y)
        record=dict(signature=signature,fit_compounds=fit,own_validation_compounds=own,selection=selection,
            selection_origin=origin,candidate_fold_MSE=scores,tuning_preprocessing=folds,best_point=best,params=params,
            model=model,own_prediction=model.predict(s.X.loc[own,names]))
        status(index,'native_member_boundary_and_pipeline_audit')
        record['audit']=verify_member(index,record)
        s.dump(checkpoint_path(index),record)
        marker=dict(index=index,split=n,member=j,protocol_sha256=MANIFEST['protocol_sha256'],
            checkpoint_sha256=s.sha(checkpoint_path(index)),selected_features=len(names),kernel=params['kernel'],
            native_full_SFS_fallback=selection['execution']['native_full_search_fallback'],
            SFS_seconds=selection['execution']['primary_fast_execution']['seconds'],seconds=time.monotonic()-start,
            all_learning_boundaries_verified=True,host=s.b.host(),utc=s.b.now())
        s.write(marker_path(index),marker);status(index,'complete')
        return index
    except Exception:
        s.write(OUT/f'errors/member_{index:04d}_{time.time_ns()}.json',dict(index=index,host=s.b.host(),traceback=traceback.format_exc(),utc=s.b.now()))
        raise


def preflight():
    init();results=[]
    for n,j in PRECASES:
        index=n*20+j;fit_member(index);record=joblib.load(checkpoint_path(index))
        T=s.X.loc[record['fit_compounds'],record['selection']['features']];y=s.Y.loc[T.index]
        grid=[{'krr__'+k:[v] for k,v in point.items()} for point in POINTS]
        native=GridSearchCV(s.b.make_predictor(POINTS[0],scale=True),grid,cv=ShuffleSplit(10,test_size=.2,random_state=42),
            scoring='neg_mean_squared_error',error_score='raise',n_jobs=1).fit(T,y)
        scores=np.array([-native.cv_results_[f'split{k}_test_score'] for k in range(10)])
        np.testing.assert_allclose(scores,record['candidate_fold_MSE'],rtol=1e-9,atol=1e-10)
        assert native.best_index_==record['best_point']
        original=joblib.load(OUT/f'preflight/selection_{n:03d}_{j:02d}.joblib')
        results.append(dict(index=index,selected_features=len(record['selection']['features']),native_full_SFS=original['full_native_comparison'],
            native_HPO_candidate_fold_scores=210,maximum_HPO_difference=float(np.max(abs(scores-record['candidate_fold_MSE']))),
            member_audit=record['audit'],marker_sha256=s.sha(marker_path(index))))
    s.write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,cases=results,outer_targets_assessed=False,utc=s.b.now()))
    print('FULL_SCALED_SFS_AND_GRID_PREFLIGHT_PASSED',json.dumps(results),flush=True)


def capacity():
    cpus=len(os.sched_getaffinity(0));load=os.getloadavg()[0]
    info=dict(v.split(':',1) for v in Path('/proc/meminfo').read_text().splitlines());available=float(info['MemAvailable'].split()[0])/(1024**2)
    return dict(host=s.b.host(),cpus=cpus,load1=load,available_RAM_GiB=available,admit=load<.75*cpus and available>4)


def claim():
    with s.b.locked(OUT/'queue.lock'):
        queue=s.read(OUT/'queue.json');index=queue['next_member']
        while index<3000 and marker_path(index).exists():index+=1
        queue['next_member']=index+1 if index<3000 else index;s.write(OUT/'queue.json',queue)
        return index if index<3000 else None


def worker(workers):
    init();assert s.read(OUT/'PREFLIGHT_PASSED.json')['passed'] and 1<=workers<=8
    active={};exhausted=False;done=0;last=0
    with s.b.locked(OUT/f'{s.b.host()}_master.lock',blocking=False) as guard:
        assert guard is not None,'Host worker already running'
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
            while active or not exhausted:
                stop=(OUT/'STOP_REQUESTED.json').exists() or bool(list((OUT/'errors').glob('*.json'))) or bool(list(OUT.glob('FAILED_*.json')))
                if stop:exhausted=True
                cap=capacity()
                if not exhausted and cap['admit']:
                    while len(active)<workers:
                        index=claim()
                        if index is None:exhausted=True;break
                        active[pool.submit(fit_member,index)]=index
                if active:
                    finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result();active.pop(future);done+=1
                elif not exhausted:time.sleep(5)
                if time.monotonic()-last>20:
                    s.write(OUT/f'progress_{s.b.host()}.json',dict(host=s.b.host(),pid=os.getpid(),completed_this_host_session=done,
                        active_workers=len(active),queue_exhausted=exhausted,capacity=cap,utc=s.b.now()))
                    print('HOST_PROGRESS',s.b.host(),done,'active',len(active),flush=True);last=time.monotonic()
        s.write(OUT/f'HOST_FINISHED_{s.b.host()}.json',dict(completed_this_session=done,utc=s.b.now()))


def load_frozen(path):
    frozen=s.read(path);members=[]
    for item in frozen['members']:
        assert s.sha(item['checkpoint_path'])==item['checkpoint_sha256']
        record=joblib.load(item['checkpoint_path'])
        assert record['selection']['features']==item['features']
        members.append(dict(member=item['member'],features=item['features'],model=record['model'],weight=item['weight']))
    weights=np.asarray([v['weight'] for v in members]);assert len(members)==20 and (weights>=0).all() and np.isclose(weights.sum(),1)
    return dict(format_version=1,dataset='D1',recursion_order=4,training_compounds=frozen['training_compounds'],members=members,
        required_features=sorted(set().union(*(set(v['features']) for v in members))))


def freeze_split(n):
    folder=OUT/f'split_{n:03d}'
    if (folder/'FROZEN.json').exists():
        frozen=s.read(folder/'FROZEN.json');assert frozen['protocol_sha256']==MANIFEST['protocol_sha256']
        assert frozen['ensemble_sha256']==s.sha(folder/'ENSEMBLE_FROZEN.json');return n
    pool=MANIFEST['protocol']['partitions'][n]['training_compounds'];P=np.full((73,20),np.nan);members=[]
    for j in range(20):
        index=n*20+j;marker=s.read(marker_path(index))
        assert marker['protocol_sha256']==MANIFEST['protocol_sha256'] and marker['checkpoint_sha256']==s.sha(checkpoint_path(index))
        record=joblib.load(checkpoint_path(index));audit=verify_member(index,record);assert audit['passed']
        own=record['own_validation_compounds'];P[pd.Index(pool).get_indexer(own),j]=record['own_prediction']
        members.append(dict(member=j,features=record['selection']['features'],checkpoint_path=str(checkpoint_path(index)),
            checkpoint_sha256=marker['checkpoint_sha256']))
    weights,learning,_=s.b.learn_weights(P,s.Y.loc[pool]);independent,trust=s.b.independent_weights(P,s.Y.loc[pool].to_numpy())
    np.testing.assert_allclose(weights,independent,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(trust,learning['inverse_weight_trust'],rtol=1e-11,atol=1e-12)
    assert not learning['fixed_70_30_error_mix_used'] and not learning['kernel_groups_used']
    for item,value in zip(members,weights):item['weight']=float(value)
    s.save_npz(folder/'MEMBER_VALIDATION.npz',P=P)
    s.write(folder/'ENSEMBLE_FROZEN.json',dict(method=METHOD,dataset='D1',recursion_order=4,training_compounds=pool,members=members,
        weight_learning=learning,protocol_sha256=MANIFEST['protocol_sha256'],outer_targets_used_in_learning=False,frozen_utc=s.b.now()))
    s.write(folder/'FROZEN.json',dict(protocol_sha256=MANIFEST['protocol_sha256'],ensemble_sha256=s.sha(folder/'ENSEMBLE_FROZEN.json'),
        validation_sha256=s.sha(folder/'MEMBER_VALIDATION.npz'),native_member_checks=20,native_HPO_fold_checks=200,scaler_boundary_checks=True,
        weights_independently_rebuilt=True,utc=s.b.now()))
    return n


def scalar_metrics(frame):
    y=list(map(float,frame.reference_eV));p=list(map(float,frame.prediction_eV));e=[a-b for a,b in zip(p,y)];mean=statistics.mean(y)
    return dict(MAE=statistics.mean(abs(v) for v in e),RMSE=math.sqrt(statistics.mean(v*v for v in e)),
        R2=1-sum(v*v for v in e)/sum((v-mean)**2 for v in y),MaxAE=max(abs(v) for v in e))


def fresh_inference_check():
    """Exercise the actual deployment CLI in a separate process,without labels."""
    marker=OUT/'FRESH_DESCRIPTOR_ONLY_INFERENCE_VERIFIED.json'
    if marker.exists():
        proof=s.read(marker)
        assert proof['passed'] and proof['input_sha256']==s.sha(OUT/'FRESH_DESCRIPTOR_INPUT.csv')
        assert proof['output_sha256']==s.sha(OUT/'FRESH_DESCRIPTOR_PREDICTIONS.csv')
        return
    assert (OUT/'ALL150_ENSEMBLES_FROZEN.json').exists()
    query=s.X.loc[MANIFEST['protocol']['partitions'][0]['test_compounds']]
    assert 'energy_diff' not in query.columns
    s.atomic(OUT/'FRESH_DESCRIPTOR_INPUT.csv',query.to_csv(index_label='compound').encode())
    model=OUT/'split_000/ENSEMBLE_FROZEN.json'
    command=[sys.executable,'-B',str(Path(__file__)),'--stage','predict','--model',str(model),
        '--input',str(OUT/'FRESH_DESCRIPTOR_INPUT.csv'),'--prediction-output',str(OUT/'FRESH_DESCRIPTOR_PREDICTIONS.csv')]
    with (OUT/'FRESH_DESCRIPTOR_INFERENCE.log').open('x') as stream:
        subprocess.run(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,cwd='/tmp',check=True)
    saved=pd.read_csv(OUT/'FRESH_DESCRIPTOR_PREDICTIONS.csv',index_col=0)
    expected,_=s.b.predict_ensemble(load_frozen(model),query)
    np.testing.assert_allclose(saved.predicted_energy_diff_eV,expected.predicted_energy_diff_eV,rtol=1e-9,atol=1e-10)
    assert saved.index.equals(expected.index) and not saved.in_training_dataset.any()
    s.write(marker,dict(passed=True,separate_prediction_process=True,descriptor_input_has_no_target_column=True,
        scaler_imputer_KRR_and_SFS_fitting_blocked=True,input_sha256=s.sha(OUT/'FRESH_DESCRIPTOR_INPUT.csv'),
        output_sha256=s.sha(OUT/'FRESH_DESCRIPTOR_PREDICTIONS.csv'),utc=s.b.now()))


def assess(n):
    assert (OUT/'ALL150_ENSEMBLES_FROZEN.json').exists()
    folder=OUT/f'split_{n:03d}';frozen=s.read(folder/'FROZEN.json');part=MANIFEST['protocol']['partitions'][n]
    barrier=s.read(OUT/'ALL150_ENSEMBLES_FROZEN.json')
    assert barrier['protocol_sha256']==frozen['protocol_sha256']==MANIFEST['protocol_sha256']
    assert barrier['ensemble_sha256'][str(n)]==s.sha(folder/'ENSEMBLE_FROZEN.json')
    assert frozen['ensemble_sha256']==s.sha(folder/'ENSEMBLE_FROZEN.json')
    bundle=load_frozen(folder/'ENSEMBLE_FROZEN.json');rows=[];files=[]
    with (threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No inference fitting')),
          patch.object(StandardScaler,'fit',side_effect=AssertionError('No inference scaler fitting')),
          patch.object(SimpleImputer,'fit',side_effect=AssertionError('No inference imputer fitting')),
          patch.object(fs.SequentialFeatureSelector,'fit',side_effect=AssertionError('No inference SFS'))):
        for label,ids in [('train',part['training_compounds']),('test',part['test_compounds'])]:
            query=s.X.loc[ids];prediction,components=s.b.predict_ensemble(bundle,query)
            direct=np.column_stack([m['model'].predict(query.loc[:,m['features']]) for m in bundle['members']])
            np.testing.assert_allclose(direct,components.to_numpy(),rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(direct@np.asarray([v['weight'] for v in bundle['members']]),prediction.predicted_energy_diff_eV,rtol=1e-10,atol=1e-11)
            frame=pd.DataFrame(dict(reference_eV=s.Y.loc[ids],prediction_eV=prediction.predicted_energy_diff_eV.to_numpy()),index=ids)
            filename=METHOD+'_'+label+'.csv';s.atomic(folder/filename,frame.to_csv(index_label='compound').encode());files.append(filename)
            rows.append(dict(split=n,method=METHOD,partition=label,**s.metric(frame)))
            if label=='test':s.atomic(folder/'Test_member_predictions.csv',components.to_csv(index_label='compound').encode());files.append('Test_member_predictions.csv')
            for method in [RAW,AFTER]:
                source=h.OUT/f'split_{n:03d}'/(method+'_'+label+'.csv');reference=pd.read_csv(source,index_col=0)
                assert reference.index.tolist()==ids;np.testing.assert_allclose(reference.reference_eV,s.Y.loc[ids],rtol=1e-10,atol=1e-11)
                name=method+'_'+label+'.csv';s.atomic(folder/name,reference.to_csv(index_label='compound').encode());files.append(name)
                rows.append(dict(split=n,method=method,partition=label,**s.metric(reference)))
        source=h.OUT/f'split_{n:03d}'/(PAPER+'_test.csv');reference=pd.read_csv(source,index_col=0)
        assert reference.index.tolist()==part['test_compounds']
        name=PAPER+'_test.csv';s.atomic(folder/name,reference.to_csv(index_label='compound').encode());files.append(name)
        rows.append(dict(split=n,method=PAPER,partition='test',**s.metric(reference)))
    for row in rows:
        frame=pd.read_csv(folder/(row['method']+'_'+row['partition']+'.csv'),index_col=0)
        independent=scalar_metrics(frame)
        for key in independent:np.testing.assert_allclose(row[key],independent[key],rtol=1e-10,atol=1e-11)
    assert s.sha(folder/'ENSEMBLE_FROZEN.json')==frozen['ensemble_sha256']
    s.write(folder/'RESULT.json',dict(protocol_sha256=MANIFEST['protocol_sha256'],rows=rows,descriptor_only_inference_verified=True,
        all_metric_groups_independently_checked=True,artifact_sha256={name:s.sha(folder/name) for name in files},utc=s.b.now()))
    return n


def report():
    rows=[]
    for n in range(150):
        result=s.read(OUT/f'split_{n:03d}/RESULT.json');assert result['protocol_sha256']==MANIFEST['protocol_sha256']
        for name,digest in result['artifact_sha256'].items():assert s.sha(OUT/f'split_{n:03d}'/name)==digest
        rows+=result['rows']
    data=pd.DataFrame(rows);assert len(data)==1050
    s.atomic(OUT/'PER_SPLIT_METRICS.csv',data.to_csv(index=False).encode());table=[]
    for (method,partition),group in data.groupby(['method','partition'],sort=False):
        assert len(group)==150 and sorted(group.split)==list(range(150))
        item=dict(method=method,partition=partition,outer_splits=150)
        for key in ('MAE','RMSE','R2','MaxAE'):item[key+'_mean']=float(group[key].mean());item[key+'_std']=float(group[key].std(ddof=0))
        item.update(maximum_split_MAE=float(group.MAE.max()),maximum_split_RMSE=float(group.RMSE.max()),
            maximum_individual_error=float(group.MaxAE.max()),negative_R2_splits=int((group.R2<0).sum()))
        table.append(item)
    previous=pd.read_csv(h.OUT/'ALL_PAPER_METRICS_COMPARISON.csv');paper_train=previous[(previous.method==PAPER)&(previous.partition=='train')].iloc[0].to_dict();table.append(paper_train)
    for item in table:
        if item['method'] in (RAW,AFTER,PAPER):
            prior=previous[(previous.method==item['method'])&(previous.partition==item['partition'])].iloc[0]
            for key in ('MAE_mean','RMSE_mean','R2_mean','MaxAE_mean','maximum_split_MAE','maximum_split_RMSE','maximum_individual_error','negative_R2_splits'):
                np.testing.assert_allclose(item[key],prior[key],rtol=1e-10,atol=1e-11,equal_nan=True)
    frame=pd.DataFrame(table);s.atomic(OUT/'ALL_PAPER_METRICS_COMPARISON.csv',frame.to_csv(index=False).encode())
    summary=[]
    for partition in ('train','test'):
        new=frame[(frame.method==METHOD)&(frame.partition==partition)].iloc[0]
        for method in (RAW,AFTER,PAPER):
            old=frame[(frame.method==method)&(frame.partition==partition)].iloc[0]
            summary.append(dict(partition=partition,reference=method,MAE_change_percent=100*(new.MAE_mean/old.MAE_mean-1),
                RMSE_change_percent=100*(new.RMSE_mean/old.RMSE_mean-1),R2_change=new.R2_mean-old.R2_mean,worst_error_change=new.maximum_individual_error-old.maximum_individual_error))
    s.atomic(OUT/'CHANGES_VS_REFERENCES.csv',pd.DataFrame(summary).to_csv(index=False).encode())
    markers=[s.read(marker_path(i)) for i in range(3000)]
    assert sources()==MANIFEST['protocol']['source_sha256']
    proof=dict(passed=True,outer_splits=150,KRR_members=3000,primary_scaled_SFS65_searches=3000,
        additional_preflight_full_native_SFS_references=2,native_full_search_fallbacks=sum(v['native_full_SFS_fallback'] for v in markers),
        initial_numerical_layout_debug_primary_SFS=1,initial_numerical_layout_debug_native_reference=1,
        all_SFS_best_path_native_fold_checks=2160000,final_native_HPO_fold_checks=30000,all_SFS58_59_and_HPO52_final65_scalers_verified=True,
        all3000_native_final_models_independently_rebuilt=True,all150_weight_vectors_independently_rebuilt=True,
        all1050_metric_groups_verified=True,all150_ensembles_frozen_before_outer_assessment=True,descriptor_only_inference_verified=True,
        separate_process_descriptor_only_prediction_verified=s.read(OUT/'FRESH_DESCRIPTOR_ONLY_INFERENCE_VERIFIED.json')['passed'],
        fixed70_30_used=False,all_original_sources_unchanged=True,automatic_adoption=False,utc=s.b.now())
    s.write(OUT/'INDEPENDENT_ALL150_AUDIT.json',proof)
    plot(frame)
    text=__doc__+'\nErrors in eV;split means and populationSD across150 overlapping splits;all82 compounds retained.\n\n'+frame.to_string(index=False)+'\n\n'+pd.DataFrame(summary).to_string(index=False)+'\n'
    s.atomic(OUT/'FINAL_COMPARISON.txt',text.encode())
    s.write(OUT/'run_manifest.json',dict(MANIFEST,status='complete',completed_utc=s.b.now()))
    s.write(OUT/'RESULTS_READY.json',proof);s.write(OUT/'progress.json',dict(stage='complete',completed_members=3000,completed_ensembles=150,utc=s.b.now()))
    print(text,flush=True)


def plot(frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=[(PAPER,'Paper','#6f4e7c'),(RAW,'Raw SFS65','#0072b2'),(AFTER,'Scale after SFS','#56b4e9'),(METHOD,'Scaled SFS65','#009e73')]
    panels=[('MAE_mean','Mean MAE(eV)'),('RMSE_mean','Mean RMSE(eV)'),('R2_mean','Mean R²'),('MaxAE_mean','Mean split MaxAE(eV)'),
        ('maximum_split_MAE','Maximum split MAE(eV)'),('maximum_split_RMSE','Maximum split RMSE(eV)'),('maximum_individual_error','Worst error(eV)'),('negative_R2_splits','Negative-R² splits')]
    for partition in ('train','test'):
        fig,axes=plt.subplots(2,4,figsize=(17,8))
        for ax,(key,title) in zip(axes.flat,panels):
            values=[frame[(frame.method==method)&(frame.partition==partition)].iloc[0][key] for method,_,_ in methods]
            ax.bar(range(4),values,color=[v[2] for v in methods]);ax.set_xticks(range(4),[v[1] for v in methods],rotation=25,ha='right')
            for i,value in enumerate(values):
                if np.isfinite(value):ax.annotate(str(int(value)) if key=='negative_R2_splits' else f'{value:.4f}',(i,value),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
                else:ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
            ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.margins(y=.15)
        fig.suptitle(f'D1 Rec4 — {partition}:all150 original splits\nOriginal21 settings,20 native KRRs,learned validation weights;preprocessing within member-specific SFS65')
        fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/f'{partition.upper()}_METRICS_COMPARISON.png',dpi=180);fig.savefig(OUT/f'{partition.upper()}_METRICS_COMPARISON.pdf');plt.close(fig)


def finalize(workers):
    init();assert s.b.host()=='ancona' and 1<=workers<=8
    with s.b.locked(OUT/'finalizer.lock',blocking=False) as guard:
        assert guard is not None
        while True:
            if (OUT/'STOP_REQUESTED.json').exists():return
            assert not list((OUT/'errors').glob('*.json')),'A member error requires inspection'
            assert not list(OUT.glob('FAILED_*.json')),'A recorded worker failure requires inspection'
            completed=len(list((OUT/'completed').glob('member_*.json')))
            s.write(OUT/'progress.json',dict(stage='scaled_SFS65_and_original_KRR_tuning',completed_members=completed,expected_members=3000,utc=s.b.now()))
            if completed==3000:break
            time.sleep(20)
        if not (OUT/'ALL150_ENSEMBLES_FROZEN.json').exists():
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
                for count,n in enumerate(pool.map(freeze_split,range(150)),1):
                    if count%10==0:print('AUDITED_AND_FROZEN_ENSEMBLES',count,'/150',flush=True)
            hashes={str(n):s.sha(OUT/f'split_{n:03d}/ENSEMBLE_FROZEN.json') for n in range(150)}
            s.write(OUT/'ALL150_ENSEMBLES_FROZEN.json',dict(ensembles=150,members=3000,protocol_sha256=MANIFEST['protocol_sha256'],ensemble_sha256=hashes,utc=s.b.now()))
        fresh_inference_check()
        s.write(OUT/'progress.json',dict(stage='outer_assessment',completed_members=3000,completed_ensembles=150,utc=s.b.now()))
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
            for count,n in enumerate(pool.map(assess,range(150)),1):
                if count%10==0:print('ASSESSED',count,'/150',flush=True)
        report()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['prepare','preflight','worker','finalize','predict'],required=True)
    parser.add_argument('--workers',type=int,default=8);parser.add_argument('--model',type=Path);parser.add_argument('--input',type=Path);parser.add_argument('--prediction-output',type=Path)
    args=parser.parse_args();os.setpriority(os.PRIO_PROCESS,0,15)
    if args.stage=='predict':
        assert args.model and args.input and args.prediction_output and not args.prediction_output.exists()
        bundle=load_frozen(args.model);query=pd.read_csv(args.input,index_col=0)
        with (threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No prediction fit')),
              patch.object(StandardScaler,'fit',side_effect=AssertionError('No prediction scaler fit')),
              patch.object(SimpleImputer,'fit',side_effect=AssertionError('No prediction imputer fit')),
              patch.object(fs.SequentialFeatureSelector,'fit',side_effect=AssertionError('No prediction SFS'))):
            prediction,_=s.b.predict_ensemble(bundle,query)
        s.atomic(args.prediction_output,prediction.to_csv().encode());print('PREDICTED',len(prediction),'descriptor-only compounds',flush=True)
    elif args.stage=='prepare':prepare()
    elif args.stage=='preflight':preflight()
    elif args.stage=='worker':worker(args.workers)
    else:finalize(args.workers)


if __name__=='__main__':
    try:
        with threadpool_limits(1):main()
    except Exception:
        s.write(OUT/f'FAILED_{s.b.host()}_{os.getpid()}.json',dict(traceback=traceback.format_exc(),utc=s.b.now()));raise
