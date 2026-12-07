"""D1 Rec4:parameter-only comparison on the unchanged member-SFS65 workflow."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import argparse,gzip,hashlib,importlib.metadata,io,itertools,json,multiprocessing as mp,os,sys,time,traceback
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/octet_sfs65_parameters_mpl')
REPO=Path('/home/users/kumarrn7/2025_octetbinaryiesml')
sys.path.insert(0,str(REPO/'D1_member_sfs65_test'))
import run_campaign as b
import joblib,numpy as np,pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import ShuffleSplit,GridSearchCV
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from mlxtend.feature_selection import SequentialFeatureSelector
from threadpoolctl import threadpool_limits
BASE=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_member_sfs65_fixed_features_150_20261101')
DEFAULT_OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_rec4_sfs65_parameter_tuning_150_20261103')
PAPER=REPO/'D1_shared_sfs_test/runs/rec4_shared_150_20261028/all_test_predictions.csv'
PAPER_METRICS=REPO/'KRR_ensamble_ML_model/krr_with_82_datapoints_ensemble/ensemble_cv_metrics_ab4.csv'
CONTROL='original21_fixed_SFS65_control'
ALPHA='refined_regularization_fixed_SFS65'
EXPANDED='refined_regularization_and_kernel_parameters_fixed_SFS65'
ARMS=(ALPHA,EXPANDED)
ALPHAS=(.0001,.0003,.001,.003,.01,.03,.1,.3,1.,3.,10.)
GAMMAS=(.0001,.0003,.001,.003,.01,.03,.1,.3,1.)


def normalized(p):
    result=dict(kernel=p['kernel'],alpha=float(p['alpha']),gamma=float(p['gamma']))
    if p['kernel']=='poly':
        result.update(degree=int(p['degree']),coef0=float(p['coef0']))
    return result


def key(p):
    return json.dumps(normalized(p),sort_keys=True)


def make_grid(gammas,coefs):
    return [dict(kernel='rbf',alpha=a,gamma=g) for a,g in itertools.product(ALPHAS,gammas)]+[
        dict(kernel='poly',alpha=a,gamma=.01,degree=d,coef0=c) for a,d,c in itertools.product(ALPHAS,(2,3),coefs)]


ORIGINAL=[normalized(p) for p in b.original_parameter_grid('D1')[4]]
GRIDS={CONTROL:ORIGINAL,ALPHA:make_grid((.01,.1,1.),(0.,.1)),EXPANDED:make_grid(GAMMAS,(0.,.1,1.))}
POINTS=[]
LOOKUP={}
for grid in GRIDS.values():
    for p in grid:
        if key(p) not in LOOKUP:
            LOOKUP[key(p)]=len(POINTS)
            POINTS.append(normalized(p))
INDICES={arm:sorted({LOOKUP[key(p)] for p in grid}) for arm,grid in GRIDS.items()}
assert {arm:len(v) for arm,v in GRIDS.items()}=={CONTROL:21,ALPHA:77,EXPANDED:165}
assert len(POINTS)==165 and INDICES[CONTROL]==list(range(21))
OUT=MANIFEST=INDEX=X=Y=None


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(p,data):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+f'.tmp.{os.getpid()}')
    temporary.write_bytes(data)
    temporary.replace(p)


def write(p,data):
    atomic(p,(json.dumps(data,indent=2,allow_nan=False)+'\n').encode())


def dump(p,data):
    stream=io.BytesIO()
    joblib.dump(data,stream,compress=3)
    atomic(p,stream.getvalue())


def save_npz(p,**arrays):
    stream=io.BytesIO()
    np.savez_compressed(stream,**arrays)
    atomic(p,stream.getvalue())


def sources():
    files=[Path(__file__).resolve(),Path(b.__file__),REPO/'Notebooks/nested_cv/nested_krr.py',
        b.SOURCE/'validation_weight_shrinkage.py',b.SOURCE/'validation_only.py',b.SOURCE/'reviewer_protocol.py',
        b.SOURCE/'predict_level_trial.py',REPO/'D1_best_model_test/predict_ensemble.py',
        REPO/'data/all_atomic_features.csv',REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',
        BASE/'run_manifest.json',BASE/'ALL_1350_VERIFIED.json',PAPER,PAPER_METRICS]
    return {str(p):sha(p) for p in files}


def prepare(out):
    assert b.host()=='ancona'
    A,y,meta=b.load_dataset(REPO,'D1')
    assert len(A)==82 and not meta['excluded_compounds']
    old=read(BASE/'run_manifest.json')
    assert old['status']=='complete' and read(BASE/'ALL_1350_VERIFIED.json')['passed']
    assert b.fingerprint(A,y)==old['protocol']['full_data_sha256']
    index={}
    ensembles={}
    for n in range(150):
        folder=BASE/f'level_04/split_{n:03d}'
        ensembles[str(n)]=sha(folder/'ENSEMBLE_FROZEN.json')
        for j in range(20):
            path=folder/f'member_{j:02d}/fit_complete.json'
            marker=read(path)
            index[str(n*20+j)]=dict(marker_sha256=sha(path),artifact_sha256=marker['artifact_sha256'])
    payload=gzip.compress(json.dumps(index,sort_keys=True).encode(),compresslevel=6,mtime=0)
    protocol=dict(authorization='User explicitly requested investigation of hyperparameter optimization for D1 Rec4 using the same SFS-outside-tuning workflow while D2 continues.',
        dataset='D1',level=4,compounds=82,outer_splits=150,members_per_split=20,partitions=old['protocol']['partitions'],
        full_data_sha256=b.fingerprint(A,y),arms=list(GRIDS),primary=EXPANDED,grids=GRIDS,union_points=POINTS,arm_indices=INDICES,
        parameter_changes='Alpha-only arm refines/extends regularization below0.01 and between original decades. Expanded arm additionally broadens RBF gamma below0.01 and adds polynomial coef0=1. Polynomial gamma remains0.01;degree remains2 or3. Original21 points retained,original point order wins exact ties.',
        frozen='Each source member65 fitting set,its original SFS-selected features,all ten52/13 tuning splits,20 members,raw units,polynomial/RBF kernel families and learned-weight formula remain exact. Zero new SFS searches.',
        selection='Minimum mean CV MSE on the SAME cached member feature list across ten original52/13 partitions. No labels from own8 or outer9 enter parameter choice.',
        weights='Unchanged validation-learned inverse-MSE/equal-weight shrinkage from own8 predictions. No70/30,no kernel groups,intercept or extra layer.',
        execution='Reuse kernel matrices across alpha values,with sklearn actual _solve_cholesky_kernel solver and one-dimensional native predict dot product. Native GridSearchCV preflight verifies all1650 fold scores at representative members. Every source21-score block must match its cached original scores.',
        assessment='All300 new weighted ensembles across150 original splits frozen before this study assesses outer targets. Report both arms,control and saved paper reference on all metrics. No accuracy-based stopping or automatic outer-test-selected adoption.',
        interpretation='Prespecified development comparisons on previously exposed partitions,not fresh independent method-selection validation. A lower training CV minimum is not proof of improved test accuracy.',
        source_index_sha256=hashlib.sha256(payload).hexdigest(),source_ensemble_sha256=ensembles,source_sha256=sources(),
        versions={p:importlib.metadata.version(p) for p in b.PACKAGES},resources=dict(host='ancona',workers=2,BLAS_threads=1,nice=15),
        evidence=['https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html',
            'https://scikit-learn.org/stable/modules/grid_search.html'])
    protocol=json.loads(json.dumps(protocol))
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (out/'run_manifest.json').exists():
        assert read(out/'run_manifest.json')['protocol']==protocol
    else:
        atomic(out/'SOURCE_INDEX.json.gz',payload)
        write(out/'run_manifest.json',dict(protocol=protocol,protocol_sha256=signature,status='prepared',created_utc=b.now()))
    for name,digest in protocol['source_sha256'].items():
        if Path(name).suffix=='.py':
            atomic(out/'source_snapshot'/Path(name).name,Path(name).read_bytes())
    atomic(out/'PROTOCOL.txt',(json.dumps(protocol,indent=2)+'\n').encode())
    print('PREPARED',out,'grid counts', {arm:len(v) for arm,v in GRIDS.items()},flush=True)


def init(out):
    global OUT,MANIFEST,INDEX,X,Y
    assert b.host()=='ancona'
    OUT=Path(out)
    MANIFEST=read(OUT/'run_manifest.json')
    assert sources()==MANIFEST['protocol']['source_sha256']
    assert MANIFEST['protocol']['versions']=={p:importlib.metadata.version(p) for p in b.PACKAGES}
    assert sha(OUT/'SOURCE_INDEX.json.gz')==MANIFEST['protocol']['source_index_sha256']
    INDEX=json.loads(gzip.decompress((OUT/'SOURCE_INDEX.json.gz').read_bytes()))
    A,Y,_=b.load_dataset(REPO,'D1')
    assert b.fingerprint(A,Y)==MANIFEST['protocol']['full_data_sha256']
    X=A.loc[:,b.feature_names_for_level(A.columns,4)]


def context(n,j):
    part=MANIFEST['protocol']['partitions'][n]
    pool=part['training_compounds']
    a,c=list(ShuffleSplit(20,test_size=.1,random_state=42).split(pool))[j]
    fit=[pool[i] for i in a]
    own=[pool[i] for i in c]
    source=BASE/f'level_04/split_{n:03d}/member_{j:02d}'
    pin=INDEX[str(n*20+j)]
    assert sha(source/'fit_complete.json')==pin['marker_sha256']
    for name,digest in pin['artifact_sha256'].items():
        assert sha(source/name)==digest
    audit=read(source/'training_audit.json')
    assert audit['fit_compounds']==audit['SFS_fit_compounds']==fit and audit['member_validation_compounds']==own
    assert len(fit)==65 and len(own)==8 and set(fit+own).isdisjoint(part['test_compounds'])
    assert read(source/'fit_complete.json')['signature']['training_data_sha256']==b.fingerprint(X.loc[fit],Y.loc[fit])
    reference=read(source/'SELECTION_REFERENCE.json')
    payload=b.artifact_bytes(Path(reference['selection_path']))
    assert hashlib.sha256(payload).hexdigest()==reference['selection_logical_sha256']
    selection=json.loads(payload)['selection']
    assert selection['fit_compounds']==fit and selection['features']==audit['features']
    assert selection['criterion']['kernel_grid']==[dict(kernel='poly',alpha=1.,gamma=None,degree=3,coef0=1.)]
    return part,fit,own,source,audit


def parameter_scores(T,target):
    values=T.to_numpy()
    y=target.to_numpy()
    scores=np.empty((10,len(POINTS)))
    groups={}
    for i,p in enumerate(POINTS):
        geometry={k:v for k,v in p.items() if k!='alpha'}
        groups.setdefault(json.dumps(geometry,sort_keys=True),[]).append(i)
    with threadpool_limits(1):
        for fold,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
            assert len(a)==52 and len(c)==13
            train=values[a]
            validation=values[c]
            for text,indices in groups.items():
                geometry=json.loads(text)
                name=geometry.pop('kernel')
                K=pairwise_kernels(train,metric=name,filter_params=True,**geometry)
                cross=pairwise_kernels(validation,train,metric=name,filter_params=True,**geometry)
                for i in indices:
                    dual=_solve_cholesky_kernel(K.copy(),y[a,None],np.array([POINTS[i]['alpha']]),copy=False).ravel()
                    scores[fold,i]=np.mean((cross@dual-y[c])**2)
    assert np.isfinite(scores).all()
    return scores


def native_preflight(n,j):
    part,fit,own,source,audit=context(n,j)
    T=X.loc[fit,audit['features']]
    started=time.monotonic()
    scores=parameter_scores(T,Y.loc[fit])
    fast_seconds=time.monotonic()-started
    cv=list(ShuffleSplit(10,test_size=.2,random_state=42).split(T))
    grid=[{k:[v] for k,v in p.items()} for p in POINTS]
    reference=GridSearchCV(KernelRidge(),grid,scoring='neg_mean_squared_error',cv=cv,error_score='raise').fit(T.to_numpy(),Y.loc[fit].to_numpy())
    native=np.array([-reference.cv_results_[f'split{k}_test_score'] for k in range(10)])
    np.testing.assert_allclose(scores,native,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(scores[:,:21],audit['candidate_fold_CV_MSE'],rtol=1e-8,atol=1e-10)
    for arm in GRIDS:
        indices=INDICES[arm]
        assert indices[int(np.argmin(scores[:,indices].mean(axis=0)))]==indices[int(np.argmin(native[:,indices].mean(axis=0)))]
    return dict(split=n,member=j,native_CV_scores_verified=1650,maximum_difference=float(np.max(abs(scores-native))),
        all_arm_winners_match=True,source_original21_scores_match=True,fast_score_seconds=fast_seconds,native_total_seconds=time.monotonic()-started)


def fit_split(n):
    folder=OUT/f'split_{n:03d}'
    if (folder/'FROZEN.json').exists():
        return n
    try:
        started=time.monotonic()
        part=MANIFEST['protocol']['partitions'][n]
        pool=part['training_compounds']
        P={arm:np.full((73,20),np.nan) for arm in GRIDS}
        members={arm:[] for arm in ARMS}
        records=[]
        all_scores=[]
        with threadpool_limits(1),patch.object(SequentialFeatureSelector,'fit',side_effect=AssertionError('No new SFS')):
            for j in range(20):
                if (OUT/'STOP_REQUESTED.json').exists():
                    raise RuntimeError('User stop requested')
                _,fit,own,source,audit=context(n,j)
                names=audit['features']
                scores=parameter_scores(X.loc[fit,names],Y.loc[fit])
                all_scores.append(scores)
                np.testing.assert_allclose(scores[:,:21],audit['candidate_fold_CV_MSE'],rtol=1e-8,atol=1e-10)
                assert POINTS[int(np.argmin(scores[:,:21].mean(axis=0)))]==audit['best_params']
                old=joblib.load(source/'model.joblib')
                models={key(audit['best_params']):(old,source/'model.joblib')}
                positions=pd.Index(pool).get_indexer(own)
                P[CONTROL][positions,j]=old.predict(X.loc[own,names])
                chosen={}
                for arm in ARMS:
                    indices=INDICES[arm]
                    best=indices[int(np.argmin(scores[:,indices].mean(axis=0)))]
                    p=POINTS[best]
                    if key(p) in models:
                        model,path=models[key(p)]
                    else:
                        model=b.make_predictor(p,scale=False).fit(X.loc[fit,names],Y.loc[fit])
                        path=folder/f'member_{j:02d}_point_{best:03d}.joblib'
                        dump(path,model)
                        models[key(p)]=(model,path)
                    assert model.named_steps['krr'].get_params()==KernelRidge(**p).get_params() and model.named_steps['scale']=='passthrough'
                    np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,X.loc[fit,names])
                    P[arm][positions,j]=model.predict(X.loc[own,names])
                    item=dict(member=j,features=names,params=p,point_index=best,model_path=str(path),model_sha256=sha(path))
                    members[arm].append(item)
                    chosen[arm]=item
                records.append(dict(member=j,fit_compounds=fit,own_validation_compounds=own,features=names,source_folder=str(source),
                    source_marker_sha256=INDEX[str(n*20+j)]['marker_sha256'],modes=chosen))
        source_frozen=BASE/f'level_04/split_{n:03d}/ENSEMBLE_FROZEN.json'
        assert sha(source_frozen)==MANIFEST['protocol']['source_ensemble_sha256'][str(n)]
        original=read(source_frozen)
        w,_,_=b.learn_weights(P[CONTROL],Y.loc[pool])
        np.testing.assert_allclose(w,[v['weight'] for v in original['members']],rtol=1e-10,atol=1e-11)
        for arm in ARMS:
            weights,learning,_=b.learn_weights(P[arm],Y.loc[pool])
            expected,_=b.independent_weights(P[arm],Y.loc[pool].to_numpy())
            np.testing.assert_allclose(weights,expected,rtol=1e-10,atol=1e-11)
            assert not learning['fixed_70_30_error_mix_used']
            for item,weight in zip(members[arm],weights):
                item['weight']=float(weight)
            write(folder/arm/'ENSEMBLE_FROZEN.json',dict(kind='original_KRR_feature_level_trial',method=arm,dataset='D1',recursion_order=4,
                training_compounds=pool,members=members[arm],weight_learning=learning,protocol_sha256=MANIFEST['protocol_sha256'],
                feature_lists_unchanged=True,new_SFS_searches=0,outer_test_used_in_learning=False,frozen_utc=b.now()))
        save_npz(folder/'TRAINING_SCORES_AND_VALIDATION.npz',candidate_fold_MSE=np.array(all_scores),
            **{arm:P[arm] for arm in GRIDS})
        write(folder/'MEMBER_RECORDS.json',dict(members=records,protocol_sha256=MANIFEST['protocol_sha256']))
        write(folder/'FROZEN.json',dict(split=n,protocol_sha256=MANIFEST['protocol_sha256'],new_SFS_searches=0,
            records_sha256=sha(folder/'MEMBER_RECORDS.json'),scores_sha256=sha(folder/'TRAINING_SCORES_AND_VALIDATION.npz'),
            ensemble_sha256={arm:sha(folder/arm/'ENSEMBLE_FROZEN.json') for arm in ARMS},seconds=time.monotonic()-started,utc=b.now()))
        print('FROZEN_SPLIT',n,flush=True)
        return n
    except Exception:
        write(OUT/f'errors/fit_{n:03d}_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),utc=b.now()))
        raise


def metric(frame):
    y=frame.reference_eV.to_numpy()
    p=frame.prediction_eV.to_numpy()
    e=y-p
    return dict(MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e*e))),R2=float(1-e@e/np.sum((y-y.mean())**2)),MaxAE=float(np.max(abs(e))))


def assess(n):
    assert (OUT/'ALL300_NEW_ENSEMBLES_FROZEN.json').exists()
    folder=OUT/f'split_{n:03d}'
    if (folder/'RESULT.json').exists():
        result=read(folder/'RESULT.json')
        for name,digest in result['artifact_sha256'].items():
            assert sha(folder/name)==digest
        return n
    try:
        frozen=read(folder/'FROZEN.json')
        assert frozen['protocol_sha256']==MANIFEST['protocol_sha256']
        assert sha(folder/'MEMBER_RECORDS.json')==frozen['records_sha256'] and sha(folder/'TRAINING_SCORES_AND_VALIDATION.npz')==frozen['scores_sha256']
        records=read(folder/'MEMBER_RECORDS.json')['members']
        saved=np.load(folder/'TRAINING_SCORES_AND_VALIDATION.npz')
        part=MANIFEST['protocol']['partitions'][n]
        pool=part['training_compounds']
        train,test=pool,part['test_compounds']
        P={arm:np.full((73,20),np.nan) for arm in ARMS}
        final_checks=0
        tuning_checks=0
        with threadpool_limits(1),patch.object(SequentialFeatureSelector,'fit',side_effect=AssertionError('No audit SFS')):
            for j,record in enumerate(records):
                _,fit,own,source,audit=context(n,j)
                assert record['features']==audit['features'] and record['fit_compounds']==fit and record['own_validation_compounds']==own
                names=audit['features']
                T=X.loc[fit,names].to_numpy()
                target=Y.loc[fit].to_numpy()
                for arm in ARMS:
                    item=record['modes'][arm]
                    p=item['params']
                    idx=item['point_index']
                    indices=INDICES[arm]
                    assert idx==indices[int(np.argmin(saved['candidate_fold_MSE'][j][:,indices].mean(axis=0)))]
                    assert p==POINTS[idx] and item['features']==names and sha(item['model_path'])==item['model_sha256']
                    model=joblib.load(item['model_path'])
                    assert model.named_steps['krr'].get_params()==KernelRidge(**p).get_params()
                    np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,T)
                    for k,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
                        reference=KernelRidge(**p).fit(T[a],target[a])
                        score=np.mean((reference.predict(T[c])-target[c])**2)
                        np.testing.assert_allclose(score,saved['candidate_fold_MSE'][j,k,idx],rtol=1e-9,atol=1e-10)
                        tuning_checks+=1
                    native=KernelRidge(**p).fit(T,target)
                    np.testing.assert_allclose(native.dual_coef_,model.named_steps['krr'].dual_coef_,rtol=1e-8,atol=1e-9)
                    prediction=model.predict(X.loc[own,names])
                    np.testing.assert_allclose(native.predict(X.loc[own,names].to_numpy()),prediction,rtol=1e-8,atol=1e-9)
                    P[arm][pd.Index(pool).get_indexer(own),j]=prediction
                    final_checks+=1
            rows=[]
            with patch.object(KernelRidge,'fit',side_effect=AssertionError('No prediction fitting')):
                for arm in ARMS:
                    path=folder/arm/'ENSEMBLE_FROZEN.json'
                    assert sha(path)==frozen['ensemble_sha256'][arm]
                    ensemble=read(path)
                    weights,_=b.independent_weights(P[arm],Y.loc[pool].to_numpy())
                    np.testing.assert_allclose(weights,[v['weight'] for v in ensemble['members']],rtol=1e-10,atol=1e-11)
                    np.testing.assert_allclose(P[arm],saved[arm],rtol=1e-10,atol=1e-11)
                    assert not ensemble['weight_learning']['fixed_70_30_error_mix_used']
                    bundle=b.load_reference_ensemble(path)
                    for label,ids in [('train',train),('test',test)]:
                        prediction,components=b.predict_ensemble(bundle,X.loc[ids])
                        frame=pd.DataFrame(dict(reference_eV=Y.loc[ids],prediction_eV=prediction.predicted_energy_diff_eV.to_numpy()),index=ids)
                        atomic(folder/arm/(label+'_predictions.csv'),frame.to_csv(index_label='compound').encode())
                        rows.append(dict(split=n,method=arm,partition=label,**metric(frame)))
                for label,ids in [('train',train),('test',test)]:
                    filename='Train_predictions.csv' if label=='train' else 'Test_predictions.csv'
                    frame=pd.read_csv(BASE/f'level_04/split_{n:03d}'/filename,index_col=0)
                    assert frame.index.tolist()==ids
                    np.testing.assert_allclose(frame.reference_eV,Y.loc[ids],rtol=1e-10,atol=1e-11)
                    atomic(folder/(CONTROL+'_'+label+'.csv'),frame[['reference_eV','prediction_eV']].to_csv(index_label='compound').encode())
                    rows.append(dict(split=n,method=CONTROL,partition=label,**metric(frame)))
                paper=pd.read_csv(PAPER)
                paper=paper[(paper.method=='historical_global_features_REFERENCE')&(paper.split==n)].set_index('compound').loc[test]
                np.testing.assert_allclose(paper.reference_eV,Y.loc[test],rtol=1e-10,atol=1e-11)
                atomic(folder/'paper_test.csv',paper[['reference_eV','prediction_eV']].to_csv(index_label='compound').encode())
                rows.append(dict(split=n,method='paper_global_SFS_70_30_reference',partition='test',**metric(paper)))
        names=[*(str(Path(arm)/(label+'_predictions.csv')) for arm in ARMS for label in ['train','test']),
            *(CONTROL+'_'+label+'.csv' for label in ['train','test']),'paper_test.csv']
        write(folder/'RESULT.json',dict(rows=rows,protocol_sha256=MANIFEST['protocol_sha256'],native_final_model_checks=final_checks,
            native_chosen_tuning_fold_checks=tuning_checks,source_feature_lists_unchanged=True,all_weights_independently_rebuilt=True,
            artifact_sha256={name:sha(folder/name) for name in names},utc=b.now()))
        return n
    except Exception:
        write(OUT/f'errors/assessment_{n:03d}_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),utc=b.now()))
        raise


def report():
    rows=[]
    native_fits=0
    native_scores=0
    for n in range(150):
        folder=OUT/f'split_{n:03d}'
        result=read(folder/'RESULT.json')
        assert result['protocol_sha256']==MANIFEST['protocol_sha256']
        native_fits+=result['native_final_model_checks']
        native_scores+=result['native_chosen_tuning_fold_checks']
        for name,digest in result['artifact_sha256'].items():
            assert sha(folder/name)==digest
        for row in result['rows']:
            method=row['method']
            filename=('paper_test.csv' if method=='paper_global_SFS_70_30_reference' else
                (CONTROL+'_'+row['partition']+'.csv' if method==CONTROL else str(Path(method)/(row['partition']+'_predictions.csv'))))
            frame=pd.read_csv(folder/filename,index_col=0)
            for k,v in metric(frame).items():
                np.testing.assert_allclose(v,row[k],rtol=1e-10,atol=1e-11)
            rows.append(row)
    scores=pd.DataFrame(rows)
    assert len(scores)==1050
    atomic(OUT/'PER_SPLIT_METRICS.csv',scores.to_csv(index=False).encode())
    table=[]
    for (method,partition),data in scores.groupby(['method','partition'],sort=False):
        assert len(data)==150 and sorted(data.split)==list(range(150))
        row=dict(method=method,partition=partition,outer_splits=150)
        for k in ('MAE','RMSE','R2','MaxAE'):
            row[k+'_mean']=float(data[k].mean())
            row[k+'_std']=float(data[k].std(ddof=0))
        row.update(maximum_split_MAE=float(data.MAE.max()),maximum_split_RMSE=float(data.RMSE.max()),
            maximum_individual_error=float(data.MaxAE.max()),negative_R2_splits=int((data.R2<0).sum()))
        table.append(row)
    paper=pd.read_csv(PAPER_METRICS).set_index('Set')
    old=next(v for v in table if v['method']=='paper_global_SFS_70_30_reference')
    for k in ('MAE','RMSE','R2'):
        for suffix in ('_mean','_std'):
            np.testing.assert_allclose(old[k+suffix],paper.loc['Test',k+suffix],rtol=1e-10,atol=1e-11)
    train={k:None for k in old}
    train.update(method=old['method'],partition='train',outer_splits=150,maximum_split_MAE=float(paper.loc['Train','Max_MAE']),maximum_split_RMSE=float(paper.loc['Train','Max_RMSE']))
    for k in ('MAE','RMSE','R2'):
        for suffix in ('_mean','_std'):
            train[k+suffix]=float(paper.loc['Train',k+suffix])
    table.append(train)
    atomic(OUT/'ALL_PAPER_METRICS_COMPARISON.csv',pd.DataFrame(table).to_csv(index=False).encode())
    assert sources()==MANIFEST['protocol']['source_sha256'] and native_fits==6000 and native_scores==60000
    proof=dict(passed=True,outer_splits_per_arm=150,new_ensembles=300,feature_lists_unchanged=True,all_source_hashes_unchanged=True,
        original21_CV_score_blocks_verified=3000,native_final_parameter_fits_rebuilt=6000,native_selected_parameter_fold_scores_verified=60000,
        all300_weight_vectors_independently_rebuilt=True,all1050_metric_groups_verified=True,new_SFS_searches=0,fixed70_30_used=False,
        automatic_adoption=False,utc=b.now())
    write(OUT/'INDEPENDENT_ALL150_AUDIT.json',proof)
    text='D1 Rec4 parameter-only comparison:all150 original splits for each arm.\nSame SFS65 feature lists,ten52/13 tuning partitions,20 members and validation-learned weights. Zero newSFS,no70/30.\nAll300 new ensembles frozen before this study assessment. Previously exposed development partitions;no automatic adoption.\nErrors:eV;means/populationSD over150 overlapping splits. Unsaved paper training MaxAE/counts stay blank.\n\n'+pd.DataFrame(table).to_string(index=False)+'\n'
    atomic(OUT/'FINAL_COMPARISON.txt',text.encode())
    plot(table)
    m=read(OUT/'run_manifest.json')
    m.update(status='complete',finished_utc=b.now(),independent_audit_passed=True)
    write(OUT/'run_manifest.json',m)
    write(OUT/'RESULTS_READY.json',proof)
    write(OUT/'progress.json',dict(stage='complete',frozen_splits=150,assessed_splits=150,utc=b.now()))
    print(text,flush=True)


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=[('paper_global_SFS_70_30_reference','Paper','#6f4e7c'),(CONTROL,'Current','#0072b2'),(ALPHA,'Alpha refinement','#d89000'),(EXPANDED,'Expanded parameters','#009e73')]
    panels=[('MAE_mean','Mean MAE(eV)'),('RMSE_mean','Mean RMSE(eV)'),('R2_mean','Mean R²'),('MaxAE_mean','Mean split MaxAE(eV)'),
        ('maximum_split_MAE','Maximum split MAE(eV)'),('maximum_split_RMSE','Maximum split RMSE(eV)'),('maximum_individual_error','Worst error(eV)'),('negative_R2_splits','Negative-R² splits')]
    fig,axes=plt.subplots(2,4,figsize=(17,9))
    for ax,(key,title) in zip(axes.flat,panels):
        values=[next(v[key] for v in table if v['method']==method and v['partition']=='test') for method,_,_ in methods]
        ax.bar(range(4),values,color=[c for _,_,c in methods])
        ax.set_xticks(range(4),[label for _,label,_ in methods],rotation=30,ha='right')
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('D1 Rec4:all150 splits,parameter tuning with unchanged SFS65 feature lists\nSame20-member architecture and validation-learned weight rule;no extra SFS.',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(OUT/'TEST_METRICS_COMPARISON.png',dpi=180)
    fig.savefig(OUT/'TEST_METRICS_COMPARISON.pdf')
    plt.close(fig)


def run():
    assert read(OUT/'PREFLIGHT_PASSED.json')['passed']
    with b.locked(OUT/'run.lock',blocking=False) as guard:
        assert guard is not None,'Study coordinator already running'
        m=read(OUT/'run_manifest.json')
        m.update(status='running',started_utc=m.get('started_utc',b.now()),pid=os.getpid())
        write(OUT/'run_manifest.json',m)
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=init,initargs=(OUT,)) as pool:
            for stage,function in [('parameter_tuning_and_fitting',fit_split),('native_audit_and_outer_assessment',assess)]:
                if stage=='native_audit_and_outer_assessment':
                    assert all((OUT/f'split_{n:03d}/FROZEN.json').exists() for n in range(150))
                    write(OUT/'ALL300_NEW_ENSEMBLES_FROZEN.json',dict(ensembles=300,outer_splits_each=150,protocol_sha256=MANIFEST['protocol_sha256'],utc=b.now()))
                todo=list(range(150))
                active={}
                done=0
                last=0
                while todo or active:
                    if (OUT/'STOP_REQUESTED.json').exists():
                        return
                    cpus=len(os.sched_getaffinity(0))
                    if os.getloadavg()[0]<.8*cpus:
                        while todo and len(active)<2:
                            n=todo.pop(0)
                            active[pool.submit(function,n)]=n
                    if active:
                        finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                        for future in finished:
                            future.result()
                            active.pop(future)
                            done+=1
                    else:
                        time.sleep(3)
                    if time.monotonic()-last>10:
                        write(OUT/'progress.json',dict(stage=stage,completed_splits=done,expected_splits=150,active_workers=len(active),new_SFS_searches=0,utc=b.now()))
                        print(stage,done,'/150',flush=True)
                        last=time.monotonic()
        report()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--stage',choices=['prepare','preflight','run'],required=True)
    args=parser.parse_args()
    assert b.host()=='ancona'
    os.nice(15)
    try:
        if args.stage=='prepare':
            prepare(args.output)
        else:
            init(args.output)
            if args.stage=='preflight':
                tests=[native_preflight(0,0),native_preflight(1,3),native_preflight(2,0)]
                fit_split(0)
                write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,native_score_checks=tests,first_full_split_reused=True,outer_test_assessed=False,utc=b.now()))
                print('PREFLIGHT_PASSED',json.dumps(tests,indent=2),flush=True)
            else:
                run()
    except Exception:
        write(args.output/f'{args.stage.upper()}_FAILED.json',dict(traceback=traceback.format_exc(),utc=b.now()))
        raise
