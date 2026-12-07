"""D2 all nine original KRR feature levels:member SFS63 before fixed-feature tuning."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import argparse,ast,errno,gzip,hashlib,importlib.metadata,io,json,math,multiprocessing as mp
import os,statistics,sys,time,traceback
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/octet_d2_sfs63_mpl')
REPO=Path('/home/users/kumarrn7/2025_octetbinaryiesml')
HERE=REPO/'D2_member_sfs63_test'
sys.path.insert(0,str(REPO/'D1_member_sfs65_test'))
import run_campaign as b
import algebraic_sfs,fast_sfs
import joblib,numpy as np,pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold,ShuffleSplit,GridSearchCV,ParameterGrid
from mlxtend.feature_selection import SequentialFeatureSelector
from threadpoolctl import threadpool_limits
SOURCE=REPO/'KRR_ensamble_ML_model/krr_with_78_datapoints_ensemble'
DEFAULT_OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d2_member_sfs63_fixed_features_150_20261103')
METHOD='member_SFS63_fixed_features_then_original_D2_KRR_CV_validation_learned_weights'
LEVELS=tuple(range(9))
METRICS=('MAE','RMSE','R2','MaxAE')
OUT=MANIFEST=X=Y=None


def retry(fn,*args):
    for attempt in range(6):
        try:
            return fn(*args)
        except OSError as e:
            if e.errno!=errno.ESTALE or attempt==5:
                raise
            time.sleep(.2*(attempt+1))


def raw(path):
    return retry(Path(path).read_bytes)


def sha(path):
    return hashlib.sha256(raw(path)).hexdigest()


def read(path):
    return json.loads(raw(path))


def atomic(path,payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.uname().nodename}.{os.getpid()}')
    retry(temporary.write_bytes,payload)
    retry(temporary.replace,path)


def write(path,data):
    atomic(path,(json.dumps(data,indent=2,allow_nan=False)+'\n').encode())


def dump(path,data):
    stream=io.BytesIO()
    joblib.dump(data,stream,compress=3)
    atomic(path,stream.getvalue())


def load(path):
    return joblib.load(io.BytesIO(raw(path)))


def csv_save(path,frame):
    atomic(path,frame.to_csv(index_label='compound').encode())


def notebook_path(level):
    return SOURCE/('SFS_RecCoeff_'+('none' if level==0 else f'ab{level}')+'.ipynb')


def paper_path(level):
    return SOURCE/('ensemble_cv_metrics_'+('rec_none' if level==0 else f'ab{level}')+'.csv')


def sources():
    paths=[Path(__file__).resolve(),Path(b.__file__),Path(algebraic_sfs.__file__),Path(fast_sfs.__file__),
        REPO/'Notebooks/nested_cv/nested_krr.py',REPO/'D1_shared_sfs_test/shared_sfs.py',
        b.SOURCE/'reviewer_protocol.py',b.SOURCE/'validation_weight_shrinkage.py',b.SOURCE/'validation_only.py',
        REPO/'D1_best_model_test/predict_ensemble.py',REPO/'data/all_atomic_features.csv',
        REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',SOURCE/'dataset_78_datapoints.csv']
    paths.extend(notebook_path(level) for level in LEVELS)
    paths.extend(paper_path(level) for level in LEVELS)
    return {str(p):sha(p) for p in paths}


def verify_notebooks():
    records=[]
    grids=b.original_parameter_grid('D2')
    for level in LEVELS:
        cells=read(notebook_path(level))['cells']
        grid=None
        settings=None
        outer=None
        for cell in cells:
            if cell.get('cell_type')!='code':
                continue
            source=''.join(cell.get('source',[]))
            try:
                tree=ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='param_grid' for t in node.targets):
                    grid=ast.literal_eval(node.value)
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='KRREnsembleRegressor':
                    settings={kw.arg:ast.literal_eval(kw.value) for kw in node.keywords if kw.arg not in ('param_grid',)}
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='outer_cv' for t in node.targets):
                    outer={kw.arg:ast.literal_eval(kw.value) for kw in node.value.keywords}
        assert list(ParameterGrid(grid))==grids[level]
        assert len(grids[level])==25
        assert settings['n_regressor']==20 and settings['test_size']==.1 and settings['inner_val_size']==.2 and settings['inner_cv_splits']==10 and settings['random_state']==42
        assert outer==dict(n_splits=150,test_size=.1,random_state=42)
        records.append(dict(level=level,grid_points=25,grid=grids[level],ensemble=settings,outer=outer,notebook_sha256=sha(notebook_path(level))))
    return records


def prepare(out):
    assert b.host()=='ancona'
    A,y,metadata=b.load_dataset(REPO,'D2')
    assert len(A)==78 and metadata['excluded_compounds']==['BN','C2','LiBr','LiCl']
    original=pd.read_csv(SOURCE/'dataset_78_datapoints.csv',index_col=0)
    assert A.index.equals(original.index)
    np.testing.assert_array_equal(y,original.energy_diff)
    columns=b.feature_names_for_level(A.columns,8)
    assert len(columns)==120 and np.isfinite(A.loc[:,columns]).all().all()
    np.testing.assert_allclose(A.loc[:,columns],original.loc[:,columns],rtol=1e-12,atol=1e-13)
    proof=verify_notebooks()
    parts=[]
    for n,(a,c) in enumerate(ShuffleSplit(150,test_size=.1,random_state=42).split(A)):
        assert len(a)==70 and len(c)==8
        parts.append(dict(split=n,training_compounds=A.iloc[a].index.tolist(),test_compounds=A.iloc[c].index.tolist()))
    protocol=dict(name=METHOD,authorization='User requested D2 78 compounds,all models,150 splits;then explicitly selected method1 only,the SFS-before-tuning workflow completed for all D1 levels.',
        dataset='D2',n_compounds=78,dataset_metadata=metadata,feature_levels=list(LEVELS),outer_splits_per_level=150,members_per_split=20,
        expected_ensembles=1350,expected_native_members=27000,expected_scientific_SFS_searches=27000,
        candidate_grids=b.original_parameter_grid('D2'),partitions=parts,full_data_sha256=b.fingerprint(A,y),
        scientific_method='One CV10 forward floating SFS per member63 using original default polynomial KRR(alpha1,gammaNone,degree3,coef01),best feature count. Fix that feature list throughout10 original50/13 tuning splits over the original25 D2 grid points. Fit selected KRR on63. No additional matched-SFS pass.',
        partition_counts=dict(dataset=78,outer_train=70,outer_test=8,member_fit=63,member_weight_validation=7,tuning_fit=50,tuning_validation=13),
        SFS=dict(folds=10,shuffle=True,seed=42,forward=True,floating=True,k_features='best',scorer=fast_sfs.DEFAULT_POINT,raw_units=True),
        internal_CV_limit='SFS uses the member63 fitting pool before fixed-feature tuning. Internal tuning CV is conditional on that supervised selection,not independent accuracy. Each own7 and outer8 are excluded from SFS,parameter selection and member fitting.',
        weights='Exactly existing validation-learned individual inverse-member-validation-MSE shrinkage toward equal weights. Own7 predictions only. No70/30,no kernel groups or intercept.',
        assessment='All1350 weighted ensembles frozen before outer-target assessment. All9 levels and150 splits mandatory,no accuracy-based stopping or outer-test-based settings/recursion-order selection. Retain adverse errors and negativeR2.',
        D2_scope='Preserve the paper fixed78-compound D2 definition. No new exclusions. Conditional assessment does not independently validate the historical global selection of the four excluded compounds.',
        execution='Existing algebraic_sfs acceleration,with original explicit direct best-path verification and direct full-search fallback on mismatch. Preflight compares complete direct versus accelerated searches at levels0,4,8;checks native GridSearchCV at all9 levels and a complete20-member saved ensemble.',
        checkpoint_format='One compressed joblib per member contains its native sklearn model,SFS path and training audit. Frozen ensemble references those20 files;no duplicate native-model payload.',
        allowed_hosts=['ancona','marauder'],max_workers_per_host=8,BLAS_threads=1,nice=10,
        capacity_policy=dict(max_busy=.75,max_load_fraction=.9,min_available_RAM_GiB=4),
        source_sha256=sources(),versions={p:importlib.metadata.version(p) for p in b.PACKAGES},notebook_grid_checks=proof)
    protocol=json.loads(json.dumps(protocol))
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (out/'run_manifest.json').exists():
        assert read(out/'run_manifest.json')['protocol']==protocol
    else:
        write(out/'run_manifest.json',dict(protocol=protocol,protocol_sha256=signature,status='prepared',created_utc=b.now()))
        write(out/'queue.json',dict(next_index=0))
    write(out/'ORIGINAL_D2_NOTEBOOKS_VERIFIED.json',dict(passed=True,checks=proof,raw_row_order_and_targets_identical=True,all120_raw_features_match=True,utc=b.now()))
    for name,digest in protocol['source_sha256'].items():
        if Path(name).suffix!='.py':
            continue
        target=out/'source_snapshot'/Path(name).name
        if target.exists():
            assert sha(target)==digest
        else:
            atomic(target,raw(name))
    atomic(out/'PROTOCOL.txt',(json.dumps(protocol,indent=2)+'\n').encode())
    print('PREPARED',out,'nine levels x150 splits x20 members',flush=True)


def init(out):
    global OUT,MANIFEST,X,Y
    b.host()
    OUT=Path(out)
    MANIFEST=read(OUT/'run_manifest.json')
    assert sources()==MANIFEST['protocol']['source_sha256']
    assert MANIFEST['protocol']['versions']=={p:importlib.metadata.version(p) for p in b.PACKAGES}
    X,Y,metadata=b.load_dataset(REPO,'D2')
    assert b.fingerprint(X,Y)==MANIFEST['protocol']['full_data_sha256'] and metadata==MANIFEST['protocol']['dataset_metadata']


def folder_for(index):
    number,level=divmod(index,9)
    return OUT/f'level_{level:02d}/split_{number:03d}'


def context(index):
    number,level=divmod(index,9)
    part=MANIFEST['protocol']['partitions'][number]
    pool=part['training_compounds']
    columns=b.feature_names_for_level(X.columns,level)
    assert len(columns)==24+12*level
    return number,level,part,X.loc[pool,columns],Y.loc[pool]


def check_selection(selection,T,target,level):
    assert len(T)==63 and T.index.equals(target.index)
    assert selection['fit_compounds']==T.index.tolist() and selection['candidate_features']==T.columns.tolist()
    assert selection['config']==asdict(b.OrderConfig(recursion_order=level,selection_jobs=1))
    criterion=selection['criterion']
    assert criterion['forward'] and criterion['floating'] and criterion['repeats']==1 and criterion['kernel_grid']==[fast_sfs.DEFAULT_POINT]
    names=selection['features']
    assert names and len(set(names))==len(names) and set(names)<=set(T.columns)
    path=selection['best_subset_at_each_size']
    assert [v['n_features'] for v in path]==list(range(1,len(T.columns)+1))
    assert names==path[int(np.argmin([v['cv_mse'] for v in path]))]['features']
    for item,(a,c) in zip(selection['sfs_folds'],KFold(10,shuffle=True,random_state=42).split(T)):
        assert item==dict(fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist())
    assert len(selection['sfs_folds'])==10


def member_fit(index,j,T,target,validation_X,selection_override=None):
    number,level=divmod(index,9)
    path=folder_for(index)/f'member_{j:02d}.joblib'
    signature=dict(protocol_sha256=MANIFEST['protocol_sha256'],training_data_sha256=b.fingerprint(T,target),
        validation_descriptors_sha256=b.descriptor_hash(validation_X),outer_split=number,level=level,member=j)
    if path.exists():
        record=load(path)
        assert record['signature']==signature
        check_selection(record['selection'],T,target,level)
        model,audit=record['model'],record['audit']
        np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,T.loc[:,audit['features']])
        assert model.named_steps['krr'].get_params()==KernelRidge(**audit['best_params']).get_params()
        return model,audit
    started=time.monotonic()
    assert len(T)==63 and len(validation_X)==7 and set(T.index).isdisjoint(validation_X.index)
    selection=algebraic_sfs.select_features(T,target,b.OrderConfig(recursion_order=level,selection_jobs=1)) if selection_override is None else selection_override
    check_selection(selection,T,target,level)
    names=selection['features']
    values=T.loc[:,names].to_numpy()
    targets=target.to_numpy()
    points=MANIFEST['protocol']['candidate_grids'][str(level)]
    scores=np.empty((10,25))
    folds=[]
    with threadpool_limits(1):
        for k,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
            assert len(a)==50 and len(c)==13
            for candidate,p in enumerate(points):
                model=KernelRidge(**p).fit(values[a],targets[a])
                scores[k,candidate]=np.mean((model.predict(values[c])-targets[c])**2)
            folds.append(dict(fold=k,fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist()))
        assert np.isfinite(scores).all()
        best=int(np.argmin(scores.mean(axis=0)))
        model=b.make_predictor(points[best],scale=False).fit(T.loc[:,names],target)
        validation_prediction=model.predict(validation_X.loc[:,names])
    audit=dict(member=j,outer_split=number,level=level,fit_compounds=T.index.tolist(),member_validation_compounds=validation_X.index.tolist(),
        features=names,SFS_fit_rows=63,SFS_feature_lists_per_member=1,SFS_before_parameter_tuning=True,
        features_held_fixed_for_all_tuning_folds_and_candidates=True,SFS_refitted_inside_parameter_CV=False,
        best_params=points[best],best_candidate_index=best,inner_cv_mse=float(scores.mean(axis=0)[best]),
        candidate_fold_CV_MSE=scores.tolist(),candidate_mean_CV_MSE=scores.mean(axis=0).tolist(),tuning_folds=folds,
        member_validation_prediction=validation_prediction.tolist(),member_validation_targets_passed_to_fitter=False,
        outer_test_passed_to_fitter=False,internal_CV_is_not_independent_accuracy=True,elapsed_seconds=time.monotonic()-started,host=b.host(),utc=b.now())
    dump(path,dict(format='D2_native_KRR_member_with_SFS_and_training_audit_v1',signature=signature,model=model,audit=audit,selection=selection))
    return model,audit


def independent_weights(P,y):
    mask=np.isfinite(P)
    assert (mask.sum(axis=0)==7).all()
    risks=np.array([np.mean((P[mask[:,j],j]-y[mask[:,j]])**2) for j in range(20)])
    inverse=1/(risks+1e-6)
    inverse/=inverse.sum()
    u,v,truth=[],[],[]
    for i in np.flatnonzero(mask.any(axis=1)):
        js=np.flatnonzero(mask[i])
        risk=[]
        for j in js:
            other=np.flatnonzero(mask[:,j])
            other=other[other!=i]
            risk.append(np.mean((P[other,j]-y[other])**2))
        weights=1/(np.array(risk)+1e-6)
        u.append(P[i,js].mean())
        v.append(P[i,js]@weights/weights.sum())
        truth.append(y[i])
    u,v,truth=map(np.asarray,(u,v,truth))
    delta=v-u
    trust=float(np.clip(delta@(truth-u)/(delta@delta),0,1)) if delta@delta>0 else 0.
    return (1-trust)/20+trust*inverse


def freeze(index):
    number,level,part,T,target=context(index)
    folder=folder_for(index)
    P=np.full((70,20),np.nan)
    members=[]
    for j,(a,c) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(T)):
        path=folder/f'member_{j:02d}.joblib'
        data=load(path)
        model,audit=data['model'],data['audit']
        assert data['signature']['protocol_sha256']==MANIFEST['protocol_sha256']
        assert audit['fit_compounds']==T.iloc[a].index.tolist() and audit['member_validation_compounds']==T.iloc[c].index.tolist()
        assert set(audit['fit_compounds']+audit['member_validation_compounds']).isdisjoint(part['test_compounds'])
        check_selection(data['selection'],T.iloc[a],target.iloc[a],level)
        points=MANIFEST['protocol']['candidate_grids'][str(level)]
        assert audit['best_params']==points[int(np.argmin(audit['candidate_mean_CV_MSE']))]
        assert model.named_steps['krr'].get_params()==KernelRidge(**audit['best_params']).get_params()
        np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,T.iloc[a].loc[:,audit['features']])
        prediction=model.predict(T.iloc[c].loc[:,audit['features']])
        np.testing.assert_allclose(prediction,audit['member_validation_prediction'],rtol=1e-10,atol=1e-11)
        P[c,j]=prediction
        members.append(dict(member=j,features=audit['features'],checkpoint_path=path.name,checkpoint_sha256=sha(path)))
    weights,learning,_=b.learn_weights(P,target)
    np.testing.assert_allclose(weights,independent_weights(P,target.to_numpy()),rtol=1e-10,atol=1e-11)
    assert not learning['fixed_70_30_error_mix_used']
    for row,w in zip(members,weights):
        row['weight']=float(w)
    path=folder/'ENSEMBLE_FROZEN.json'
    record=dict(kind='D2_native_member_checkpoint_ensemble_v1',method=METHOD,dataset='D2',recursion_order=level,
        training_compounds=T.index.tolist(),members=members,weight_learning=learning,protocol_sha256=MANIFEST['protocol_sha256'],
        member_fit_rows=63,member_validation_rows=7,outer_test_used_in_learning=False,frozen_utc=b.now())
    if path.exists():
        old=read(path)
        for key in ['members','training_compounds','weight_learning','protocol_sha256']:
            assert old[key]==record[key]
    else:
        write(path,record)
    write(OUT/'frozen'/f'task_{index:04d}.json',dict(index=index,split=number,level=level,ensemble_sha256=sha(path),
        protocol_sha256=MANIFEST['protocol_sha256'],host=b.host(),utc=b.now()))


def load_frozen(path):
    path=Path(path)
    frozen=read(path)
    assert frozen['kind']=='D2_native_member_checkpoint_ensemble_v1' and len(frozen['members'])==20
    members=[]
    for member in frozen['members']:
        checkpoint=path.parent/member['checkpoint_path']
        assert sha(checkpoint)==member['checkpoint_sha256']
        data=load(checkpoint)
        assert data['signature']['protocol_sha256']==frozen['protocol_sha256'] and data['audit']['features']==member['features']
        members.append(dict(member=member['member'],features=member['features'],model=data['model'],weight=member['weight']))
    weights=np.array([m['weight'] for m in members])
    assert (weights>=0).all() and np.isfinite(weights).all() and np.isclose(weights.sum(),1)
    required=list(dict.fromkeys(n for m in members for n in m['features']))
    return dict(format_version=1,dataset='D2',recursion_order=frozen['recursion_order'],training_compounds=frozen['training_compounds'],
        required_features=required,members=members,protocol=dict(design=METHOD))


def run_task(index):
    try:
        with b.locked(OUT/'task_locks'/f'task_{index:04d}.lock',blocking=False) as guard:
            if guard is None:
                return None
            if (OUT/'frozen'/f'task_{index:04d}.json').exists():
                return index
            number,level,part,T,target=context(index)
            for j,(a,c) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(T)):
                if (OUT/'STOP_REQUESTED.json').exists():
                    raise RuntimeError('User stop requested')
                write(OUT/'worker_status'/f'{b.host()}_{os.getpid()}.json',dict(level=level,split=number,member=j,stage='SFS63_then_fixed_feature_KRR_tuning',utc=b.now()))
                member_fit(index,j,T.iloc[a],target.iloc[a],T.iloc[c])
            freeze(index)
            print('ENSEMBLE_FROZEN',b.host(),level,number,flush=True)
            return index
    except Exception:
        write(OUT/f'errors/task_{index:04d}_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),host=b.host(),utc=b.now()))
        raise


class Capacity:
    def __init__(self):
        self.previous=None
        self.last={}

    def allowed(self):
        values=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))
        ticks=(sum(values[:8]),values[3]+values[4])
        if self.previous is None:
            self.previous=ticks
            time.sleep(.25)
            return self.allowed()
        total=ticks[0]-self.previous[0]
        idle=ticks[1]-self.previous[1]
        self.previous=ticks
        busy=1-idle/total if total else 1.
        cpus=len(os.sched_getaffinity(0))
        load=os.getloadavg()[0]
        memory=next(int(v.split()[1]) for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:'))/2**20
        self.last=dict(host=b.host(),busy=busy,load1=load,cpus=cpus,available_RAM_GiB=memory)
        return busy<.75 and load<.9*cpus and memory>4


def claim():
    with b.locked(OUT/'queue.lock'):
        queue=read(OUT/'queue.json')
        index=queue['next_index']
        if index<1350:
            write(OUT/'queue.json',dict(next_index=index+1))
            return index
    return None


def worker(workers):
    assert 1<=workers<=8 and read(OUT/'PREFLIGHT_PASSED.json')['passed']
    with b.locked(OUT/f'{b.host()}.master.lock',blocking=False) as guard:
        assert guard is not None,'Host coordinator already running'
        capacity=Capacity()
        active={}
        done=0
        exhausted=False
        last=0
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(OUT,)) as pool:
            while active or not exhausted:
                if (OUT/'STOP_REQUESTED.json').exists():
                    return
                if capacity.allowed():
                    while len(active)<workers and not exhausted:
                        index=claim()
                        if index is None:
                            exhausted=True
                            break
                        if (OUT/'frozen'/f'task_{index:04d}.json').exists():
                            continue
                        active[pool.submit(run_task,index)]=index
                if active:
                    finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                        active.pop(future)
                        done+=1
                elif not exhausted:
                    time.sleep(3)
                if time.monotonic()-last>10:
                    write(OUT/'host_status'/f'{b.host()}.json',dict(stage='fitting',pid=os.getpid(),active_workers=len(active),
                        completed_tasks_this_master=done,capacity=capacity.last,utc=b.now()))
                    print('HOST_PROGRESS',b.host(),done,len(active),flush=True)
                    last=time.monotonic()
        write(OUT/'host_status'/f'{b.host()}.json',dict(stage='finished_host_queue',pid=os.getpid(),completed_tasks_this_master=done,utc=b.now()))


def kernel(A,B,p):
    gamma=p.get('gamma')
    if gamma is None:
        gamma=1/A.shape[1]
    return np.exp(-gamma*((A*A).sum(axis=1)[:,None]+(B*B).sum(axis=1)[None,:]-2*A@B.T).clip(0)) if p['kernel']=='rbf' else (gamma*(A@B.T)+p.get('coef0',1))**p.get('degree',3)


def independent_member_check(index,j,T,target,own_X,record):
    model,audit,selection=record['model'],record['audit'],record['selection']
    level=index%9
    expected=dict(protocol_sha256=MANIFEST['protocol_sha256'],training_data_sha256=b.fingerprint(T,target),
        validation_descriptors_sha256=b.descriptor_hash(own_X),outer_split=index//9,level=level,member=j)
    assert record['signature']==expected
    assert audit['fit_compounds']==T.index.tolist() and audit['member_validation_compounds']==own_X.index.tolist()
    check_selection(selection,T,target,level)
    names=audit['features']
    assert names==selection['features']
    values=T.loc[:,names].to_numpy()
    targets=target.to_numpy()
    np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,values)
    points=MANIFEST['protocol']['candidate_grids'][str(level)]
    scores=np.asarray(audit['candidate_fold_CV_MSE'])
    assert scores.shape==(10,25)
    np.testing.assert_allclose(scores.mean(axis=0),audit['candidate_mean_CV_MSE'],rtol=1e-12,atol=1e-12)
    best=int(np.argmin(scores.mean(axis=0)))
    p=audit['best_params']
    assert p==points[best] and best==audit['best_candidate_index']
    assert model.named_steps['krr'].get_params()==KernelRidge(**p).get_params() and model.named_steps['scale']=='passthrough'
    G=kernel(values,values,p)
    tuning_difference=0.
    for k,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        assert audit['tuning_folds'][k]==dict(fold=k,fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist())
        regularized=G[np.ix_(a,a)].copy()
        regularized.flat[::len(a)+1]+=p['alpha']
        dual=np.linalg.solve(regularized,targets[a])
        score=float(np.mean((G[np.ix_(c,a)]@dual-targets[c])**2))
        np.testing.assert_allclose(score,scores[k,best],rtol=1e-7,atol=1e-9)
        tuning_difference=max(tuning_difference,abs(score-scores[k,best]))
    default=fast_sfs.DEFAULT_POINT
    Gs=kernel(values,values,default)
    selection_losses=[]
    for a,c in KFold(10,shuffle=True,random_state=42).split(T):
        regularized=Gs[np.ix_(a,a)].copy()
        regularized.flat[::len(a)+1]+=1.
        dual=np.linalg.solve(regularized,targets[a])
        selection_losses.append(np.mean((Gs[np.ix_(c,a)]@dual-targets[c])**2))
    np.testing.assert_allclose(np.mean(selection_losses),selection['sfs_cv_mse'],rtol=1e-7,atol=1e-9)
    regularized=G.copy()
    regularized.flat[::len(T)+1]+=p['alpha']
    dual=np.linalg.solve(regularized,targets)
    independent=kernel(own_X.loc[:,names].to_numpy(),values,p)@dual
    native=model.predict(own_X.loc[:,names])
    np.testing.assert_allclose(independent,native,rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(native,audit['member_validation_prediction'],rtol=1e-10,atol=1e-11)
    return native,dict(independent_tuning_winner_fold_scores=10,independent_selected_SFS_fold_predictions=10,
        maximum_tuning_score_difference=tuning_difference,maximum_final_prediction_difference=float(np.max(abs(independent-native))),
        SFS_seconds=selection['execution'].get('seconds_including_direct_verification',selection['execution']['seconds']),
        SFS_direct_fallback=selection['execution']['algebraic_CV_verification']['full_search_direct_fallback'],selected_features=len(names))


def assess(index):
    assert (OUT/'ALL_1350_ENSEMBLES_FROZEN.json').exists()
    done=OUT/'completed'/f'task_{index:04d}.json'
    folder=folder_for(index)
    if done.exists():
        old=read(done)
        assert old['protocol_sha256']==MANIFEST['protocol_sha256']
        for name,digest in old['artifact_sha256'].items():
            assert sha(folder/name)==digest
        return index
    try:
        number,level,part,T,target=context(index)
        path=folder/'ENSEMBLE_FROZEN.json'
        barrier=read(OUT/'ALL_1350_ENSEMBLES_FROZEN.json')
        assert sha(path)==barrier['ensemble_sha256'][str(index)]
        frozen=read(path)
        assert frozen['training_compounds']==T.index.tolist() and frozen['protocol_sha256']==MANIFEST['protocol_sha256']
        P=np.full((70,20),np.nan)
        checks=[]
        with threadpool_limits(1),patch.object(KernelRidge,'fit',side_effect=AssertionError('No assessment fitting')),patch.object(SequentialFeatureSelector,'fit',side_effect=AssertionError('No assessment SFS')):
            for j,(a,c) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(T)):
                member=frozen['members'][j]
                checkpoint=folder/member['checkpoint_path']
                assert sha(checkpoint)==member['checkpoint_sha256']
                record=load(checkpoint)
                assert member['features']==record['audit']['features']
                P[c,j],check=independent_member_check(index,j,T.iloc[a],target.iloc[a],T.iloc[c],record)
                checks.append(check)
            weights=independent_weights(P,target.to_numpy())
            np.testing.assert_allclose(weights,[v['weight'] for v in frozen['members']],rtol=1e-10,atol=1e-11)
            assert frozen['weight_learning']['fixed_70_30_error_mix_used'] is False
            bundle=load_frozen(path)
            rows=[]
            for label,ids in [('Train',part['training_compounds']),('Test',part['test_compounds'])]:
                features=X.loc[ids]
                prediction,components=b.predict_ensemble(bundle,features)
                direct=np.column_stack([v['model'].predict(features.loc[:,v['features']]) for v in bundle['members']])
                np.testing.assert_allclose(direct,components.to_numpy(),rtol=1e-10,atol=1e-11)
                np.testing.assert_allclose(direct@weights,prediction.predicted_energy_diff_eV,rtol=1e-10,atol=1e-11)
                frame=pd.DataFrame(dict(reference_eV=Y.loc[ids],prediction_eV=prediction.predicted_energy_diff_eV.to_numpy()),index=ids)
                csv_save(folder/(label+'_predictions.csv'),frame)
                rows.append(dict(level=level,split=number,partition=label.lower(),**scalar_metrics(frame)))
                if label=='Test':
                    csv_save(folder/'Test_member_predictions.csv',components)
        assert sha(path)==barrier['ensemble_sha256'][str(index)]
        result=dict(index=index,level=level,split=number,protocol_sha256=MANIFEST['protocol_sha256'],rows=rows,
            member_checks=checks,weights_independently_rebuilt=True,saved_descriptor_only_inference_verified=True,fixed70_30_used=False,
            artifact_sha256={name:sha(folder/name) for name in ['Train_predictions.csv','Test_predictions.csv','Test_member_predictions.csv']},utc=b.now())
        write(folder/'RESULT.json',result)
        write(done,result)
        return index
    except Exception:
        write(OUT/f'errors/assessment_{index:04d}_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),host=b.host(),utc=b.now()))
        raise


def scalar_metrics(frame):
    y=[float(v) for v in frame.reference_eV]
    p=[float(v) for v in frame.prediction_eV]
    errors=[a-c for a,c in zip(y,p)]
    mean=statistics.mean(y)
    return dict(MAE=statistics.mean(abs(v) for v in errors),RMSE=math.sqrt(statistics.mean(v*v for v in errors)),
        R2=1-sum(v*v for v in errors)/sum((v-mean)**2 for v in y),MaxAE=max(abs(v) for v in errors))


def preflight():
    assert b.host()=='ancona'
    selectors={}
    comparisons=[]
    for level in [0,4,8]:
        _,_,part,T,target=context(level)
        a,c=next(ShuffleSplit(20,test_size=.1,random_state=42).split(T))
        fit,yt=T.iloc[a],target.iloc[a]
        config=b.OrderConfig(recursion_order=level,selection_jobs=1)
        selected=algebraic_sfs.select_features(fit,yt,config)
        direct=fast_sfs.select_features(fit,yt,config)
        check_selection(selected,fit,yt,level)
        assert selected['features']==direct['features']
        assert [v['features'] for v in selected['best_subset_at_each_size']]==[v['features'] for v in direct['best_subset_at_each_size']]
        np.testing.assert_allclose([v['cv_mse'] for v in selected['best_subset_at_each_size']],[v['cv_mse'] for v in direct['best_subset_at_each_size']],rtol=1e-8,atol=1e-10)
        maximum=0.
        for item in selected['best_subset_at_each_size']:
            arrays=fit.loc[:,item['features']].to_numpy()
            losses=[]
            for aa,cc in KFold(10,shuffle=True,random_state=42).split(fit):
                model=KernelRidge(**fast_sfs.DEFAULT_POINT).fit(arrays[aa],yt.to_numpy()[aa])
                losses.append(np.mean((model.predict(arrays[cc])-yt.to_numpy()[cc])**2))
            score=float(np.mean(losses))
            np.testing.assert_allclose(score,item['cv_mse'],rtol=1e-8,atol=1e-10)
            maximum=max(maximum,abs(score-item['cv_mse']))
        selectors[level]=selected
        comparisons.append(dict(level=level,fitting_rows=63,candidate_features=len(fit.columns),same_complete_feature_path=True,
            all_path_scores_checked_with_native_KRR=True,maximum_native_score_difference=maximum,
            SFS_seconds=selected['execution']['seconds_including_direct_verification'],direct_search_seconds=direct['execution']['seconds']))
        print('SFS_PREFLIGHT',json.dumps(comparisons[-1]),flush=True)
        write(OUT/'PREFLIGHT_PROGRESS.json',dict(stage='SFS equivalence',comparisons=comparisons,utc=b.now()))
    checks=[]
    for level in LEVELS:
        _,_,part,T,target=context(level)
        a,c=next(ShuffleSplit(20,test_size=.1,random_state=42).split(T))
        model,audit=member_fit(level,0,T.iloc[a],target.iloc[a],T.iloc[c],selection_override=selectors.get(level))
        names=audit['features']
        grid=[{key:[value] for key,value in p.items()} for p in MANIFEST['protocol']['candidate_grids'][str(level)]]
        folds=list(ShuffleSplit(10,test_size=.2,random_state=42).split(a))
        reference=GridSearchCV(KernelRidge(),grid,scoring='neg_mean_squared_error',cv=folds,error_score='raise').fit(T.iloc[a].loc[:,names].to_numpy(),target.iloc[a].to_numpy())
        np.testing.assert_allclose(-reference.cv_results_['mean_test_score'],audit['candidate_mean_CV_MSE'],rtol=1e-9,atol=1e-11)
        assert reference.best_params_==audit['best_params']
        np.testing.assert_allclose(reference.best_estimator_.dual_coef_,model.named_steps['krr'].dual_coef_,rtol=1e-9,atol=1e-10)
        record=load(folder_for(level)/'member_00.joblib')
        _,independent=independent_member_check(level,0,T.iloc[a],target.iloc[a],T.iloc[c],record)
        checks.append(dict(level=level,all25_original_grid_scores_match_native_GridSearchCV=True,best_parameters_and_refit_match=True,independent=independent))
        print('MEMBER_PREFLIGHT',level,'PASSED',flush=True)
    run_task(0)
    frozen=folder_for(0)/'ENSEMBLE_FROZEN.json'
    part=MANIFEST['protocol']['partitions'][0]
    descriptors=X.loc[part['training_compounds'][:7]]
    csv_save(OUT/'PREFLIGHT_descriptors.csv',descriptors)
    bundle=load_frozen(frozen)
    before,_=b.predict_ensemble(bundle,descriptors)
    import subprocess
    subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--stage','predict','--model',str(frozen),
        '--input',str(OUT/'PREFLIGHT_descriptors.csv'),'--prediction-output',str(OUT/'PREFLIGHT_fresh_predictions.csv')],check=True)
    after=pd.read_csv(OUT/'PREFLIGHT_fresh_predictions.csv',index_col=0)
    np.testing.assert_allclose(before.predicted_energy_diff_eV,after.predicted_energy_diff_eV,rtol=1e-9,atol=1e-10)
    write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,protocol_sha256=MANIFEST['protocol_sha256'],SFS_complete_search_comparisons=comparisons,
        all_nine_native_grid_checks=checks,full20_member_ensemble_verified=True,fresh_process_descriptor_only_inference_verified=True,
        scientific_preflight_members_reused=True,outer_test_assessed=False,accuracy_gate_used=False,utc=b.now()))
    print('PREFLIGHT_PASSED',flush=True)


def report():
    rows,checks=[],[]
    for index in range(1350):
        result=read(OUT/'completed'/f'task_{index:04d}.json')
        assert result['protocol_sha256']==MANIFEST['protocol_sha256']
        folder=folder_for(index)
        for name,digest in result['artifact_sha256'].items():
            assert sha(folder/name)==digest
        checks.extend(result['member_checks'])
        for row in result['rows']:
            frame=pd.read_csv(folder/('Train_predictions.csv' if row['partition']=='train' else 'Test_predictions.csv'),index_col=0)
            part=MANIFEST['protocol']['partitions'][row['split']]
            assert frame.index.tolist()==part['training_compounds' if row['partition']=='train' else 'test_compounds']
            for key,value in scalar_metrics(frame).items():
                assert math.isclose(value,row[key],rel_tol=1e-10,abs_tol=1e-11)
            rows.append(row)
    assert len(rows)==2700 and len(checks)==27000
    raw_scores=pd.DataFrame(rows)
    atomic(OUT/'PER_SPLIT_METRICS.csv',raw_scores.to_csv(index=False).encode())
    table=[]
    for level in LEVELS:
        for partition in ('train','test'):
            data=raw_scores[(raw_scores.level==level)&(raw_scores.partition==partition)]
            assert len(data)==150 and sorted(data.split)==list(range(150))
            row=dict(level=level,feature_set='AtomF' if level==0 else f'AtomF+Rec{level}',partition=partition,method=METHOD,outer_splits=150)
            for key in METRICS:
                values=data[key].tolist()
                row[key+'_mean']=statistics.mean(values)
                row[key+'_std']=statistics.pstdev(values)
                np.testing.assert_allclose([row[key+'_mean'],row[key+'_std']],[data[key].mean(),data[key].std(ddof=0)],rtol=1e-10,atol=1e-11)
            row.update(maximum_split_MAE=float(data.MAE.max()),maximum_split_RMSE=float(data.RMSE.max()),
                maximum_individual_error=float(data.MaxAE.max()),negative_R2_splits=int((data.R2<0).sum()))
            table.append(row)
            paper=pd.read_csv(paper_path(level)).set_index('Set').loc[partition.capitalize()]
            old={key:None for key in row}
            old.update(level=level,feature_set=row['feature_set'],partition=partition,method='paper_global_SFS_70_30_reference',outer_splits=150,
                maximum_split_MAE=float(paper.Max_MAE),maximum_split_RMSE=float(paper.Max_RMSE))
            for key in ('MAE','RMSE','R2'):
                for suffix in ('_mean','_std'):
                    old[key+suffix]=float(paper[key+suffix])
            table.append(old)
    frame=pd.DataFrame(table)
    atomic(OUT/'ALL_PAPER_METRICS_COMPARISON.csv',frame.to_csv(index=False).encode())
    changes=[]
    for level in LEVELS:
        for partition in ('train','test'):
            new=next(v for v in table if v['level']==level and v['partition']==partition and v['method']==METHOD)
            old=next(v for v in table if v['level']==level and v['partition']==partition and v['method']!=METHOD)
            row=dict(level=level,partition=partition,MAE_change_percent=100*(new['MAE_mean']/old['MAE_mean']-1),
                RMSE_change_percent=100*(new['RMSE_mean']/old['RMSE_mean']-1),R2_change=new['R2_mean']-old['R2_mean'],
                maximum_split_MAE_change=new['maximum_split_MAE']-old['maximum_split_MAE'],
                maximum_split_RMSE_change=new['maximum_split_RMSE']-old['maximum_split_RMSE'])
            changes.append(row)
    atomic(OUT/'CHANGES_VS_PAPER.csv',pd.DataFrame(changes).to_csv(index=False).encode())
    assert sources()==MANIFEST['protocol']['source_sha256']
    proof=dict(passed=True,ensembles=1350,native_members=27000,all_nine_levels_all150_splits=True,all_member63_own7_outer8_boundaries_verified=True,
        all_original_D2_grids_and_CV_argmin_verified=True,all_native_parameters_and_fit_matrices_verified=True,
        independent_tuning_winner_fold_scores=sum(v['independent_tuning_winner_fold_scores'] for v in checks),
        independent_selected_SFS_fold_predictions=sum(v['independent_selected_SFS_fold_predictions'] for v in checks),
        maximum_independent_tuning_score_difference=max(v['maximum_tuning_score_difference'] for v in checks),
        maximum_independent_final_prediction_difference=max(v['maximum_final_prediction_difference'] for v in checks),
        all1350_weight_vectors_independently_recomputed=True,all_saved_descriptor_only_inference_verified=True,
        all2700_metric_groups_and_all_summary_measures_verified=True,all_source_hashes_unchanged=True,
        SFS_direct_fallbacks=sum(v['SFS_direct_fallback'] for v in checks),fixed70_30_used=False,
        global_exclusions_fixed_before_this_run=['BN','C2','LiBr','LiCl'],automatic_adoption_or_order_selection=False,utc=b.now())
    assert proof['independent_tuning_winner_fold_scores']==proof['independent_selected_SFS_fold_predictions']==270000
    write(OUT/'INDEPENDENT_ALL1350_AUDIT.json',proof)
    lines=['D2 ALL NINE LEVELS COMPLETE:150 original splits each,27000 native KRR members.','',
        '78 ->70 outer training +8 outer test. Each of20 members:63 fitting +7 weight-validation.',
        'One default-polynomial CV10 floating SFS before fixed-feature tuning;original25-point D2 grids,10 tuning50/13 splits,then final63 fit.',
        'Same validation-learned individual inverse-MSE/equal-weight shrinkage as the completed D1 workflow. No70/30,no matched-SFS rerun,no scaling.',
        'All1350 weighted ensembles frozen before outer assessment. All adverse errors and negativeR2 retained. No outer-test-based choice of recursion order or settings.',
        'D2 uses the paper fixed78-compound subset;these results do not independently validate the historical global exclusion ofBN,C2,LiBr,LiCl.',
        'Errors:eV. Split means and populationSD across150 overlapping splits are descriptive,not confidence intervals.',
        'Every saved paper metric is compared. Unsaved paper MaxAE and negativeR2 counts remain blank,not zero.','',frame.to_string(index=False),'',pd.DataFrame(changes).to_string(index=False)]
    atomic(OUT/'FINAL_COMPARISON.txt',('\n'.join(lines)+'\n').encode())
    plot(table)
    manifest=read(OUT/'run_manifest.json')
    manifest.update(status='complete',finished_utc=b.now(),completed_ensembles=1350,completed_native_members=27000,independent_audit_passed=True)
    write(OUT/'run_manifest.json',manifest)
    write(OUT/'RESULTS_READY.json',proof)
    write(OUT/'progress.json',dict(stage='complete',completed_members=27000,completed_ensembles=1350,assessed_ensembles=1350,utc=b.now()))
    print('\n'.join(lines),flush=True)


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['AtomF']+[f'Rec{level}' for level in range(1,9)]
    for partition in ('train','test'):
        figure,axes=plt.subplots(2,3,figsize=(15,8))
        panels=[('MAE_mean','Mean MAE (eV)'),('RMSE_mean','Mean RMSE (eV)'),('R2_mean','Mean R²'),
            ('maximum_split_MAE','Maximum split MAE (eV)'),('maximum_split_RMSE','Maximum split RMSE (eV)'),
            ('maximum_individual_error','Worst individual error (eV)')]
        for ax,(key,title) in zip(axes.flat,panels):
            for method,label,color in [('paper_global_SFS_70_30_reference','Paper','#6f4e7c'),(METHOD,'Corrected SFS before tuning','#0072b2')]:
                data=[next(v for v in table if v['level']==level and v['partition']==partition and v['method']==method) for level in LEVELS]
                values=[v[key] if v[key] is not None else float('nan') for v in data]
                ax.plot(range(9),values,'o-',label=label,color=color)
            ax.set_xticks(range(9),labels,rotation=35)
            ax.set_title(title)
            ax.grid(alpha=.2)
        axes[0,0].legend()
        figure.suptitle(f'D2:all9 feature levels,150 original splits each,{partition} metrics\nSame original D2 grids and20-member architecture;member-specific SFS63 before tuning;validation-learned weights.')
        figure.tight_layout(rect=(0,0,1,.91))
        figure.savefig(OUT/f'{partition.upper()}_METRICS_COMPARISON.png',dpi=180)
        figure.savefig(OUT/f'{partition.upper()}_METRICS_COMPARISON.pdf')
        plt.close(figure)


def finalize(workers):
    assert b.host()=='ancona' and 1<=workers<=8
    with b.locked(OUT/'finalizer.lock',blocking=False) as guard:
        assert guard is not None,'Finalizer already running'
        manifest=read(OUT/'run_manifest.json')
        manifest.update(status='running',started_utc=manifest.get('started_utc',b.now()),finalizer_pid=os.getpid())
        write(OUT/'run_manifest.json',manifest)
        while True:
            if (OUT/'STOP_REQUESTED.json').exists():
                return
            if list((OUT/'errors').glob('*.json')):
                raise RuntimeError('A recorded calculation error requires inspection')
            frozen=list((OUT/'frozen').glob('task_*.json'))
            members=list(OUT.glob('level_*/split_*/member_*.joblib'))
            counts=Counter(int(p.parent.parent.name.split('_')[1]) for p in members)
            write(OUT/'progress.json',dict(stage='SFS63_and_original_KRR_tuning',completed_members=len(members),expected_members=27000,
                completed_ensembles=len(frozen),expected_ensembles=1350,member_counts_by_level=dict(counts),utc=b.now()))
            if len(frozen)==1350:
                assert len(members)==27000
                break
            time.sleep(20)
        barrier=OUT/'ALL_1350_ENSEMBLES_FROZEN.json'
        if not barrier.exists():
            digests={}
            for index in range(1350):
                marker=read(OUT/'frozen'/f'task_{index:04d}.json')
                assert marker['protocol_sha256']==MANIFEST['protocol_sha256']
                assert marker['ensemble_sha256']==sha(folder_for(index)/'ENSEMBLE_FROZEN.json')
                digests[str(index)]=marker['ensemble_sha256']
            write(barrier,dict(ensembles=1350,members=27000,ensemble_sha256=digests,protocol_sha256=MANIFEST['protocol_sha256'],utc=b.now()))
        todo=list(range(1350))
        active={}
        done=0
        last=0
        capacity=Capacity()
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(OUT,)) as pool:
            while todo or active:
                if (OUT/'STOP_REQUESTED.json').exists():
                    return
                if capacity.allowed():
                    while todo and len(active)<workers:
                        index=todo.pop(0)
                        active[pool.submit(assess,index)]=index
                if active:
                    finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                        active.pop(future)
                        done+=1
                else:
                    time.sleep(3)
                if time.monotonic()-last>10:
                    write(OUT/'progress.json',dict(stage='independent_audit_and_outer_assessment',completed_members=27000,completed_ensembles=1350,
                        assessed_ensembles=done,expected_ensembles=1350,active_workers=len(active),capacity=capacity.last,utc=b.now()))
                    print('AUDITED_ASSESSED',done,'/1350',flush=True)
                    last=time.monotonic()
        report()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','preflight','worker','finalize','predict'],required=True)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--prediction-output',type=Path)
    args=parser.parse_args()
    if args.stage=='predict':
        assert args.model and args.input and args.prediction_output
        assert not args.prediction_output.exists(),'Prediction output exists'
        data=pd.read_csv(args.input,index_col=0)
        with threadpool_limits(1):
            prediction,_=b.predict_ensemble(load_frozen(args.model),data)
        csv_save(args.prediction_output,prediction)
        print('Predicted',len(prediction),'compounds without fitting',flush=True)
    else:
        b.host()
        os.nice(10)
        try:
            if args.stage=='prepare':
                prepare(args.output)
            else:
                init(args.output)
                if args.stage=='preflight':
                    preflight()
                elif args.stage=='worker':
                    worker(args.workers)
                else:
                    finalize(args.workers)
        except Exception:
            write(args.output/f'{args.stage.upper()}_FAILED.json',dict(traceback=traceback.format_exc(),host=b.host(),utc=b.now()))
            raise
