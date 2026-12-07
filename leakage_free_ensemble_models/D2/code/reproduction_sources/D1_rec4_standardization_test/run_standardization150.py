"""D1 Rec4:fold-local feature standardization with unchanged SFS65 lists,all150 splits."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
from unittest.mock import patch
import argparse,gzip,hashlib,importlib.metadata,json,multiprocessing as mp,os,sys,time,traceback
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/octet_standardization_mpl')
sys.path.insert(0,'/home/users/kumarrn7/2025_octetbinaryiesml/D1_rec4_sfs65_parameter_test')
import run_sfs65_parameter_test as s
import joblib,numpy as np,pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model._ridge import _solve_cholesky_kernel
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.model_selection import GridSearchCV,ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=Path('/home/storage/kumarrn7/octet_binaries_ml/d1_rec4_standardization150_20261103')
STD21='standardized_original21'
STD165='standardized_expanded165'
RAW21='raw_original21_control'
RAW165='raw_expanded165_control'
PAPER='paper_global_SFS_70_30_reference'
ARMS=(STD21,STD165)
POINTS=s.POINTS
INDICES={STD21:s.INDICES[s.CONTROL],STD165:s.INDICES[s.EXPANDED]}
MANIFEST=None


def sources():
    files=[Path(__file__).resolve(),Path(s.__file__),Path(s.b.__file__),
        s.REPO/'Notebooks/nested_cv/nested_krr.py',s.b.SOURCE/'validation_weight_shrinkage.py',
        s.b.SOURCE/'predict_level_trial.py',s.REPO/'D1_best_model_test/predict_ensemble.py',
        s.REPO/'data/all_atomic_features.csv',s.REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',
        s.DEFAULT_OUT/'run_manifest.json',s.DEFAULT_OUT/'SOURCE_INDEX.json.gz',s.DEFAULT_OUT/'RESULTS_READY.json',
        s.BASE/'run_manifest.json',s.BASE/'ALL_1350_VERIFIED.json',s.PAPER,s.PAPER_METRICS]
    return {str(p):s.sha(p) for p in files}


def prepare():
    s.init(s.DEFAULT_OUT);assert s.read(s.DEFAULT_OUT/'RESULTS_READY.json')['passed']
    protocol=dict(authorization='User explicitly approved feature standardization. Rec4,all150 original splits,original20-member ensemble and learned-weight rule;cached SFS65 lists retained.',
        dataset='D1',compounds=82,level=4,outer_splits=150,outer_training_rows=73,outer_test_rows=9,
        members_per_split=20,member_fitting_rows=65,member_weight_validation_rows=8,
        partitions=s.MANIFEST['protocol']['partitions'],full_data_sha256=s.MANIFEST['protocol']['full_data_sha256'],
        primary=STD21,arms=list(ARMS),points=POINTS,arm_indices=INDICES,
        grids='Original21 and existing expanded165 grids,each matched to its saved unscaled control. No new optimizer or new parameter values.',
        feature_selection='Reuse exact source SFS65 selected names/order. SFS was on raw descriptors. Standardization is applied AFTER that fixed selection. No newSFS.',
        preprocessing='Unchanged median imputer then StandardScaler(with_mean=True,with_std=True),then native KRR. All current selected input values finite;imputation has no effect. Do not scale targets.',
        tuning='Original ten ShuffleSplit52/13,seed42. For each fold,fit imputer/scaler on52 only and transform13. Recompute ALL scaled candidate losses. Never reuse raw CV losses for scaled choices. Select minimum mean MSE;original grid order breaks exact ties.',
        final_fit='Fit fresh imputer,StandardScaler and chosen native KRR on all65 using same selected feature list. Persist the complete pipeline for future inference. Own8 and outer9 excluded from every preprocessing fit.',
        weights='Same validation-learned individual inverse own8-MSE shrinkage toward equal weights;relearn numerical weights for each scaled ensemble. No70/30,no kernel groups,intercept or extra prediction layer.',
        execution='Precompute native sklearn preprocessing separately on each52-row fold,then reuse kernel matrices across alpha settings with sklearn actual Cholesky solver. Full native pipeline GridSearchCV checks all1650 scores at each of3 source members.',
        audit='Reconstruct fold scaler statistics from52 input rows,verify final scaler65 statistics and transformed fit matrix,replay selected pipeline CV fits and independent final KRR equations,own8 forecasts,weights and metrics. No fit calls during descriptor-only inference.',
        assessment='Freeze all300 new weighted ensembles across150 original splits before any outer-target assessment. Report both scaled grids,matched raw21/raw165 and paper,all metrics. No accuracy-based stopping or automatic adoption.',
        interpretation='Prespecified development comparison on previously exposed partitions. Parameter CV remains conditional on source SFS65;it is not independent accuracy. Outer9 assesses each complete fixed procedure.',
        source_protocol_sha256=s.MANIFEST['protocol_sha256'],source_sha256=sources(),
        versions={p:importlib.metadata.version(p) for p in s.b.PACKAGES},
        resources=dict(host='ancona',workers=4,BLAS_threads=1,nice=15,load_limit_fraction=.75,minimum_available_RAM_GiB=4),
        references=['https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html',
            'https://scikit-learn.org/1.6/modules/generated/sklearn.pipeline.Pipeline.html'])
    digest=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (OUT/'run_manifest.json').exists():assert s.read(OUT/'run_manifest.json')['protocol']==protocol
    else:s.write(OUT/'run_manifest.json',dict(protocol=protocol,protocol_sha256=digest,status='prepared',created_utc=s.b.now()))
    for path in protocol['source_sha256']:
        if Path(path).suffix=='.py':s.atomic(OUT/'source_snapshot'/Path(path).name,Path(path).read_bytes())
    s.atomic(OUT/'PROTOCOL.txt',(json.dumps(protocol,indent=2)+'\n').encode())
    print('PREPARED_STANDARDIZATION150',digest,flush=True)


def init():
    global MANIFEST
    s.init(s.DEFAULT_OUT);MANIFEST=s.read(OUT/'run_manifest.json')
    assert sources()==MANIFEST['protocol']['source_sha256']
    assert MANIFEST['protocol']['versions']=={p:importlib.metadata.version(p) for p in s.b.PACKAGES}


def packed_write(path,value):
    s.atomic(path,gzip.compress(json.dumps(value,allow_nan=False,separators=(',',':')).encode(),compresslevel=6,mtime=0))


def packed_read(path):return json.loads(gzip.decompress(Path(path).read_bytes()))


def check_scaler(prep,frame,expected_rows):
    assert len(frame)==expected_rows and np.isfinite(frame.to_numpy()).all()
    imputer=prep.named_steps['imputer'];scaler=prep.named_steps['scale']
    assert isinstance(scaler,StandardScaler) and scaler.with_mean and scaler.with_std
    assert int(scaler.n_samples_seen_)==expected_rows and scaler.n_features_in_==len(frame.columns)
    A=imputer.transform(frame)
    np.testing.assert_array_equal(A,frame.to_numpy())
    np.testing.assert_allclose(imputer.statistics_,np.median(frame.to_numpy(),axis=0),rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(scaler.mean_,A.mean(axis=0),rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(scaler.var_,A.var(axis=0),rtol=1e-12,atol=1e-13)
    reference=StandardScaler().fit(A)
    np.testing.assert_array_equal(scaler.mean_,reference.mean_)
    np.testing.assert_array_equal(scaler.var_,reference.var_)
    np.testing.assert_array_equal(scaler.scale_,reference.scale_)
    return reference,reference.transform(A)


def parameter_scores(T,target):
    assert len(T)==65 and np.isfinite(T.to_numpy()).all()
    scores=np.empty((10,len(POINTS)));audits=[];groups={}
    for i,p in enumerate(POINTS):
        geometry={k:v for k,v in p.items() if k!='alpha'}
        groups.setdefault(json.dumps(geometry,sort_keys=True),[]).append(i)
    for fold,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
        assert len(a)==52 and len(c)==13
        prep=Pipeline(s.b.make_predictor(POINTS[0],scale=True).steps[:-1])
        A=prep.fit_transform(T.iloc[a],target.iloc[a]);B=prep.transform(T.iloc[c]);y=target.iloc[a].to_numpy();held=target.iloc[c].to_numpy()
        check_scaler(prep,T.iloc[a],52)
        for text,indices in groups.items():
            geometry=json.loads(text);name=geometry.pop('kernel')
            K=pairwise_kernels(A,metric=name,filter_params=True,**geometry)
            cross=pairwise_kernels(B,A,metric=name,filter_params=True,**geometry)
            for i in indices:
                dual=_solve_cholesky_kernel(K.copy(),y[:,None],np.array([POINTS[i]['alpha']]),copy=False).ravel()
                scores[fold,i]=float(np.mean((cross@dual-held)**2))
        scaler=prep.named_steps['scale']
        audits.append(dict(fold=fold,fit_compounds=T.iloc[a].index.tolist(),validation_compounds=T.iloc[c].index.tolist(),
            scaler_samples=52,mean=scaler.mean_.tolist(),var=scaler.var_.tolist(),scale=scaler.scale_.tolist()))
    assert np.isfinite(scores).all()
    return scores,audits


def fit_split(n):
    folder=OUT/f'split_{n:03d}'
    if (folder/'FROZEN.json').exists():
        record=s.read(folder/'FROZEN.json');assert record['protocol_sha256']==MANIFEST['protocol_sha256']
        return n
    start=time.monotonic();part=MANIFEST['protocol']['partitions'][n];pool=part['training_compounds']
    P={arm:np.full((73,20),np.nan) for arm in ARMS};members={arm:[] for arm in ARMS};records=[];all_scores=[]
    with (threadpool_limits(1),patch.object(SequentialFeatureSelector,'fit',side_effect=AssertionError('No new SFS')),
          patch.object(s.b,'select_features',side_effect=AssertionError('No new SFS'))):
        for j in range(20):
            _,fit,own,source,audit=s.context(n,j);names=audit['features']
            T=s.X.loc[fit,names];target=s.Y.loc[fit]
            scores,folds=parameter_scores(T,target);all_scores.append(scores);models={};chosen={}
            for arm in ARMS:
                indices=INDICES[arm];best=indices[int(np.argmin(scores[:,indices].mean(axis=0)))];p=POINTS[best]
                if best not in models:
                    model=s.b.make_predictor(p,scale=True).fit(T,target)
                    _,expected=check_scaler(model,T,65)
                    np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,expected)
                    assert model.named_steps['krr'].get_params()==KernelRidge(**p).get_params()
                    path=folder/f'member_{j:02d}_point_{best:03d}.joblib';s.dump(path,model);models[best]=(model,path)
                model,path=models[best]
                P[arm][pd.Index(pool).get_indexer(own),j]=model.predict(s.X.loc[own,names])
                item=dict(member=j,features=names,params=p,point_index=best,model_path=str(path),model_sha256=s.sha(path))
                members[arm].append(item);chosen[arm]=item
            records.append(dict(member=j,features=names,fit_compounds=fit,own_validation_compounds=own,
                scaler65_fit_compounds=fit,source_folder=str(source),fold_scalers=folds,modes=chosen))
    for arm in ARMS:
        weights,learning,_=s.b.learn_weights(P[arm],s.Y.loc[pool])
        independent,trust=s.b.independent_weights(P[arm],s.Y.loc[pool].to_numpy())
        np.testing.assert_allclose(weights,independent,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(trust,learning['inverse_weight_trust'],rtol=1e-11,atol=1e-12)
        assert not learning['fixed_70_30_error_mix_used'] and not learning['kernel_groups_used']
        for item,value in zip(members[arm],weights):item['weight']=float(value)
        s.write(folder/arm/'ENSEMBLE_FROZEN.json',dict(kind='original_KRR_feature_level_trial',method=arm,dataset='D1',recursion_order=4,
            training_compounds=pool,members=members[arm],weight_learning=learning,protocol_sha256=MANIFEST['protocol_sha256'],
            selected_feature_names_unchanged=True,preprocessing='Median imputer plus StandardScaler;fit65 only;fold scalers fit52 only.',
            outer_test_used_in_learning=False,new_SFS_searches=0,frozen_utc=s.b.now()))
    packed_write(folder/'MEMBER_RECORDS.json.gz',dict(members=records,protocol_sha256=MANIFEST['protocol_sha256']))
    s.save_npz(folder/'TRAINING_SCORES_AND_VALIDATION.npz',candidate_fold_MSE=np.array(all_scores),**P)
    s.write(folder/'FROZEN.json',dict(protocol_sha256=MANIFEST['protocol_sha256'],
        records_sha256=s.sha(folder/'MEMBER_RECORDS.json.gz'),scores_sha256=s.sha(folder/'TRAINING_SCORES_AND_VALIDATION.npz'),
        ensemble_sha256={arm:s.sha(folder/arm/'ENSEMBLE_FROZEN.json') for arm in ARMS},seconds=time.monotonic()-start,utc=s.b.now()))
    print('FROZEN_STANDARDIZED_SPLIT',n,'seconds',time.monotonic()-start,flush=True)
    return n


def native_preflight(n,j):
    _,fit,own,source,audit=s.context(n,j);T=s.X.loc[fit,audit['features']];target=s.Y.loc[fit]
    start=time.monotonic();scores,folds=parameter_scores(T,target);fast_seconds=time.monotonic()-start
    pipeline=s.b.make_predictor(POINTS[0],scale=True)
    grid=[{'krr__'+k:[v] for k,v in p.items()} for p in POINTS]
    cv=GridSearchCV(pipeline,grid,scoring='neg_mean_squared_error',cv=ShuffleSplit(10,test_size=.2,random_state=42),
        n_jobs=1,refit=True,error_score='raise').fit(T,target)
    observed=np.array([-cv.cv_results_[f'split{k}_test_score'] for k in range(10)])
    np.testing.assert_allclose(scores,observed,rtol=1e-9,atol=1e-10)
    for arm in ARMS:
        indices=INDICES[arm]
        assert indices[int(np.argmin(scores[:,indices].mean(axis=0)))]==indices[int(np.argmin(observed[:,indices].mean(axis=0)))]
    check_scaler(cv.best_estimator_,T,65)
    return dict(split=n,member=j,candidate_fold_scores=1650,maximum_difference=float(np.max(abs(scores-observed))),
        both_arm_winners_match=True,fold_scalers_fit52_only=True,final_scaler_fit65_only=True,
        fast_score_seconds=fast_seconds,total_seconds=time.monotonic()-start)


def assess(n):
    assert (OUT/'ALL300_NEW_ENSEMBLES_FROZEN.json').exists()
    folder=OUT/f'split_{n:03d}'
    if (folder/'RESULT.json').exists():
        record=s.read(folder/'RESULT.json')
        for name,digest in record['artifact_sha256'].items():assert s.sha(folder/name)==digest
        return n
    frozen=s.read(folder/'FROZEN.json');assert frozen['protocol_sha256']==MANIFEST['protocol_sha256']
    assert s.sha(folder/'MEMBER_RECORDS.json.gz')==frozen['records_sha256']
    assert s.sha(folder/'TRAINING_SCORES_AND_VALIDATION.npz')==frozen['scores_sha256']
    records=packed_read(folder/'MEMBER_RECORDS.json.gz')['members']
    with np.load(folder/'TRAINING_SCORES_AND_VALIDATION.npz') as data:
        saved_scores=data['candidate_fold_MSE'].copy();savedP={arm:data[arm].copy() for arm in ARMS}
    part=MANIFEST['protocol']['partitions'][n];pool=part['training_compounds']
    P={arm:np.full((73,20),np.nan) for arm in ARMS}
    with (threadpool_limits(1),patch.object(SequentialFeatureSelector,'fit',side_effect=AssertionError('No audit SFS')),
          patch.object(s.b,'select_features',side_effect=AssertionError('No audit SFS'))):
        for j,record in enumerate(records):
            _,fit,own,source,audit=s.context(n,j);names=audit['features'];T=s.X.loc[fit,names];target=s.Y.loc[fit]
            assert record['features']==names and record['fit_compounds']==record['scaler65_fit_compounds']==fit
            assert record['own_validation_compounds']==own
            assert len(record['fold_scalers'])==10
            fold_inputs=[]
            for k,(a,c) in enumerate(ShuffleSplit(10,test_size=.2,random_state=42).split(T)):
                stored=record['fold_scalers'][k]
                assert stored['fit_compounds']==T.iloc[a].index.tolist() and stored['validation_compounds']==T.iloc[c].index.tolist()
                assert stored['scaler_samples']==52
                assert set(stored['fit_compounds']).isdisjoint(stored['validation_compounds']+own+part['test_compounds'])
                prep=Pipeline(s.b.make_predictor(POINTS[0],scale=True).steps[:-1])
                A=prep.fit_transform(T.iloc[a],target.iloc[a]);B=prep.transform(T.iloc[c]);check_scaler(prep,T.iloc[a],52)
                for field,attribute in [('mean','mean_'),('var','var_'),('scale','scale_')]:
                    np.testing.assert_array_equal(stored[field],getattr(prep.named_steps['scale'],attribute))
                fold_inputs.append((A,B,target.iloc[a].to_numpy(),target.iloc[c].to_numpy()))
            for arm in ARMS:
                item=record['modes'][arm];indices=INDICES[arm]
                best=indices[int(np.argmin(saved_scores[j][:,indices].mean(axis=0)))]
                assert item['point_index']==best and item['params']==POINTS[best] and item['features']==names
                assert s.sha(item['model_path'])==item['model_sha256']
                for k,(A,B,y,held) in enumerate(fold_inputs):
                    native=KernelRidge(**item['params']).fit(A,y)
                    loss=float(np.mean((native.predict(B)-held)**2))
                    np.testing.assert_allclose(loss,saved_scores[j,k,best],rtol=1e-9,atol=1e-10)
                model=joblib.load(item['model_path'])
                assert model.named_steps['krr'].get_params()==KernelRidge(**item['params']).get_params()
                reference,expected=check_scaler(model,T,65)
                np.testing.assert_array_equal(model.named_steps['krr'].X_fit_,expected)
                native=KernelRidge(**item['params']).fit(expected,target.to_numpy())
                np.testing.assert_allclose(native.dual_coef_,model.named_steps['krr'].dual_coef_,rtol=1e-8,atol=1e-9)
                own_input=model.named_steps['imputer'].transform(s.X.loc[own,names])
                predicted=native.predict(reference.transform(own_input))
                np.testing.assert_allclose(predicted,model.predict(s.X.loc[own,names]),rtol=1e-8,atol=1e-9)
                P[arm][pd.Index(pool).get_indexer(own),j]=model.predict(s.X.loc[own,names])
        rows=[];files=[]
        from sklearn.impute import SimpleImputer
        with (patch.object(KernelRidge,'fit',side_effect=AssertionError('No KRR fitting during inference')),
              patch.object(StandardScaler,'fit',side_effect=AssertionError('No scaler fitting during inference')),
              patch.object(SimpleImputer,'fit',side_effect=AssertionError('No imputer fitting during inference'))):
            for arm in ARMS:
                path=folder/arm/'ENSEMBLE_FROZEN.json';assert s.sha(path)==frozen['ensemble_sha256'][arm]
                ensemble=s.read(path)
                weights,trust=s.b.independent_weights(P[arm],s.Y.loc[pool].to_numpy())
                np.testing.assert_allclose(weights,[v['weight'] for v in ensemble['members']],rtol=1e-11,atol=1e-12)
                np.testing.assert_allclose(trust,ensemble['weight_learning']['inverse_weight_trust'],rtol=1e-11,atol=1e-12)
                np.testing.assert_allclose(P[arm],savedP[arm],rtol=1e-11,atol=1e-12)
                assert not ensemble['weight_learning']['fixed_70_30_error_mix_used']
                bundle=s.b.load_reference_ensemble(path)
                for label,ids in [('train',pool),('test',part['test_compounds'])]:
                    pred,components=s.b.predict_ensemble(bundle,s.X.loc[ids])
                    frame=pd.DataFrame(dict(reference_eV=s.Y.loc[ids],prediction_eV=pred.predicted_energy_diff_eV.to_numpy()),index=ids)
                    filename=arm+'_'+label+'.csv';files.append(filename)
                    s.atomic(folder/filename,frame.to_csv(index_label='compound').encode())
                    rows.append(dict(split=n,method=arm,partition=label,**s.metric(frame)))
            for label,ids in [('train',pool),('test',part['test_compounds'])]:
                references=[(RAW21,s.BASE/f'level_04/split_{n:03d}'/('Train_predictions.csv' if label=='train' else 'Test_predictions.csv')),
                    (RAW165,s.DEFAULT_OUT/f'split_{n:03d}'/s.EXPANDED/(label+'_predictions.csv'))]
                for method,path in references:
                    frame=pd.read_csv(path,index_col=0);assert frame.index.tolist()==ids
                    np.testing.assert_allclose(frame.reference_eV,s.Y.loc[ids],rtol=1e-10,atol=1e-11)
                    filename=method+'_'+label+'.csv';files.append(filename)
                    s.atomic(folder/filename,frame[['reference_eV','prediction_eV']].to_csv(index_label='compound').encode())
                    rows.append(dict(split=n,method=method,partition=label,**s.metric(frame)))
            paper=pd.read_csv(s.PAPER)
            paper=paper[(paper.method=='historical_global_features_REFERENCE')&(paper.split==n)].set_index('compound').loc[part['test_compounds']]
            np.testing.assert_allclose(paper.reference_eV,s.Y.loc[part['test_compounds']],rtol=1e-10,atol=1e-11)
            filename=PAPER+'_test.csv';files.append(filename)
            s.atomic(folder/filename,paper[['reference_eV','prediction_eV']].to_csv(index_label='compound').encode())
            rows.append(dict(split=n,method=PAPER,partition='test',**s.metric(paper)))
    s.write(folder/'RESULT.json',dict(protocol_sha256=MANIFEST['protocol_sha256'],rows=rows,
        native_final_models_verified=40,native_selected_CV_scores_verified=400,
        fold_scalers52_verified=200,final_scalers65_verified=40,weights_independently_rebuilt=True,
        selected_names_and65_8_9_boundaries_verified=True,new_SFS_searches=0,
        artifact_sha256={name:s.sha(folder/name) for name in files},utc=s.b.now()))
    return n


def report():
    rows=[]
    for n in range(150):
        folder=OUT/f'split_{n:03d}';result=s.read(folder/'RESULT.json')
        assert result['protocol_sha256']==MANIFEST['protocol_sha256']
        assert result['native_final_models_verified']==40 and result['native_selected_CV_scores_verified']==400
        assert result['fold_scalers52_verified']==200 and result['final_scalers65_verified']==40
        for name,digest in result['artifact_sha256'].items():assert s.sha(folder/name)==digest
        for row in result['rows']:
            frame=pd.read_csv(folder/(row['method']+'_'+row['partition']+'.csv'),index_col=0)
            for key,value in s.metric(frame).items():np.testing.assert_allclose(value,row[key],rtol=1e-10,atol=1e-11)
            rows.append(row)
    scores=pd.DataFrame(rows);assert len(scores)==1350
    s.atomic(OUT/'PER_SPLIT_METRICS.csv',scores.to_csv(index=False).encode())
    table=[]
    for (method,partition),frame in scores.groupby(['method','partition'],sort=False):
        assert len(frame)==150 and sorted(frame.split)==list(range(150))
        row=dict(method=method,partition=partition,outer_splits=150)
        for key in ('MAE','RMSE','R2','MaxAE'):
            row[key+'_mean']=float(frame[key].mean());row[key+'_std']=float(frame[key].std(ddof=0))
        row.update(maximum_split_MAE=float(frame.MAE.max()),maximum_split_RMSE=float(frame.RMSE.max()),
            maximum_individual_error=float(frame.MaxAE.max()),negative_R2_splits=int((frame.R2<0).sum()))
        table.append(row)
    old=pd.read_csv(s.PAPER_METRICS).set_index('Set');paper=next(v for v in table if v['method']==PAPER)
    for key in ('MAE','RMSE','R2'):
        for suffix in ('_mean','_std'):np.testing.assert_allclose(paper[key+suffix],old.loc['Test',key+suffix],rtol=1e-10,atol=1e-11)
    paper_train={k:None for k in paper};paper_train.update(method=PAPER,partition='train',outer_splits=150,
        maximum_split_MAE=float(old.loc['Train','Max_MAE']),maximum_split_RMSE=float(old.loc['Train','Max_RMSE']))
    for key in ('MAE','RMSE','R2'):
        for suffix in ('_mean','_std'):paper_train[key+suffix]=float(old.loc['Train',key+suffix])
    table.append(paper_train)
    s.atomic(OUT/'ALL_PAPER_METRICS_COMPARISON.csv',pd.DataFrame(table).to_csv(index=False).encode())
    changes=[]
    for scaled,raw in [(STD21,RAW21),(STD165,RAW165)]:
        for partition in ('train','test'):
            new=next(v for v in table if v['method']==scaled and v['partition']==partition)
            for reference in (raw,PAPER):
                previous=next(v for v in table if v['method']==reference and v['partition']==partition)
                for key in ('MAE_mean','RMSE_mean','R2_mean','MaxAE_mean','maximum_split_MAE','maximum_split_RMSE',
                            'maximum_individual_error','negative_R2_splits'):
                    a,b=new[key],previous[key]
                    changes.append(dict(method=scaled,partition=partition,reference=reference,metric=key,new_value=a,reference_value=b,
                        difference=None if b is None else a-b,relative_percent=None if b is None or b==0 else 100*(a/b-1)))
    s.atomic(OUT/'CHANGES_VS_MATCHED_RAW_AND_PAPER.csv',pd.DataFrame(changes).to_csv(index=False).encode())
    assert sources()==MANIFEST['protocol']['source_sha256']
    proof=dict(passed=True,outer_splits_per_arm=150,new_ensembles=300,KRR_member_slots=6000,
        native_final_models_independently_rebuilt=6000,native_selected_CV_fold_scores_replayed=60000,
        tuning_scalers_fit52_and_independently_verified=30000,final_scaler65_checks=6000,
        all300_weight_vectors_independently_rebuilt=True,all1350_metric_groups_verified=True,
        selected_feature_names_unchanged=True,scalers_exclude_own8_and_outer9=True,
        no_fitting_during_descriptor_inference=True,all_source_hashes_unchanged=True,
        all300_ensembles_frozen_before_outer_assessment=True,new_SFS_searches=0,fixed70_30_used=False,
        automatic_adoption=False,utc=s.b.now())
    s.write(OUT/'INDEPENDENT_ALL150_AUDIT.json',proof)
    text=('D1 Rec4 feature standardization:all150 original splits in both prespecified grid arms.\n'
        'Same cached raw-SFS65 selected lists. Fold scaler fits52 only;final scaler+KRR fits65 only.\n'
        'Original21 and existing165 grids;20 native KRRs per ensemble,own8 learned weights,outer9.\n'
        'All scaled scores recomputed;no unscaled scores reused for scaled selection. No70/30 or newSFS.\n'
        'All300 ensembles frozen before assessment;previously exposed development partitions;no automatic adoption.\n'
        'Errors:eV. Means/populationSD over150 overlapping splits;missing paper training MaxAE/counts remain blank.\n\n'
        +pd.DataFrame(table).to_string(index=False)+'\n')
    s.atomic(OUT/'FINAL_COMPARISON.txt',text.encode());plot(table)
    m=s.read(OUT/'run_manifest.json');m.update(status='complete',finished_utc=s.b.now(),independent_audit_passed=True)
    s.write(OUT/'run_manifest.json',m);s.write(OUT/'RESULTS_READY.json',proof)
    s.write(OUT/'progress.json',dict(stage='complete',frozen_splits=150,assessed_splits=150,utc=s.b.now()))
    print(text,flush=True)


def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=[(PAPER,'Paper','#6f4e7c'),(RAW21,'Raw21','#0072b2'),(STD21,'Scaled21','#56b4e9'),
        (RAW165,'Raw165','#d89000'),(STD165,'Scaled165','#009e73')]
    panels=[('MAE_mean','Mean MAE (eV)'),('RMSE_mean','Mean RMSE (eV)'),('R2_mean','Mean R²'),
        ('MaxAE_mean','Mean split MaxAE (eV)'),('maximum_split_MAE','Maximum split MAE (eV)'),
        ('maximum_split_RMSE','Maximum split RMSE (eV)'),('maximum_individual_error','Worst error (eV)'),
        ('negative_R2_splits','Negative-R² splits')]
    for partition in ('train','test'):
        fig,axes=plt.subplots(2,4,figsize=(17,8.5))
        for ax,(key,title) in zip(axes.flat,panels):
            values=[next(v[key] for v in table if v['method']==method and v['partition']==partition) for method,_,_ in methods]
            ax.bar(range(5),[np.nan if v is None else v for v in values],color=[v[2] for v in methods])
            for i,value in enumerate(values):
                if value is None:ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
                else:ax.annotate(str(int(value)) if key=='negative_R2_splits' else f'{value:.4f}',(i,value),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
            if key=='negative_R2_splits':ax.set_ylim(bottom=0,top=max(1,max(v for v in values if v is not None))*1.15)
            else:ax.margins(y=.14)
            ax.set_xticks(range(5),[v[1] for v in methods],rotation=30,ha='right',fontsize=9)
            ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('D1 Rec4: '+partition+' metrics across all150 original splits\n'
            'Same SFS65 lists,grid settings,20 KRRs and weight rule;fold-local StandardScaler compared with raw inputs',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.92))
        fig.savefig(OUT/(partition.upper()+'_METRICS_COMPARISON.png'),dpi=180)
        fig.savefig(OUT/(partition.upper()+'_METRICS_COMPARISON.pdf'));plt.close(fig)


def capacity():
    cpus=len(os.sched_getaffinity(0));load=os.getloadavg()[0]
    info=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines());available=float(info['MemAvailable'].split()[0])/(1024**2)
    return dict(cpus=cpus,load1=load,available_RAM_GiB=available,admit_new_work=load<.75*cpus and available>4)


def run():
    assert s.read(OUT/'PREFLIGHT_PASSED.json')['passed']
    with s.b.locked(OUT/'run.lock',blocking=False) as guard:
        assert guard is not None,'Coordinator already running'
        m=s.read(OUT/'run_manifest.json');m.update(status='running',started_utc=m.get('started_utc',s.b.now()),pid=os.getpid())
        s.write(OUT/'run_manifest.json',m)
        with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as pool:
            for stage,function in [('standardized_grid_search_and_fitting',fit_split),('native_scaler_model_audit_and_outer_assessment',assess)]:
                if function is assess:
                    frozen={}
                    for n in range(150):
                        marker=s.read(OUT/f'split_{n:03d}/FROZEN.json');assert marker['protocol_sha256']==MANIFEST['protocol_sha256']
                        for arm in ARMS:
                            path=OUT/f'split_{n:03d}'/arm/'ENSEMBLE_FROZEN.json'
                            assert s.sha(path)==marker['ensemble_sha256'][arm];frozen[str(n)+'/'+arm]=s.sha(path)
                    s.write(OUT/'ALL300_NEW_ENSEMBLES_FROZEN.json',dict(ensembles=300,protocol_sha256=MANIFEST['protocol_sha256'],ensemble_sha256=frozen,utc=s.b.now()))
                todo=list(range(150));active={};done=0;last=0
                while todo or active:
                    if (OUT/'STOP_REQUESTED.json').exists():return
                    resources=capacity()
                    if resources['admit_new_work']:
                        while todo and len(active)<4:
                            n=todo.pop(0);active[pool.submit(function,n)]=n
                    if active:
                        finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                        for future in finished:future.result();active.pop(future);done+=1
                    else:time.sleep(3)
                    if time.monotonic()-last>10:
                        s.write(OUT/'progress.json',dict(stage=stage,completed_splits=done,expected_splits=150,
                            active_workers=len(active),capacity=resources,new_SFS_searches=0,utc=s.b.now()))
                        print(stage,done,'/150',flush=True);last=time.monotonic()
        report()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','preflight','run'],required=True)
    args=p.parse_args();assert s.b.host()=='ancona';os.nice(15)
    try:
        if args.stage=='prepare':prepare()
        else:
            init()
            if args.stage=='preflight':
                with threadpool_limits(1):checks=[native_preflight(0,0),native_preflight(1,3),native_preflight(2,0)]
                fit_split(0)
                s.write(OUT/'PREFLIGHT_PASSED.json',dict(passed=True,native_grid_checks=checks,first_full_split_reused=True,
                    outer_test_assessed=False,new_SFS_searches=0,utc=s.b.now()))
                print('STANDARDIZATION_PREFLIGHT_PASSED',json.dumps(checks),flush=True)
            else:run()
    except Exception:
        s.write(OUT/(args.stage.upper()+'_FAILED.json'),dict(traceback=traceback.format_exc(),utc=s.b.now()));raise
