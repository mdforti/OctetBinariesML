"""Collect, audit and analyse the completed corrected-input campaign; fitting forbidden."""
from __future__ import annotations
import argparse,inspect,concurrent.futures as cf,gzip,hashlib,importlib.util,json,multiprocessing as mp,os,re,sys,time,zipfile
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode=True
import rpi_common as c
import rpi_models as models
run,worker,qp=c.run,c.worker,models.qp
np,pd,h5py=run.np,run.pd,run.h5py
METRICS=('MAE','RMSE','R2','MaxAE')
P=OUT=ARCHIVE=RESULTS=GRID=None


def forbidden(*args,**kwargs):raise AssertionError('No model fitting, feature selection or tuning is allowed during collection')


def initialize(root):
    global P,OUT,ARCHIVE,RESULTS,GRID
    run.threadpool_limits(1)
    P=c.protocol();OUT=Path(root);ARCHIVE=OUT/'models';RESULTS=OUT/'analysis'
    GRID=list(run.ParameterGrid(P['tuning']['grid']))
    run.KernelRidge.fit=forbidden
    run.algebraic_sfs.select_features=forbidden
    run.SequentialFeatureSelector.fit=forbidden


def source_package(path):
    value=json.loads(gzip.decompress(path.read_bytes()));expected=value.pop('payload_sha256')
    assert hashlib.sha256(worker.canonical(value)).hexdigest()==expected, str(path)
    assert value['scientific_protocol_sha256']==P['protocol_sha256']
    assert set(value['members'])=={str(i) for i in range(20)}
    return value


def rows_for(dataset,kind,level,split,prediction,y,dimension=None):
    records=[];part=P['partitions'][dataset][split]
    for partition,key in [('train','training_compounds'),('test','test_compounds')]:
        ix=y.index.get_indexer(part[key]);assert (ix>=0).all()
        record=dict(dataset=dataset,variant=kind,level=level,split=split,partition=partition)
        if dimension is not None:record['dimension']=dimension
        record.update(zip(METRICS,run.metrics(y.to_numpy()[ix],prediction[ix])))
        records.append(record)
    return records


def krr_task(task):
    dataset,variant,level=task
    path=models.archive_path(ARCHIVE,dataset,variant,level)
    receipt=RESULTS/dataset/'audits'/f'KRR_{variant}_{level:02d}.json'
    if path.exists() and receipt.exists():
        value=run.read(receipt)
        assert value['protocol_sha256']==P['protocol_sha256'] and value['archive_sha256']==run.core.sha256(path)
        assert value['phase_source_sha256']==phase_signature(krr_task)
        return value
    begin=time.monotonic();X,y=c.data(dataset,variant,level);raw=X.to_numpy();names=X.columns.tolist();d=len(names)
    temporary=path.with_suffix('.packing')
    if temporary.exists():temporary.unlink()
    run.create_package(temporary,dataset,variant,level,P)
    records=[];selection_counts=np.zeros(d,dtype=int);candidate_counts=np.zeros(33,dtype=int)
    execution_text=[];max_pred=max_score=max_cal_relative=0.;fallbacks=0
    source_hashes={}
    with h5py.File(temporary,'r+') as h:
        h.attrs.update(format='octet_rpi_corrected_krr_compact_v1',packing_complete=False,
            target_units='eV/atom',r_pi_formula=c.FORMULA,analysis_source_sha256=run.core.sha256(Path(__file__)))
        del h['protocol_json'];run.final_storage.put_bytes(h,'protocol_json',json.dumps(P,sort_keys=True).encode())
        del h['sfs_execution_json']
        h.create_dataset('outer_train_index',data=np.asarray([X.index.get_indexer(v['training_compounds']) for v in P['partitions'][dataset]],dtype=np.int16),fletcher32=True)
        h.create_dataset('outer_test_index',data=np.asarray([X.index.get_indexer(v['test_compounds']) for v in P['partitions'][dataset]],dtype=np.int16),fletcher32=True)
        for split,part in enumerate(P['partitions'][dataset]):
            ident=worker.identity(dataset,variant,level,split)
            checkpoint=worker.package_path(OUT,ident)
            value=source_package(checkpoint);assert value['ensemble']==ident
            source_hashes[checkpoint.name]=run.core.sha256(checkpoint)
            fields={name:[] for name in ['dual','fit_index','calibration_index','candidate','calibration_scale',
                'prediction','score','cv_mse','sfs_cv_mse','sfs_path','sfs_selected_mse','elapsed_seconds']}
            masks=[];statistics=[];training_hashes=[]
            for j,member in enumerate(part['members']):
                r=value['members'][str(j)];selected=np.asarray(r['selected'],dtype=int)
                assert len(selected)>0 and selected.tolist()==sorted(set(selected.tolist()))
                assert selected.min()>=0 and selected.max()<d
                fit=np.asarray(r['fit_index'],dtype=int);val=np.asarray(r['calibration_index'],dtype=int)
                assert X.index[fit].tolist()==member['fit_compounds']
                assert X.index[val].tolist()==member['own_validation_compounds']
                assert set(fit).isdisjoint(val) and set(X.index[fit])|set(X.index[val])==set(part['training_compounds'])
                assert (set(X.index[fit])|set(X.index[val])).isdisjoint(part['test_compounds'])
                assert r['training_data_sha256']==run.table_hash(X.iloc[fit],y.iloc[fit])
                cv=np.asarray(r['cv_mse'],dtype=float);assert cv.shape==(33,10) and np.isfinite(cv).all()
                assert int(np.argmin(cv.copy(order='C').mean(axis=1)))==r['candidate']
                path_scores=np.asarray(r['sfs_cv_mse'],dtype=float)
                assert path_scores.shape==(d,) and np.isfinite(path_scores).all()
                mask=np.zeros(d,dtype=bool);mask[selected]=True
                packed=np.asarray(r['sfs_path'],dtype=np.uint8)
                path_mask=np.unpackbits(packed,axis=1)[:,:d].astype(bool)
                np.testing.assert_array_equal(path_mask.sum(axis=1),np.arange(1,d+1))
                assert np.argmin(path_scores)+1==len(selected)
                np.testing.assert_array_equal(path_mask[int(np.argmin(path_scores))],mask)
                assert np.isclose(path_scores.min(),r['sfs_selected_mse'],rtol=1e-12,atol=1e-12)
                runtime=models.member_runtime(raw,names,selected,fit,r['dual'],r['statistics'],GRID[r['candidate']],r['calibration_scale'])
                np.testing.assert_array_equal(r['statistics'],np.median(raw[fit][:,selected],axis=0))
                prediction,score=run.core.member_prediction_and_score(runtime,X)
                np.testing.assert_allclose(prediction,r['prediction'],rtol=1e-9,atol=1e-8)
                np.testing.assert_allclose(score,r['score'],rtol=1e-8,atol=1e-8)
                own_prediction,own_score=run.core.member_prediction_and_score(runtime,X.iloc[val])
                scale=run.core.scale_from_validation(y.to_numpy()[val],own_prediction,own_score)
                np.testing.assert_allclose(scale,r['calibration_scale'],rtol=1e-6,atol=1e-10)
                max_pred=max(max_pred,float(np.max(abs(prediction-r['prediction']))))
                max_score=max(max_score,float(np.max(abs(score-r['score']))))
                max_cal_relative=max(max_cal_relative,float(abs(scale/r['calibration_scale']-1)))
                full_stats=np.full(d,np.nan);full_stats[selected]=r['statistics']
                masks.append(mask);statistics.append(full_stats);training_hashes.append(r['training_data_sha256'].encode())
                selection_counts+=mask;candidate_counts[r['candidate']]+=1
                for key in fields:fields[key].append(r[key])
                execution_text.append(json.dumps(r['execution'],sort_keys=True,allow_nan=False))
                fallback=r['execution'].get('algebraic_CV_verification',{}).get('full_search_direct_fallback',False)
                fallbacks+=int(fallback)
            h['selected_mask'][split]=np.asarray(masks)
            h['statistics'][split]=np.asarray(statistics)
            h['training_data_sha256'][split]=np.asarray(training_hashes,dtype='S64')
            for key,values in fields.items():h[key][split]=np.asarray(values)
            h['complete'][split]=True
            run.finish_ensemble(h,split,P)
            prediction=h['ensemble_prediction'][split]
            records.extend(rows_for(dataset,variant,level,split,prediction,y))
        models.put_blob(h,'sfs_execution',execution_text)
        assert h['complete'][:].all() and h['ensemble_complete'][:].all()
        h.attrs.update(packing_complete=True,all_member_predictions_and_own_validation_calibrations_replayed=True)
        h.flush()
    temporary.replace(path)
    value=dict(kind='KRR',dataset=dataset,variant=variant,level=level,members=3000,ensembles=150,
        protocol_sha256=P['protocol_sha256'],analysis_source_sha256=run.core.sha256(Path(__file__)),
        phase_source_sha256=phase_signature(krr_task),archive_sha256=run.core.sha256(path),archive=str(path.relative_to(OUT)),bytes=path.stat().st_size,
        raw_checkpoint_sha256=source_hashes,records=records,feature_names=names,
        selected_members=selection_counts.tolist(),candidate_counts=candidate_counts.tolist(),
        maximum_prediction_replay_difference_eV=max_pred,maximum_score_replay_difference=max_score,
        maximum_relative_calibration_replay_difference=max_cal_relative,direct_SFS_fallback_members=fallbacks,
        full_model_state_replayed=True,all_outer_and_member_partitions_checked=True,
        new_fits=0,new_SFS_searches=0,seconds=time.monotonic()-begin)
    run.write(receipt,value);print('KRR_ARCHIVE_VERIFIED',dataset,variant,level,value['seconds'],flush=True)
    return value


def sisso_task(task):
    dataset,level=task;X,y=c.data(dataset,'main',level)
    path=models.archive_path(ARCHIVE,dataset,'SISSO',level)
    receipt=RESULTS/dataset/'audits'/f'SISSO_{level:02d}.json'
    if path.exists() and receipt.exists():
        v=run.read(receipt);assert v['archive_sha256']==run.core.sha256(path) and v['protocol_sha256']==P['protocol_sha256']
        assert v['phase_source_sha256']==phase_signature(sisso_task)
        return v
    start=time.monotonic();path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.packing')
    if temporary.exists():temporary.unlink()
    collected={dim:dict(models=[],native=[],prediction=[],score=[],scale=[],ensemble=[],weights=[],metrics=[]) for dim in (2,3)}
    term_counts={dim:Counter() for dim in (2,3)};primary_counts={dim:Counter() for dim in (2,3)}
    records=[];max_pred=max_score=max_cal=0.;source_hashes={}
    import analyze_saved_results as diag
    with h5py.File(models.archive_path(ARCHIVE,dataset,'main',level),'r') as krr:
        for split,part in enumerate(P['partitions'][dataset]):
            checkpoint=OUT/'sisso_members'/f'{dataset}_r{level:02d}_s{split:03d}.json.gz'
            v=source_package(checkpoint)
            assert v['dataset']==dataset and v['level']==level and v['split']==split
            source_hashes[checkpoint.name]=run.core.sha256(checkpoint)
            per_dim={dim:dict(pred=[],score=[],scale=[]) for dim in (2,3)}
            for j,partition in enumerate(part['members']):
                result=v['members'][str(j)]
                assert result['outer_test_targets_loaded'] is False and result['fixed70_30_used'] is False
                assert result['supplied_native_validation_rows']==0 and result['supplied_native_outer_test_rows']==0
                selected=np.flatnonzero(krr['selected_mask'][split,j]);names=X.columns[selected].tolist()
                fit,val=partition['fit_compounds'],partition['own_validation_compounds']
                for dim in (2,3):
                    q=result['dimensions'][str(dim)];assert q['passed'],(dataset,level,split,j,dim,q)
                    definition,cal=q['model'],q['calibration']
                    assert definition['features']==names and definition['fit_compounds']==fit and definition['validation_compounds']==val
                    assert definition['dimension']==dim and definition['weighting']==qp.METHOD and definition['query_dependent_weights'] is True
                    assert hashlib.sha256(q['native_model_text'].encode()).hexdigest()==definition['source_native_model_sha256']
                    prediction,basis=qp.model_values(definition,X)
                    score=qp.predictive_score(cal['score_geometry'],basis)
                    np.testing.assert_allclose(prediction,q['prediction'],rtol=1e-9,atol=1e-8)
                    np.testing.assert_allclose(score,q['score'],rtol=1e-9,atol=1e-8)
                    ix=X.index.get_indexer(val)
                    recal=run.core.scale_from_validation(y.to_numpy()[ix],prediction[ix],score[ix])
                    np.testing.assert_allclose(recal,cal['calibration_scale'],rtol=1e-8,atol=1e-10)
                    max_pred=max(max_pred,float(np.max(abs(prediction-q['prediction']))))
                    max_score=max(max_score,float(np.max(abs(score-q['score']))))
                    max_cal=max(max_cal,float(abs(recal/cal['calibration_scale']-1)))
                    unit_mapping={item['feature']:item['unit'] for item in definition['mapping']}
                    for expression in definition['postfix']:
                        tree=diag.tree(expression,names);diag.units(tree,unit_mapping)
                        key=repr(tree);term_counts[dim][key]+=1
                        primary_counts[dim].update(diag.leaves(tree))
                    packed=dict(model=definition,calibration=cal,input_signature=result['input_signature'],
                        native_prediction_max_difference=q['native_prediction_max_difference'])
                    collected[dim]['models'].append(json.dumps(packed,sort_keys=True,allow_nan=False))
                    collected[dim]['native'].append(q['native_model_text'])
                    per_dim[dim]['pred'].append(q['prediction']);per_dim[dim]['score'].append(q['score']);per_dim[dim]['scale'].append(cal['calibration_scale'])
            for dim in (2,3):
                item=per_dim[dim];C=np.asarray(item['pred']).T;U=np.asarray(item['score']).T;scales=np.asarray(item['scale'])
                prediction,weights,risk=qp.combine(C,U,scales)
                np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-13,atol=1e-13)
                assert np.isfinite(risk).all() and (risk>0).all()
                current=collected[dim]
                current['prediction'].append(C);current['score'].append(U);current['scale'].append(scales)
                current['ensemble'].append(prediction);current['weights'].append(weights)
                rr=rows_for(dataset,'SISSO',level,split,prediction,y,dim);records.extend(rr)
                current['metrics'].append([[r[m] for m in METRICS] for r in rr])
    with h5py.File(temporary,'w') as h:
        h.attrs.update(format='octet_rpi_corrected_sisso_compact_v1',dataset=dataset,level=level,
            protocol_sha256=P['protocol_sha256'],packing_complete=False,fixed70_30_used=False,
            weighting_method=qp.METHOD,core_sha256=qp.CORE_SHA256,predictive_score=qp.SCORE,target_units='eV/atom',r_pi_formula=c.FORMULA,
            analysis_source_sha256=run.core.sha256(Path(__file__)))
        h.create_dataset('feature_names',data=np.asarray(X.columns,dtype=object),dtype=h5py.string_dtype())
        h.create_dataset('compound_ids',data=np.asarray(X.index,dtype=object),dtype=h5py.string_dtype())
        h.create_dataset('raw_descriptors',data=X.to_numpy(),compression='gzip',shuffle=True,fletcher32=True)
        h.create_dataset('reference_targets_eV_per_atom',data=y.to_numpy(),fletcher32=True)
        run.final_storage.put_bytes(h,'protocol_json',json.dumps(P,sort_keys=True).encode())
        for dim in (2,3):
            current=collected[dim];g=h.create_group(f'{dim}D')
            for key in ['prediction','score','scale','ensemble','weights','metrics']:
                g.create_dataset(key,data=np.asarray(current[key]),compression='gzip',compression_opts=3,shuffle=True,fletcher32=True)
            models.put_blob(g,'model',current['models']);models.put_blob(g,'native',current['native'])
            assert sum(term_counts[dim].values())==3000*dim
        h.attrs['packing_complete']=True
    # Reconstruct the deployment interface solely from the compact archive.
    for dim in (2,3):
        pred,_,weights,_=models.predict_sisso(temporary,dim,0,X)
        np.testing.assert_allclose(pred,collected[dim]['ensemble'][0],rtol=1e-9,atol=1e-8)
        np.testing.assert_allclose(weights,collected[dim]['weights'][0],rtol=1e-8,atol=1e-8)
    temporary.replace(path)
    v=dict(kind='SISSO',dataset=dataset,level=level,native_searches=3000,dimensional_models=6000,
        ensembles=300,protocol_sha256=P['protocol_sha256'],analysis_source_sha256=run.core.sha256(Path(__file__)),
        phase_source_sha256=phase_signature(sisso_task),
        archive=str(path.relative_to(OUT)),archive_sha256=run.core.sha256(path),bytes=path.stat().st_size,
        raw_checkpoint_sha256=source_hashes,records=records,
        term_counts={str(dim):dict(count) for dim,count in term_counts.items()},
        primary_counts={str(dim):dict(count) for dim,count in primary_counts.items()},
        maximum_prediction_replay_difference_eV=max_pred,maximum_score_replay_difference=max_score,
        maximum_relative_calibration_replay_difference=max_cal,all_symbolic_units_checked=True,
        new_fits=0,new_SFS_searches=0,seconds=time.monotonic()-start)
    run.write(receipt,v);print('SISSO_ARCHIVE_VERIFIED',dataset,level,v['seconds'],flush=True)
    return v



def phase_signature(function):
    return hashlib.sha256((inspect.getsource(function)+inspect.getsource(rows_for)+inspect.getsource(source_package)).encode()+Path(models.__file__).read_bytes()).hexdigest()


def summarize(frame,keys):
    records=[]
    for key,group in frame.groupby(keys,dropna=False,sort=True):
        if not isinstance(key,tuple):key=(key,)
        r=dict(zip(keys,key));assert len(group)==150 and group.split.nunique()==150
        r.update(outer_splits=150,negative_R2_splits=int((group.R2<0).sum()))
        for metric in METRICS:
            values=group[metric].to_numpy();assert np.isfinite(values).all()
            for label,value in [('mean',np.mean(values)),('std',np.std(values,ddof=0)),('median',np.median(values)),('min',min(values)),('max',max(values))]:
                r[metric+'_'+label]=float(value)
        r.update(maximum_split_MAE=r['MAE_max'],maximum_split_RMSE=r['RMSE_max'],maximum_individual_error=r['MaxAE_max'])
        records.append(r)
    return pd.DataFrame(records)


def write_summaries(krr,sisso):
    import analyze_saved_results as diag
    catalog=[]
    for dataset in ('D1','D2'):
        destination=RESULTS/dataset;destination.mkdir(parents=True,exist_ok=True)
        kk=[v for v in krr if v['dataset']==dataset];ss=[v for v in sisso if v['dataset']==dataset]
        rows=pd.DataFrame([r for v in kk for r in v['records']]);assert len(rows)==7500
        rows.to_csv(destination/'KRR_PER_SPLIT_METRICS.csv',index=False)
        summary=summarize(rows,['dataset','variant','level','partition']);summary.to_csv(destination/'KRR_ALL_METRICS.csv',index=False)
        main=rows[rows.variant=='main'].copy();assert len(main)==2700
        main.to_csv(destination/'KRR_MAIN_PER_SPLIT_METRICS.csv',index=False)
        summary[summary.variant=='main'].to_csv(destination/'KRR_MAIN_ALL_METRICS.csv',index=False)
        sr=pd.DataFrame([r for v in ss for r in v['records']]);assert len(sr)==5400
        sr.to_csv(destination/'SISSO_PER_SPLIT_METRICS.csv',index=False)
        old_sisso=pd.read_csv(c.REPO/f'leakage_free_ensemble_models/{dataset}/SISSO/results/PER_SPLIT_METRICS.csv')
        joint=sr.merge(old_sisso,on=['level','split','dimension','partition'],suffixes=('_corrected','_previous'),validate='one_to_one')
        assert len(joint)==5400
        effects=[]
        for (level,dim,partition),group in joint.groupby(['level','dimension','partition']):
            for metric in METRICS:
                delta=group[metric+'_corrected']-group[metric+'_previous']
                effects.append(dict(dataset=dataset,level=level,dimension=dim,partition=partition,metric=metric,n_pairs=150,
                    previous_mean=float(group[metric+'_previous'].mean()),corrected_mean=float(group[metric+'_corrected'].mean()),
                    corrected_minus_previous_mean=float(delta.mean()),paired_difference_SD=float(delta.std(ddof=0)),
                    corrected_better_splits=int((delta>0).sum() if metric=='R2' else (delta<0).sum())))
        pd.DataFrame(effects).to_csv(destination/'PAIRED_SISSO_RPI_CORRECTION_EFFECT.csv',index=False)
        summarize(sr,['dataset','dimension','level','partition']).to_csv(destination/'SISSO_ALL_METRICS.csv',index=False)
        selected=[];hyper=[]
        for v in kk:
            if v['variant']=='main':
                for name,count in zip(v['feature_names'],v['selected_members']):
                    selected.append(dict(dataset=dataset,level=v['level'],feature=name,selected_members=int(count),eligible_members=3000,selection_fraction=float(count/3000)))
            for i,count in enumerate(v['candidate_counts']):
                hyper.append(dict(dataset=dataset,variant=v['variant'],level=v['level'],candidate=i,members=count,**GRID[i]))
        pd.DataFrame(selected).to_csv(destination/'MEMBER_FEATURE_SELECTION_FREQUENCY.csv',index=False)
        pd.DataFrame(hyper).to_csv(destination/'KRR_HYPERPARAMETER_COUNTS.csv',index=False)
        primary=[]
        for dim in (2,3):
            pooled=Counter()
            for v in ss:
                pooled.update(v['term_counts'][str(dim)])
                for feature,count in v['primary_counts'][str(dim)].items():
                    primary.append(dict(dataset=dataset,dimension=dim,level=v['level'],feature=feature,count=count,total=3000*dim,fraction=count/(3000*dim)))
            assert sum(pooled.values())==27000*dim
            import ast
            frequencies=[dict(expression_tree=tree,latex=diag.latex(ast.literal_eval(tree)),count=count,fraction=count/(27000*dim)) for tree,count in pooled.most_common()]
            pd.DataFrame(frequencies).to_csv(destination/f'SISSO_{dim}D_TERM_FREQUENCIES.csv',index=False)
        pd.DataFrame(primary).to_csv(destination/'SISSO_PRIMARY_SELECTION_FREQUENCIES.csv',index=False)
        paired=[]
        for (level,partition),group in rows[rows.variant!='main'].groupby(['level','partition']):
            for metric in METRICS:
                wide=group.pivot(index='split',columns='variant',values=metric);assert len(wide)==150
                delta=(wide.sp-wide.avg).to_numpy()
                paired.append(dict(dataset=dataset,level=level,partition=partition,metric=metric,n_pairs=150,
                    sp_minus_avg_mean=float(delta.mean()),sp_minus_avg_SD=float(delta.std(ddof=0)),
                    sp_better_splits=int((delta>0).sum() if metric=='R2' else (delta<0).sum())))
        pd.DataFrame(paired).to_csv(destination/'PAIRED_ORBITAL_SP_MINUS_AVG.csv',index=False)
        # Same-split correction effect; target vector and partition IDs unchanged.
        old=pd.read_csv(c.REPO/f'leakage_free_ensemble_models/{dataset}/results/PER_SPLIT_METRICS.csv')
        merged=main.merge(old,on=['level','split','partition'],suffixes=('_corrected','_previous'),validate='one_to_one')
        assert len(merged)==2700
        diffs=[]
        for (level,partition),g in merged.groupby(['level','partition']):
            for metric in METRICS:
                delta=g[metric+'_corrected']-g[metric+'_previous']
                diffs.append(dict(dataset=dataset,level=level,partition=partition,metric=metric,n_pairs=150,
                    previous_mean=float(g[metric+'_previous'].mean()),corrected_mean=float(g[metric+'_corrected'].mean()),
                    corrected_minus_previous_mean=float(delta.mean()),paired_difference_SD=float(delta.std(ddof=0)),
                    corrected_better_splits=int((delta>0).sum() if metric=='R2' else (delta<0).sum())))
        pd.DataFrame(diffs).to_csv(destination/'PAIRED_RPI_CORRECTION_EFFECT.csv',index=False)
        paper=pd.read_csv(c.REPO/f'leakage_free_ensemble_models/{dataset}/results/ALL_NINE_COMPARISON_ALL_METRICS.csv')
        method='method' if 'method' in paper else 'protocol'
        paper=paper[paper[method]!=run.core.METHOD].copy();paper['comparison_method']='paper_global_SFS_70_30';paper['dataset']=dataset
        previous=summarize(old,['dataset','level','partition']);previous['comparison_method']='previous_final_wrong_rpi'
        current=summary[summary.variant=='main'].copy();current['comparison_method']='corrected_rpi'
        comparison=pd.concat([paper,previous,current],ignore_index=True,sort=False)
        assert len(comparison)==54
        comparison.to_csv(destination/'PAPER_PREVIOUS_CORRECTED_COMPARISON.csv',index=False)
        for v in kk+ss:
            catalog.append({k:v[k] for k in ['kind','dataset','level','archive','archive_sha256','bytes'] if k in v}|({'variant':v['variant']} if 'variant' in v else {}))
    run.write(RESULTS/'MODEL_ARCHIVE_CATALOG.json',dict(protocol_sha256=P['protocol_sha256'],UTC=run.now(),archives=catalog,
        expected_KRR_members=150000,expected_native_SISSO_searches=54000,expected_SISSO_dimensional_models=108000,
        complete_outer_splits=150,metrics=list(METRICS),all_finite_outcomes_retained=True,
        split_SD='population SD (ddof=0); overlapping development splits, not independent confidence intervals',
        new_fits=0,new_SFS_searches=0,new_parameter_searches=0,
        error_floor_eV_squared=run.core.ERROR_FLOOR_EV2,fixed70_30_used_in_production=False))


DIAG=None
ORIGINAL_READ_CSV=None

def corrected_runtime(dataset,level,split):
    return models.load_krr(models.archive_path(ARCHIVE,dataset,'main',level),split)


def corrected_saved_predictions(path,*args,**kwargs):
    match=re.search(r'/(D[12])/results/level_(\d+)/split_(\d+)/predictions.csv$',str(path))
    if match is None:return ORIGINAL_READ_CSV(path,*args,**kwargs)
    dataset,level,split=match.group(1),int(match.group(2)),int(match.group(3))
    X,y=c.data(dataset,'main',level);partition=P['partitions'][dataset][split]
    with h5py.File(models.archive_path(ARCHIVE,dataset,'main',level),'r') as h:pred=h['ensemble_prediction'][split]
    test=set(partition['test_compounds'])
    return pd.DataFrame(dict(compound=X.index,reference_eV=y.to_numpy(),prediction_eV=pred,
        partition=['test' if name in test else 'train' for name in X.index]))


def pfi_diagnostics():
    global DIAG,ORIGINAL_READ_CSV
    if DIAG is None:
        import analyze_saved_results as diag
        DIAG=diag;ORIGINAL_READ_CSV=diag.storage.read_csv
        diag.dataset=lambda dataset:c.data(dataset,'main',8)
        diag.runtime=corrected_runtime
        diag.storage.read_csv=corrected_saved_predictions
        diag.OUT=RESULTS
    return DIAG


def pfi_task(task):
    dataset,level,split=task;diag=pfi_diagnostics()
    path=RESULTS/f'pfi/{dataset}/level_{level:02d}/split_{split:03d}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as value:
            assert value['loss'].shape==(len(value['features']),20) and np.isfinite(value['loss']).all()
            expected=corrected_saved_predictions(c.REPO/f'leakage_free_ensemble_models/{dataset}/results/level_{level:02d}/split_{split:03d}/predictions.csv')
            test=expected[expected.partition=='test'].set_index('compound').loc[value['test_compounds']]
            np.testing.assert_allclose(value['baseline_mae'],abs(test.prediction_eV-test.reference_eV).mean(),rtol=1e-8,atol=1e-7)
        return dict(dataset=dataset,level=level,split=split,reused=True)
    return diag.one_pfi((dataset,level,split,20))


def aggregate_pfi():
    diag=pfi_diagnostics()
    for dataset in ('D1','D2'):
        diag.OUT=diag.DATA=RESULTS/dataset
        diag.PFI_SOURCE=RESULTS/'pfi'/dataset;diag.SELECTION_SOURCE=RESULTS/dataset/'MEMBER_FEATURE_SELECTION_FREQUENCY.csv'
        diag.aggregate_pfi(dataset,20);diag.aggregate_across_levels(dataset)
        packed=RESULTS/dataset/'PFI_CACHE.zip'
        with zipfile.ZipFile(packed.with_suffix('.zip.part'),'w',compression=zipfile.ZIP_STORED) as z:
            for level in range(9):
                for split in range(150):
                    path=RESULTS/f'pfi/{dataset}/level_{level:02d}/split_{split:03d}.npz'
                    z.write(path,f'level_{level:02d}/split_{split:03d}.npz')
        packed.with_suffix('.zip.part').replace(packed)
        with zipfile.ZipFile(packed) as z:assert len(z.infolist())==1350 and z.testzip() is None


def member_comparisons():
    expected=run.read(c.HERE/'GATE_EXPECTED.json')
    for dataset,level in [('D1',4),('D2',6)]:
        folder=RESULTS/dataset/'MF_comparison'/f'level_{level:02d}'/'split_000';folder.mkdir(parents=True,exist_ok=True)
        X,y=c.data(dataset,'main',level);part=P['partitions'][dataset][0]
        comp=part['training_compounds']+part['test_compounds'];ix=X.index.get_indexer(comp)
        _,runtimes,core=models.load_krr(models.archive_path(ARCHIVE,dataset,'main',level),0)
        with h5py.File(models.archive_path(ARCHIVE,dataset,'main',level),'r') as h:
            records=[]
            for j in range(20):
                names=X.columns[h['selected_mask'][0,j]].tolist();val=part['members'][j]['own_validation_compounds']
                own_prediction,own_score=core.member_prediction_and_score(runtimes[j],X.loc[val])
                sq=(own_prediction-y.loc[val].to_numpy())**2
                chosen=int(h['candidate'][0,j])
                records.append(dict(member=j,features=names,params=GRID[chosen],source_features=expected[dataset]['members'][j]['features'],
                    best_cv_mse=float(h['cv_mse'][0,j,chosen].mean()),
                    calibration_scale=float(h['calibration_scale'][0,j]),own_val_mse=float(sq.mean()),own_val_sq=sq.tolist(),
                    fit_compounds=part['members'][j]['fit_compounds'],own_validation_compounds=val))
            run.write(folder/'MEMBERS.json',dict(dataset=dataset,level=level,split=0,protocol_sha256=P['protocol_sha256'],
                source='corrected_checkpoint_archive',grid_version='common33',core_sha256=qp.CORE_SHA256,
                redo_sfs=True,fix_rpi=True,train_compounds=part['training_compounds'],test_compounds=part['test_compounds'],members=records))
            pred=h['prediction'][0].T[ix];score=h['score'][0].T[ix];weights=h['ensemble_weights'][0][ix]
            np.savez_compressed(folder/'DETAILS.npz',compound_ids=np.asarray(comp,dtype=str),
                components=pred,scores=score,calibration_scales=h['calibration_scale'][0],
                risks=score*h['calibration_scale'][0][None,:],weights_C=weights)
            prediction=h['ensemble_prediction'][0][ix]
            pd.DataFrame(dict(compound=comp,reference_eV=y.loc[comp].to_numpy(),prediction_C_eV=prediction,
                partition=['train']*len(part['training_compounds'])+['test']*len(part['test_compounds']))).to_csv(folder/'predictions.csv',index=False)
            X.loc[comp].to_csv(folder/'corrected_descriptors.csv')
            run.write(folder/'DONE.json',dict(protocol_sha256=P['protocol_sha256'],corrected_rpi_formula=c.FORMULA,
                fixed70_30_used=False,new_fits=0,comparison_schema='Matches MF member/compound ordering and common33 parameter dictionary',
                sha256={p.name:run.core.sha256(p) for p in folder.iterdir() if p.name!='DONE.json' and p.is_file()}))


def progress(stage,**kwargs):
    record=dict(stage=stage,UTC=run.now(),protocol_sha256=P['protocol_sha256'],**kwargs)
    run.write(RESULTS/'COLLECTION_STATUS.json',record);print(json.dumps(record),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--mode',choices=['all','pack','pfi'],default='all');args=parser.parse_args()
    initialize(args.root);RESULTS.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('SLURM_JOB_ID'),'Perform the full archive/replay/PFI analysis in a CPU allocation'
    assert args.workers<=int(os.environ['SLURM_CPUS_PER_TASK']) and len(os.sched_getaffinity(0))>=args.workers
    assert run.read(OUT/'MONITOR_STATUS.json')['state']=='complete'
    assert len(list((OUT/'members').glob('*.json.gz')))==7500
    assert len(list((OUT/'sisso_members').glob('*.json.gz')))==2700
    provenance=RESULTS/'provenance';provenance.mkdir(exist_ok=True)
    for source in [Path(__file__),Path(models.__file__)]:
        snapshot=provenance/(source.stem+'_'+run.core.sha256(source)+'.py')
        if not snapshot.exists():snapshot.write_bytes(source.read_bytes())
    krr_tasks=[(ds,variant,level) for ds in ('D1','D2') for variant,levels in [('main',range(9)),('avg',range(1,9)),('sp',range(1,9))] for level in levels]
    sisso_tasks=[(ds,level) for ds in ('D1','D2') for level in range(9)]
    krr=[];sisso=[]
    if args.mode in ('all','pack'):
        progress('pilot_archive_replay')
        krr.append(krr_task(('D1','main',0)))
        sisso.append(sisso_task(('D1',0)))
        with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(OUT),)) as pool:
            for future in cf.as_completed([pool.submit(krr_task,t) for t in krr_tasks if t!=('D1','main',0)]):
                krr.append(future.result());progress('packing_KRR',completed_archives=len(krr),expected=50)
            for future in cf.as_completed([pool.submit(sisso_task,t) for t in sisso_tasks if t!=('D1',0)]):
                sisso.append(future.result());progress('packing_SISSO',completed_archives=len(sisso),expected=18)
        assert sum(v['members'] for v in krr)==150000
        assert sum(v['native_searches'] for v in sisso)==54000
        write_summaries(krr,sisso);member_comparisons()
        progress('all_models_archived_and_replayed',KRR_members=150000,native_SISSO_searches=54000,dimensional_SISSO_models=108000)
    if args.mode in ('all','pfi'):
        protocol=dict(protocol_sha256=P['protocol_sha256'],repeats=20,permutation_seed='20261105 + outer split',
            method='Same original saved-results PFI engine, corrected data and compact archive reader',
            old_engine_sha256=run.core.sha256(run.CODE/'analyze_saved_results.py'),
            error_floor_eV_squared=run.core.ERROR_FLOOR_EV2,weights_recomputed_for_each_perturbed_query=True,
            calibration_scales_unchanged=True,new_fits=0,new_SFS_searches=0)
        marker=RESULTS/'PFI_PROTOCOL.json'
        if marker.exists():assert run.read(marker)==protocol
        else:run.write(marker,protocol)
        progress('PFI_pilot')
        pfi_task(('D1',0,0));pfi_task(('D2',0,0))
        completed=0
        with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(OUT),)) as pool:
            futures=[pool.submit(pfi_task,(ds,level,split)) for ds in ('D1','D2') for level in range(9) for split in range(150)]
            for future in cf.as_completed(futures):
                future.result();completed+=1
                if completed%100==0 or completed==2700:progress('PFI',completed_splits=completed,expected=2700)
        aggregate_pfi();progress('analysis_complete',KRR_members=150000,native_SISSO_searches=54000,
            dimensional_SISSO_models=108000,PFI_outer_cases=2700,PFI_permutations=20,new_fits=0)
        files={str(p.relative_to(OUT)):dict(sha256=run.core.sha256(p),bytes=p.stat().st_size) for p in list(ARCHIVE.rglob('*.h5'))+list(RESULTS.rglob('*')) if p.is_file() and not p.name.endswith('.part')}
        run.write(OUT/'ARCHIVE_MANIFEST.json',dict(protocol_sha256=P['protocol_sha256'],UTC=run.now(),files=files,
            scientific_settings_changed=False,all_model_archives_audited=True))
    else:progress('pack_complete',KRR_members=150000,native_SISSO_searches=54000)

if __name__=='__main__':main()
