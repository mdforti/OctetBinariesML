"""Replay and package every completed full-pool SISSO member; never fits models."""
from pathlib import Path
import gzip,hashlib,json,os,signal,sys,time
import h5py,numpy as np,pandas as pd
import full_pool_worker as w
import query_precision as qp

ROOT=Path(__file__).resolve().parents[1]
STOP=False;CONTINUE=False

def stopped(sig,frame):
    global STOP,CONTINUE
    STOP=True;CONTINUE=sig==signal.SIGUSR1

def put_blob(group,name,values):
    chunks=[v.encode() for v in values];offsets=np.cumsum([0]+[len(v) for v in chunks],dtype=np.int64)
    group.create_dataset(name+'_offsets',data=offsets,fletcher32=True)
    group.create_dataset(name+'_bytes',data=np.frombuffer(b''.join(chunks),dtype=np.uint8),compression='gzip',compression_opts=3,shuffle=True,fletcher32=True)

def metric(truth,prediction):
    error=np.asarray(prediction)-np.asarray(truth);squared=error**2
    denom=float(np.sum((truth-np.mean(truth))**2));assert denom>0
    values=[float(np.mean(abs(error))),float(np.sqrt(np.mean(squared))),float(1-np.sum(squared)/denom),float(np.max(abs(error)))]
    assert np.isfinite(values).all();return values

def one_level(p,data,units,dataset,level):
    output=ROOT/dataset/'models'/f'level_{level:02d}.h5'
    receipt=ROOT/'analysis/verification'/f'{dataset}_L{level:02d}.json'
    if output.exists() and receipt.exists():
        old=json.loads(receipt.read_text())
        assert old['passed'] and old['protocol_sha256']==p['scientific_protocol_sha256'] and old['archive_sha256']==w.sha(output)
        return old
    output.parent.mkdir(parents=True,exist_ok=True)
    a=data[dataset];features=p['inputs'][dataset]['levels'][str(level)]
    columns=[a['names'].index(v) for v in features]
    frame=pd.DataFrame(a['X'][:,columns],index=a['ids'],columns=features);y=pd.Series(a['y'],index=a['ids'])
    collected={dim:dict(models=[],native=[],prediction=[],score=[],scale=[],ensemble=[],weights=[],metrics=[]) for dim in [2,3]}
    max_prediction=max_score=max_scale=0.;sources={}
    for split in range(150):
        if STOP:return None
        key=w.key_for(dataset,level,split);path=w.checkpoint_path(key)
        with gzip.open(path,'rt') as stream:cp=json.load(stream)
        assert cp['complete'] and len(cp['members'])==20 and cp['protocol_sha256']==p['scientific_protocol_sha256']
        sources[path.name]=w.sha(path)
        members={dim:dict(prediction=[],score=[],scale=[]) for dim in [2,3]}
        for member in range(20):
            value=cp['members'][str(member)];inp=w.make_input(dataset,level,split,member,p=p,data=data,units=units)
            w.validate_result(value,inp)
            for dim in [2,3]:
                saved=value['dimensions'][str(dim)];model=saved['model'];cal=saved['calibration']
                prediction,basis=qp.model_values(model,frame)
                fit=model['fit_compounds'];val=model['validation_compounds']
                recomputed=qp.calibrate(model,frame.loc[fit],frame.loc[val],y.loc[val])
                score=qp.predictive_score(recomputed['score_geometry'],basis)
                np.testing.assert_allclose(prediction,saved['prediction'],rtol=1e-9,atol=1e-8)
                np.testing.assert_allclose(score,saved['score'],rtol=1e-9,atol=1e-8)
                np.testing.assert_allclose(recomputed['calibration_scale'],cal['calibration_scale'],rtol=1e-8,atol=1e-10)
                max_prediction=max(max_prediction,float(np.max(abs(prediction-np.asarray(saved['prediction'])))))
                max_score=max(max_score,float(np.max(abs(score-np.asarray(saved['score'])))))
                max_scale=max(max_scale,float(abs(recomputed['calibration_scale']/cal['calibration_scale']-1)))
                record=collected[dim]
                record['models'].append(json.dumps(dict(model=model,calibration=cal,input_signature=value['input_signature']),sort_keys=True,allow_nan=False))
                record['native'].append(saved['native_model_text'])
                members[dim]['prediction'].append(prediction);members[dim]['score'].append(score);members[dim]['scale'].append(cal['calibration_scale'])
        for dim in [2,3]:
            item=members[dim];C=np.asarray(item['prediction']).T;U=np.asarray(item['score']).T;scales=np.asarray(item['scale'])
            prediction,weights,risks=qp.combine(C,U,scales)
            np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-13,atol=1e-13)
            assert np.isfinite(risks).all() and (risks>0).all()
            record=collected[dim]
            for name,v in [('prediction',C),('score',U),('scale',scales),('ensemble',prediction),('weights',weights)]:record[name].append(v)
            record['metrics'].append([metric(a['y'][ix],prediction[ix]) for ix in [a['outer_train'][split],a['outer_test'][split]]])
    temporary=output.with_suffix('.packing.h5')
    if temporary.exists():temporary.unlink()
    with h5py.File(temporary,'w') as h:
        h.attrs.update(format='octet_full_pool_sisso_v1',dataset=dataset,level=level,
            protocol_sha256=p['scientific_protocol_sha256'],packing_complete=False,
            execution_manifest_sha256=os.environ['OCTET_EXECUTION_SHA256'],collector_source_sha256=w.sha(Path(__file__)),
            primary_pool='full_eligible_level_inputs_no_KRR_SFS',SFS_used=False,KRR_fit_used=False,
            fixed70_30_used=False,target_units='eV/atom',weighting_method=qp.METHOD,
            predictive_score=qp.SCORE,r_pi_formula=p['r_pi_formula'],corrected_CuAg_d_levels=True)
        for name,values in [('compound_ids',a['ids']),('feature_names',features)]:h.create_dataset(name,data=np.asarray(values,dtype=object),dtype=h5py.string_dtype())
        h.create_dataset('raw_descriptors',data=frame.to_numpy(),compression='gzip',shuffle=True,fletcher32=True)
        h.create_dataset('reference_targets_eV_per_atom',data=a['y'],fletcher32=True)
        for name,source in [('fit_index','fit'),('validation_index','validation'),('outer_train_index','outer_train'),('outer_test_index','outer_test')]:
            h.create_dataset(name,data=a[source],compression='gzip',shuffle=True,fletcher32=True)
        h.create_dataset('protocol_json',data=json.dumps(p,sort_keys=True),dtype=h5py.string_dtype())
        for dim in [2,3]:
            group=h.create_group(str(dim)+'D');record=collected[dim]
            for name in ['prediction','score','scale','ensemble','weights','metrics']:
                group.create_dataset(name,data=np.asarray(record[name]),compression='gzip',compression_opts=3,shuffle=True,fletcher32=True)
            put_blob(group,'model',record['models']);put_blob(group,'native',record['native'])
            assert group['prediction'].shape==(150,len(a['ids']),20)
            assert group['metrics'].shape==(150,2,4)
        h.attrs['packing_complete']=True;h.flush()
    # Read the actual serialized models through the new standalone deployment API.
    from predict_full_pool import predict_archive
    for dim in [2,3]:
        for split in [0,149]:
            prediction,components,weights=predict_archive(temporary,dim,split,frame)
            np.testing.assert_allclose(prediction,collected[dim]['ensemble'][split],rtol=1e-9,atol=1e-8)
            np.testing.assert_allclose(weights,collected[dim]['weights'][split],rtol=1e-9,atol=1e-8)
    temporary.replace(output)
    result=dict(passed=True,dataset=dataset,level=level,protocol_sha256=p['scientific_protocol_sha256'],
        archive=str(output.relative_to(ROOT)),archive_sha256=w.sha(output),native_searches=3000,
        dimensional_member_models=6000,ensembles=300,metrics_rederived=600,
        maximum_prediction_difference=max_prediction,maximum_score_difference=max_score,
        maximum_calibration_relative_difference=max_scale,source_checkpoint_sha256=sources,
        all_finite_outcomes_retained=True,verification_stage_only=True,new_native_searches_during_verification=0,
        new_SFS=False,own_validation_only=True,
        standalone_archive_inference_checked=True)
    w.atomic_json(receipt,result);print(json.dumps({k:v for k,v in result.items() if k!='source_checkpoint_sha256'}),flush=True)
    return result

def main():
    for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGUSR1]:signal.signal(sig,stopped)
    p,data=w.load_protocol()
    execution=json.loads((ROOT/'code/EXECUTION_MANIFEST.json').read_text())
    assert w.sha(ROOT/'code/EXECUTION_MANIFEST.json')==os.environ['OCTET_EXECUTION_SHA256']
    for name,digest in execution['code_sha256'].items():assert w.sha(ROOT/'code'/name)==digest,name
    assert w.sha(ROOT/'inputs/FEATURE_UNITS.json')==execution['feature_units_sha256']
    units=json.loads((ROOT/'inputs/FEATURE_UNITS.json').read_text())
    receipts=[]
    for dataset in ['D1','D2']:
        for level in range(9):
            if STOP:sys.exit(75 if CONTINUE else 143)
            result=one_level(p,data,units,dataset,level)
            if result is None:sys.exit(75 if CONTINUE else 143)
            receipts.append(result)
    rows=[]
    for receipt in receipts:
        with h5py.File(ROOT/receipt['archive'],'r') as h:
            assert h.attrs['packing_complete']
            for dim in [2,3]:
                values=h[str(dim)+'D/metrics'][:]
                for split in range(150):
                    for part,partition in enumerate(['train','test']):
                        row=dict(dataset=receipt['dataset'],level=receipt['level'],dimension=dim,split=split,partition=partition)
                        row.update(dict(zip(['MAE','RMSE','R2','MaxAE'],values[split,part].tolist())));rows.append(row)
    frame=pd.DataFrame(rows);assert len(frame)==10800 and np.isfinite(frame[['MAE','RMSE','R2','MaxAE']].to_numpy()).all()
    summaries=[]
    for keys,group in frame.groupby(['dataset','level','dimension','partition']):
        assert len(group)==150 and group.split.nunique()==150
        row=dict(zip(['dataset','level','dimension','partition'],keys));row.update(n=150,negative_R2=int((group.R2<0).sum()))
        for name in ['MAE','RMSE','R2','MaxAE']:
            row['mean_'+name]=float(group[name].mean());row['std_'+name]=float(group[name].std(ddof=0))
        row.update(max_MAE=float(group.MAE.max()),max_RMSE=float(group.RMSE.max()),worst_AE=float(group.MaxAE.max()))
        summaries.append(row)
    analysis=ROOT/'analysis';analysis.mkdir(exist_ok=True)
    frame.to_csv(analysis/'SISSO_PER_SPLIT_METRICS.csv',index=False)
    pd.DataFrame(summaries).to_csv(analysis/'SISSO_ALL_METRICS.csv',index=False)
    final=dict(passed=True,protocol_sha256=p['scientific_protocol_sha256'],archives=len(receipts),
        native_searches=sum(v['native_searches'] for v in receipts),dimensional_member_models=sum(v['dimensional_member_models'] for v in receipts),
        per_split_metric_rows=len(frame),summary_groups=len(summaries),all_150_outcomes_retained=True,
        fitting_stage_completed=True,verification_stage_native_searches=0,new_SFS=False,fixed70_30_used=False,
        execution_manifest_sha256=os.environ['OCTET_EXECUTION_SHA256'],
        completed_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        archives_sha256={v['archive']:v['archive_sha256'] for v in receipts})
    w.atomic_json(analysis/'FINAL_VERIFIED.json',final);print(json.dumps(final),flush=True)

if __name__=='__main__':main()
