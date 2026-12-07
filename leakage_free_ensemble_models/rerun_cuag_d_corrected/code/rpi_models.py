"""Descriptor-only inference for the corrected-r_pi compact KRR/SISSO archives."""
from __future__ import annotations
import json,sys
from pathlib import Path
import h5py,numpy as np,pandas as pd
import rpi_common as c
run=c.run
sys.path.insert(0,str(c.REPO/'leakage_free_ensemble_models/D1/SISSO/code'))
import query_precision as qp


def archive_path(root,dataset,kind,level):
    return Path(root)/dataset/kind/f'level_{level:02d}.h5'


def put_blob(group,name,values):
    raw=[v.encode() if isinstance(v,str) else v for v in values]
    lengths=np.asarray([len(v) for v in raw],dtype=np.int64)
    offsets=np.concatenate([[0],np.cumsum(lengths)])
    group.create_dataset(name+'_bytes',data=np.frombuffer(b''.join(raw),dtype=np.uint8),compression='gzip',compression_opts=4,shuffle=True,fletcher32=True)
    group.create_dataset(name+'_offsets',data=offsets,compression='gzip',fletcher32=True)


def blob(group,name,index):
    begin,end=group[name+'_offsets'][index:index+2]
    return group[name+'_bytes'][int(begin):int(end)].tobytes()


def member_runtime(raw,names,selected,fit,dual,statistics,params,scale):
    selected=np.asarray(selected,dtype=int);fit=np.asarray(fit,dtype=int)
    model=run.final_storage.ArrayPipeline(raw[fit][:,selected],np.asarray(dual,dtype=float),np.asarray(statistics,dtype=float),params)
    runtime=run.core.prepare_member(model,[names[i] for i in selected])
    runtime['calibration_scale']=float(scale)
    return runtime


def load_krr(package,split):
    with h5py.File(package,'r') as h:
        assert h.attrs['packing_complete'] and h.attrs['fixed70_30_used']==False
        assert h.attrs['weighting_method']==run.core.METHOD and h.attrs['core_sha256']==qp.CORE_SHA256
        raw=h['raw_descriptors'][:];names=h['feature_names'].asstr()[:].tolist()
        grid=json.loads(h.attrs['candidate_grid_json'])
        models=[]
        for j in range(20):
            selected=np.flatnonzero(h['selected_mask'][split,j])
            models.append(member_runtime(raw,names,selected,h['fit_index'][split,j],h['dual'][split,j],
                h['statistics'][split,j][selected],grid[int(h['candidate'][split,j])],h['calibration_scale'][split,j]))
        ids=h['compound_ids'].asstr()[:].tolist()
        spec=dict(training_compounds=[ids[i] for i in h['outer_train_index'][split]],
            test_compounds=[ids[i] for i in h['outer_test_index'][split]],dataset=h.attrs['dataset'],split=split,
            level=int(h.attrs['level']),variant=h.attrs['variant'],fixed70_30_used=False)
    return spec,models,run.core


def predict_krr(package,split,query):
    _,members,core=load_krr(package,split)
    return core.predict_runtime(members,query)


def sisso_definition(handle,dimension,split,member):
    return json.loads(blob(handle[f'{dimension}D'],'model',split*20+member))


def predict_sisso(package,dimension,split,query):
    predictions=[];scores=[];scales=[]
    with h5py.File(package,'r') as h:
        assert h.attrs['packing_complete'] and h.attrs['fixed70_30_used']==False
        assert h.attrs['weighting_method']==run.core.METHOD and h.attrs['core_sha256']==qp.CORE_SHA256
        for j in range(20):
            item=sisso_definition(h,dimension,split,j)
            pred,basis=qp.model_values(item['model'],query)
            score=qp.predictive_score(item['calibration']['score_geometry'],basis)
            predictions.append(pred);scores.append(score);scales.append(item['calibration']['calibration_scale'])
    C=np.asarray(predictions).T;U=np.asarray(scores).T
    prediction,weights,risks=qp.combine(C,U,scales)
    return prediction,C,weights,risks
