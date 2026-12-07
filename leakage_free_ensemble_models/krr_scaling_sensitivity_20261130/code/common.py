"""Frozen inputs and training boundaries for the paired D1 KRR scaling check."""
from pathlib import Path
from dataclasses import dataclass
import hashlib,importlib.metadata,json,os,sys
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
@dataclass(frozen=True)
class SFSConfig:
    recursion_order:int
    sfs_folds:int=10
    seed:int=42
    selection_jobs:int=1

def canonical(value):return json.dumps(value,sort_keys=True,allow_nan=False).encode()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with tmp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def protocol():
    p=json.loads((ROOT/'code/PROTOCOL.json').read_text());unsigned={k:v for k,v in p.items() if k!='scientific_protocol_sha256'}
    assert hashlib.sha256(canonical(unsigned)).hexdigest()==p['scientific_protocol_sha256']
    assert p['levels']==[0,4] and p['outer_splits']==150 and p['members']==20 and not p['fixed70_30_used']
    for n,s in p['copied_source_sha256'].items():assert sha(ROOT/'code'/n)==s,n
    return p

def verify_execution():
    path=ROOT/'code/EXECUTION_MANIFEST.json';value=json.loads(path.read_text())
    assert sha(path)==os.environ['OCTET_EXECUTION_SHA256']
    for n,h in value['code_sha256'].items():assert sha(ROOT/'code'/n)==h,n
    p=protocol();assert value['scientific_protocol_sha256']==p['scientific_protocol_sha256']
    for name,expected in p['versions'].items():assert importlib.metadata.version(name)==expected,(name,importlib.metadata.version(name),expected)
    assert sys.version_info[:2]==(3,10),sys.version
    return p

def load_data(p):
    path=ROOT/p['input_file'];assert sha(path)==p['input_sha256']
    with np.load(path,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    assert d['X'].shape==(82,120) and d['fit'].shape==(150,20,65) and d['validation'].shape==(150,20,8)
    assert np.isfinite(d['X']).all() and np.isfinite(d['y']).all()
    d['ids']=d['compound_ids'].tolist();d['names']=d['feature_names'].tolist()
    assert len(set(d['ids']))==82
    for split in range(150):
        outer=set(d['outer_train'][split]);test=set(d['outer_test'][split]);assert outer.isdisjoint(test) and outer|test==set(range(82))
        for m in range(20):
            fit=set(d['fit'][split,m]);val=set(d['validation'][split,m]);assert fit.isdisjoint(val) and fit|val==outer
    return d

def make_input(p,d,level,split,member):
    names=p['features'][str(level)];cols=[d['names'].index(n) for n in names]
    fit=d['fit'][split,member];val=d['validation'][split,member];test=d['outer_test'][split]
    assert not (set(fit)|set(val))&set(test)
    a=d['X'][:,cols]
    value=dict(dataset='D1',level=level,split=split,member=member,scaled=True,features=names,
        fit_compounds=[d['ids'][i] for i in fit],validation_compounds=[d['ids'][i] for i in val],
        fit_descriptors=a[fit].tolist(),fit_targets=d['y'][fit].tolist(),validation_descriptors=a[val].tolist(),validation_targets=d['y'][val].tolist(),
        compound_ids=d['ids'],query_descriptors=a.tolist(),scientific_protocol_sha256=p['scientific_protocol_sha256'])
    value['input_signature']=hashlib.sha256(canonical(value)).hexdigest();return value

INPUT_KEYS=set('dataset level split member scaled features fit_compounds validation_compounds fit_descriptors fit_targets validation_descriptors validation_targets compound_ids query_descriptors scientific_protocol_sha256 input_signature'.split())
def frames(inp,p):
    assert set(inp)==INPUT_KEYS,'Unexpected inputs; no outer-test targets accepted'
    assert inp['dataset']=='D1' and inp['level'] in [0,4] and inp['scaled'] is True
    assert inp['scientific_protocol_sha256']==p['scientific_protocol_sha256']
    assert inp['input_signature']==hashlib.sha256(canonical({k:v for k,v in inp.items() if k!='input_signature'})).hexdigest()
    assert inp['features']==p['features'][str(inp['level'])]
    ids=inp['compound_ids'];fit=inp['fit_compounds'];val=inp['validation_compounds'];names=inp['features']
    assert len(ids)==len(set(ids))==82 and len(fit)==len(set(fit))==65 and len(val)==len(set(val))==8
    assert set(fit).isdisjoint(val) and (set(fit)|set(val))<=set(ids)
    def frame(a,index):return pd.DataFrame(np.array(a,dtype=float,order='F'),index=index,columns=names)
    X=frame(inp['fit_descriptors'],fit);V=frame(inp['validation_descriptors'],val);Q=frame(inp['query_descriptors'],ids)
    y=pd.Series(inp['fit_targets'],index=fit,dtype=float);v=pd.Series(inp['validation_targets'],index=val,dtype=float)
    assert np.isfinite(X).all().all() and np.isfinite(V).all().all() and np.isfinite(Q).all().all() and np.isfinite(y).all() and np.isfinite(v).all()
    np.testing.assert_array_equal(X,Q.loc[fit]);np.testing.assert_array_equal(V,Q.loc[val])
    return X,y,V,v,Q

def make_predictor(point,scale=True):
    return Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler(with_mean=True,with_std=True) if scale else 'passthrough'),('krr',KernelRidge(**point))])

def validate_result(value,inp):
    for k in ['dataset','level','split','member','input_signature','scientific_protocol_sha256']:assert value[k]==inp[k],k
    assert value['scaled'] and value['scaler']['enabled'] and value['outer_test_targets_loaded'] is False and value['fixed70_30_used'] is False
    assert value['fit_compounds']==inp['fit_compounds'] and value['validation_compounds']==inp['validation_compounds'] and value['feature_pool']==inp['features']
    ix=value['selected_indices'];assert ix==sorted(set(ix)) and all(0<=i<len(inp['features']) for i in ix)
    assert value['features']==[inp['features'][i] for i in ix]
    assert value['scaler']['n_samples_seen']==65 and len(value['X_fit'])==65 and len(value['dual'])==65
    assert len(value['sfs']['best_subset_at_each_size'])==len(inp['features']) and value['sfs']['verification']['passed']
    assert np.asarray(value['cv_mse']).shape==(33,10) and np.isfinite(value['cv_mse']).all()
    assert value['candidate']==int(np.argmin(np.asarray(value['cv_mse']).mean(axis=1)))
    assert len(value['tuning_fold_preprocessing'])==10
    for f in value['tuning_fold_preprocessing']:
        assert len(f['fit_compounds'])==52 and len(f['validation_compounds'])==13 and set(f['fit_compounds']).isdisjoint(f['validation_compounds'])
        assert set(f['fit_compounds'])|set(f['validation_compounds'])==set(inp['fit_compounds'])
    assert np.asarray(value['prediction']).shape==np.asarray(value['score']).shape==(82,)
    assert np.isfinite(value['prediction']).all() and np.isfinite(value['score']).all() and (np.asarray(value['score'])>0).all()
    assert value['calibration_scale']>0 and np.isfinite(value['calibration_scale'])
