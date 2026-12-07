"""Reproduce the saved scientific diagnostics without manuscript sources.

Use --mode saved for prediction/feature/failure summaries; --mode sisso for
native symbolic frequencies/units and saved-prediction audits; --mode pfi for
all 1,350 saved permutation-loss records. Every output directory must be new.
PFI's legacy average_split_SD is the sample SD of the per-split equal-nine-level
mean loss (zero contributions at ineligible/unselected levels), not the mean of
nine SDs. Member-list selection fractions use feature-eligibility denominators.
No SFS, parameter search, model fitting or calibration is performed. --mode
pfi-pilot recomputes split-0 PFI of fixed local fitted KRRs for verification;
that mode requires the local KRR HDF5 package, which is not distributed in Git.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from contextlib import redirect_stdout
import argparse,ast,gzip,hashlib,importlib.util,io,json,os,re,subprocess,sys,time,zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import pandas as pd
import joblib
from scipy.linalg import solve_triangular
from sklearn.kernel_ridge import KernelRidge
import hdf5_ensemble as storage
BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[1]
DATASET='D1'
DATA=OUT=None
PFI_SOURCE=None
SELECTION_SOURCE=None
ANALYSIS_GIT_REF="HEAD"
PFI_ZIP=None
UNARY={'inv','abs','exp','neg_exp','nexp','log','sq','cb','sqrt','cbrt'}
BINARY={'add','sub','abd','abs_diff','mult','div'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def public_bytes(path):
 path=Path(path)
 if path.is_file():return path.read_bytes()
 relative=path.resolve().relative_to(REPO).as_posix()
 result=subprocess.run(['git','show',ANALYSIS_GIT_REF+':'+relative],cwd=REPO,capture_output=True)
 if result.returncode:raise FileNotFoundError('Published analysis file missing: '+relative)
 return result.stdout

def read_pfi(level,split):
 global PFI_ZIP
 source=Path(PFI_SOURCE) if PFI_SOURCE else BASE/'analysis/PFI_CACHE.zip'
 name=f'level_{level:02d}/split_{split:03d}.npz'
 if source.is_dir():return np.load(source/name,allow_pickle=False)
 if PFI_ZIP is None:PFI_ZIP=zipfile.ZipFile(io.BytesIO(public_bytes(source)))
 return np.load(io.BytesIO(PFI_ZIP.read(name)),allow_pickle=False)


def dataset(name):
    a=pd.read_csv(REPO/'data/all_atomic_features.csv',index_col=0)
    b=pd.read_csv(REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',index_col=0)
    x=a.join(b);y=x.pop('energy_diff')
    # Order zero and order nine were never eligible in the retained 0..8 models.
    keep=[]
    for f in x:
        match=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',f)
        if match is None or 1<=int(match.group(1))<=8:keep.append(f)
    x=x.loc[:,keep]
    if name=='D2': x=x.drop(['BN','C2','LiBr','LiCl']);y=y.loc[x.index]
    assert np.isfinite(x.to_numpy()).all()
    return x,y

def core_module():
    p=BASE/'code/final_krr_weighting.py'
    spec=importlib.util.spec_from_file_location('analysis_fixed_core',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert sha(p)=='3c0f0ef17f59202d6d41d636bfbe0d6385feae43c0fc0e6d61feea2c2802be66'
    return mod

def _forbid_fit(*args,**kwargs): raise AssertionError('Fitting is forbidden in this analysis')

def runtime(name,level,split):
    p=REPO/f'leakage_free_ensemble_models/{name}/models/level_{level:02d}/split_{split:03d}/ENSEMBLE.json'
    core=core_module();packed=storage.package_for_model(p)
    if packed is not None:
        s,members=storage.runtime_from_hdf5(*packed,core=core,dataset=name)
        return s,members,core
    s=storage.read_json(p);members=[]
    assert s['fixed70_30_used'] is False and len(s['members'])==20
    for item in s['members']:
        q=(p.parent/item['checkpoint_path']).resolve()
        assert sha(q)==item['model_sha256']
        obj=joblib.load(q);model=obj if item['model_format']=='pipeline' else obj['model']
        m=core.prepare_member(model,item['features'])
        m['calibration_scale']=float(item['calibration_scale']);members.append(m)
    return s,members,core

def fast_component(m,B):
    model=m['model'];k=model.named_steps['krr'];A=k.X_fit_
    cross=k._get_kernel(B,A)
    if k.kernel=='rbf': diagonal=np.ones(len(B))
    elif k.kernel in ('poly','polynomial'):
        gamma=(1/B.shape[1]) if k.gamma is None else float(k.gamma)
        diagonal=(gamma*np.sum(B*B,axis=1)+float(k.coef0))**int(k.degree)
    else:raise ValueError(k.kernel)
    solved=solve_triangular(m['factor'],cross.T,lower=True,check_finite=False)
    latent=diagonal-np.sum(solved*solved,axis=0)
    assert np.all(latent>=-1e-9*np.maximum(1,np.abs(diagonal)))
    u=float(k.alpha)+np.maximum(latent,0)
    pred=np.asarray(cross@k.dual_coef_).reshape(-1)
    return pred,m['calibration_scale']*u

def one_pfi(task):
    name,level,split,repeats=task;start=time.monotonic()
    KernelRidge.fit=_forbid_fit
    x,y=dataset(name);spec,members,core=runtime(name,level,split)
    test=x.loc[spec['test_compounds']];truth=y.loc[test.index].to_numpy()
    names=sorted(set().union(*(set(m['features']) for m in members)))
    size=len(test);blocks=1+len(names)*repeats
    pred=np.empty((blocks,size,20));risk=np.empty_like(pred)
    seed=20261105+split # common permutations across feature levels in a dataset
    generator=np.random.default_rng(seed)
    permutations=np.stack([generator.permutation(size) for _ in range(repeats)])
    for j,m in enumerate(members):
        frame=core.descriptor_frame(test,m['features'])
        A=np.asarray(m['model'][:-1].transform(frame),float)
        np.testing.assert_array_equal(A,frame.to_numpy()) # current raw finite inputs
        subset=[(i,f) for i,f in enumerate(names) if f in m['features']]
        pieces=[A]
        for _,f in subset:
            col=m['features'].index(f)
            for perm in permutations:
                B=A.copy();B[:,col]=A[perm,col];pieces.append(B)
        pp,rr=fast_component(m,np.vstack(pieces));pp=pp.reshape(-1,size);rr=rr.reshape(-1,size)
        pred[:,:,j]=pp[0];risk[:,:,j]=rr[0]
        for k,(i,_) in enumerate(subset):
            dest=slice(1+i*repeats,1+(i+1)*repeats)
            src=slice(1+k*repeats,1+(k+1)*repeats)
            pred[dest,:,j]=pp[src];risk[dest,:,j]=rr[src]
    ensemble,weights=core.combine(pred.reshape(-1,20),risk.reshape(-1,20))
    ensemble=ensemble.reshape(blocks,size)
    baseline=np.abs(ensemble[0]-truth).mean()
    loss=np.abs(ensemble[1:]-truth).mean(axis=1).reshape(len(names),repeats)-baseline
    saved=storage.read_csv(REPO/f'leakage_free_ensemble_models/{name}/results/level_{level:02d}/split_{split:03d}/predictions.csv')
    held=saved[saved.partition=='test']
    # Save-data schema is checked without assuming row order.
    idcol='compound' if 'compound' in held else 'compound_id'
    predcol='prediction_eV' if 'prediction_eV' in held else 'prediction'
    reference=held.set_index(idcol).loc[test.index,predcol].to_numpy()
    baseline_max_abs=float(np.max(np.abs(ensemble[0]-reference)))
    # Batched polynomial diagonal evaluation changes floating point summation.
    # This absolute tolerance is orders below the reported error precision.
    np.testing.assert_allclose(ensemble[0],reference,rtol=1e-9,atol=1e-7)
    native_checks=[]
    if split==0:
        # Native predictor verifies baseline, individual blocks and weight routing.
        for i in [None,0,len(names)//2,len(names)-1]:
            B=test.copy()
            block=0
            if i is not None:
                B.loc[:,names[i]]=B[names[i]].to_numpy()[permutations[0]]
                block=1+i*repeats
            native=core.predict_runtime(members,B)
            np.testing.assert_allclose(ensemble[block],native[0],rtol=1e-9,atol=1e-7)
            np.testing.assert_allclose(weights.reshape(blocks,size,20)[block],native[2],rtol=1e-8,atol=1e-7)
            native_checks.append('baseline' if i is None else names[i])
    target=OUT/f'pfi/{name}/level_{level:02d}/split_{split:03d}.npz';target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,features=np.asarray(names),loss=loss,baseline_mae=baseline,
                        test_compounds=np.asarray(test.index,dtype=str),permutations=permutations)
    return dict(dataset=name,level=level,split=split,features=len(names),seconds=time.monotonic()-start,baseline_max_abs_eV=baseline_max_abs,native_checks=native_checks)

def aggregate_pfi(name,repeats):
    rows=[]
    all_columns=dataset(name)[0].columns
    for level in range(9):
        loss={}
        for split in range(150):
            p=OUT/f'pfi/{name}/level_{level:02d}/split_{split:03d}.npz'
            obj=read_pfi(level,split)
            assert obj['loss'].shape==(len(obj['features']),repeats)
            for f in all_columns:
                match=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',f)
                if match and not 1<=int(match.group(1))<=level:continue
                loss.setdefault(f,np.zeros((150,repeats)))
            for f,v in zip(obj['features'],obj['loss']):loss[str(f)][split]=v
        for f,matrix in loss.items():
            means=matrix.mean(axis=1)
            rows.append(dict(dataset=name,level=level,feature=f,mean_MAE_increase=float(matrix.mean()),split_SD=float(means.std(ddof=1)),mean_permutation_SD=float(matrix.std(axis=1,ddof=1).mean()),outer_splits=150,permutations_per_split=repeats))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/f'PFI_{name}_ALL_LEVELS.csv',index=False)
    dump(OUT/f'PFI_{name}_VERIFIED.json',dict(passed=True,method='fixed_native_KRRs_with_query_weights_recomputed',outer_splits_per_level=150,feature_levels=9,members_per_split=20,permutations=repeats,evaluation='outer_test_only',new_fits=0,calibration_refits=0,negative_R2_splits_retained=True,generator_sha256=sha(__file__)))

def aggregate_across_levels(dataset):
    summary=pd.read_csv(DATA/f'PFI_{dataset}_ALL_LEVELS.csv')
    by_feature={}
    for level in range(9):
        sums={}
        for split in range(150):
            with read_pfi(level,split) as cached:
                features=cached['features'];loss=cached['loss']
                assert loss.shape==(len(features),20) and np.isfinite(loss).all()
                for feature,values in zip(features,loss):
                    name=str(feature)
                    sums.setdefault(name,np.zeros(150))[split]=values.mean()
                    by_feature.setdefault(name,np.zeros(150))[split]+=values.mean()/9
        # Check the source arrays against the already published saved summaries.
        for _,row in summary[summary.level==level].iterrows():
            values=sums.get(row.feature,np.zeros(150))
            np.testing.assert_allclose([values.mean(),values.std(ddof=1)],
                [row.mean_MAE_increase,row.split_SD],atol=2e-14,rtol=1e-12)
    freq=pd.read_csv(io.BytesIO(public_bytes(SELECTION_SOURCE if SELECTION_SOURCE else BASE/'analysis/MEMBER_FEATURE_SELECTION_FREQUENCY.csv'))).query('dataset==@dataset')
    counts=freq.groupby('feature')[['selected_members','eligible_members']].sum()
    rows=[]
    for feature,values in by_feature.items():
        n=counts.loc[feature];match=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',feature)
        expected=3000*(9-int(match.group(1))) if match else 27000
        assert n.eligible_members==expected and 0<=n.selected_members<=expected
        rows.append(dict(feature=feature,selected_members=int(n.selected_members),eligible_members=expected,
            selection_fraction=float(n.selected_members/expected),mean_MAE_increase=float(values.mean()),
            average_split_SD=float(values.std(ddof=1))))
    frame=pd.DataFrame(rows).sort_values('mean_MAE_increase',ascending=False)
    frame.to_csv(DATA/f'PFI_{dataset}_NINE_LEVEL_AVERAGE.csv',index=False)
    return frame.head(18).copy()

def label(name):
    m=re.fullmatch(r'(Diff|Ratio)_RS_ZB_([ab])_(\d+)_(ave|min|max)',name)
    if m:
        op,k,n,agg=m.groups();agg='avg' if agg=='ave' else agg
        return rf'$({k}_{{{n}}})^{{\mathrm{{{agg}}}}}_{{'+(r'\Delta' if op=='Diff' else 'r')+'}$'
    rules={
        'IP_A (eV_IP)':r'$IP_A$','IP_B (eV_IP)':r'$IP_B$',
        'EA_A (eV_IP)':r'$EA_A$','EA_B (eV_IP)':r'$EA_B$',
        'E_HOMO_A (eV)':r'$E_{A}^{\mathrm{HOMO}}$','E_HOMO_B (eV)':r'$E_{B}^{\mathrm{HOMO}}$',
        'E_LUMO_A (eV)':r'$E_{A}^{\mathrm{LUMO}}$','E_LUMO_B (eV)':r'$E_{B}^{\mathrm{LUMO}}$',
        'EN_A':r'$EN_A$','EN_B':r'$EN_B$','Val_elec_A':r'$N_{v,A}$','Val_elec_B':r'$N_{v,B}$',
        'Z_A (nuc_charge)':r'$Z_A$','Z_B (nuc_charge)':r'$Z_B$',
        'r_pi':r'$r_{\pi}$','r_sigma':r'$r_{\sigma}$',
        'period_A (unitless)':r'$P_A$','period_B (unitless)':r'$P_B$'}
    if name in rules:return rules[name]
    m=re.fullmatch(r'r_([spd])_([AB])',name)
    return rf'$r_{{{m.group(2)}}}^{{{m.group(1)}}}$' if m else name.replace('_',' ')

def metrics(dataset):
    path = REPO / f'leakage_free_ensemble_models/{dataset}/SISSO/results/PER_SPLIT_METRICS.csv'
    f = pd.read_csv(path)
    assert len(f) == 5400
    assert not f.duplicated(['level','split','dimension','partition']).any()
    assert np.isfinite(f[['MAE','RMSE','R2','MaxAE']].to_numpy()).all()
    for _, g in f.groupby(['level','dimension','partition']):
        assert sorted(g.split) == list(range(150))
    return f

def tree(postfix,features):
    stack=[]
    for token in postfix.split('|'):
        if token.isdigit():stack.append(('feature',features[int(token)]))
        elif token in UNARY:stack.append((token,stack.pop()))
        elif token in BINARY:
            b,a=stack.pop(),stack.pop();op='abd' if token=='abs_diff' else token
            if op in {'add','mult','abd'}:a,b=sorted([a,b],key=repr)
            stack.append((op,a,b))
        else:raise ValueError(token)
    assert len(stack)==1
    return stack[0]

def leaves(t):
    return {t[1]} if t[0]=='feature' else set().union(*(leaves(c) for c in t[1:]))

def latex(t):
    op=t[0]
    if op=='feature':return label(t[1]).strip('$')
    a=latex(t[1]);b=latex(t[2]) if len(t)==3 else None
    if op in {'add','sub'}:return r'\left('+a+('+' if op=='add' else '-')+b+r'\right)'
    if op=='abd':return r'\left|'+a+'-'+b+r'\right|'
    if op=='mult':return r'\left('+a+r'\right)\left('+b+r'\right)'
    if op=='div':return r'\frac{'+a+'}{'+b+'}'
    if op=='inv':return r'\frac{1}{'+a+'}'
    if op=='abs':return r'\left|'+a+r'\right|'
    if op in {'sq','cb'}:return r'\left('+a+r'\right)^{'+('2' if op=='sq' else '3')+'}'
    if op in {'sqrt','cbrt'}:return (r'\sqrt{' if op=='sqrt' else r'\sqrt[3]{')+a+'}'
    if op in {'neg_exp','nexp'}:return r'\exp\left(-'+a+r'\right)'
    return '\\'+op+r'\left('+a+r'\right)'

def units(t,mapping):
    if t[0]=='feature':
        u=mapping[t[1]]
        assert u in {'unitless','Unitless','AA','eV','HamE'},u
        return {} if u.lower()=='unitless' else {u:Fraction(1)}
    op=t[0];a=units(t[1],mapping)
    if len(t)==3:
        b=units(t[2],mapping)
        if op in {'add','sub','abd'}:assert a==b,(op,a,b);return a
        out=a.copy()
        for k,v in b.items():out[k]=out.get(k,Fraction(0))+(v if op=='mult' else -v)
        return {k:v for k,v in out.items() if v}
    if op in {'exp','neg_exp','nexp','log'}:assert not a,(op,a);return {}
    power={'inv':-1,'sq':2,'cb':3,'sqrt':Fraction(1,2),'cbrt':Fraction(1,3)}.get(op,1)
    return {k:v*power for k,v in a.items()}

def descriptors():
    """Actual primary names replace member-local f0/f1 aliases before counting."""
    global_stats={};feature_rows=[];representatives=[];provenance={}
    for ds in [DATASET]:
        pooled={dim:Counter() for dim in [2,3]};level_counts={};allfeatures=set();native_hashes={}
        for level in range(9):
            p=REPO/f'leakage_free_ensemble_models/{ds}/SISSO/level_{level:02d}/checkpoints.zip'
            native_hashes[str(level)]=sha(p)
            with zipfile.ZipFile(p) as z:
                for dim in [2,3]:
                    fc=Counter();cnt=Counter()
                    for split in range(150):
                        for member in range(20):
                            name=f'split_{split:03d}/member_{member:02d}/MODEL_{dim}D.json'
                            d=json.loads(z.read(name));assert d['dimension']==dim and len(d['postfix'])==dim
                            assert len(d['fit_compounds'])==(65 if ds=='D1' else 63)
                            assert len(d['validation_compounds'])==(8 if ds=='D1' else 7)
                            assert set(d['fit_compounds']).isdisjoint(d['validation_compounds'])
                            mapping={v['feature']:v['unit'] for v in d['mapping']}
                            ts=[tree(s,d['features']) for s in d['postfix']]
                            for t in ts:
                                units(t,mapping);cnt[t]+=1;fc.update(leaves(t));allfeatures.update(leaves(t))
                            if dim==3 and split==0 and member==0 and level in [0,4 if ds=='D1' else 6]:
                                representatives.append(dict(dataset=ds,level=level,split=0,member=0,coefficients=d['coefficients'],expressions=[latex(t) for t in ts],expression_units=d['expression_units'],fit_count=len(d['fit_compounds']),validation_count=len(d['validation_compounds'])))
                    assert sum(cnt.values())==150*20*dim
                    pooled[dim].update(cnt);level_counts[(dim,level)]=fc
            print(ds,'native descriptor and unit audit',level,flush=True)
        ds_stats={}
        for dim,cnt in pooled.items():
            total=27000*dim
            rows=[dict(expression_tree=repr(t),latex=latex(t),count=n,fraction=n/total) for t,n in cnt.most_common()]
            pd.DataFrame(rows).to_csv(DATA/f'SISSO_{ds}_{dim}D_TERM_FREQUENCIES.csv',index=False)
            ds_stats[str(dim)]=dict(models=27000,term_selections=total,distinct_operator_trees=len(cnt),top_count=rows[0]['count'],top_share=rows[0]['fraction'])
            for level in range(9):
                fc=level_counts[(dim,level)]
                for feature in sorted(allfeatures):
                    feature_rows.append(dict(dataset=ds,dimension=dim,level=level,feature=feature,count=fc[feature],total=3000*dim,frac=fc[feature]/(3000*dim)))
        global_stats[ds]=ds_stats;provenance[ds]=native_hashes
    pd.DataFrame(feature_rows).to_csv(DATA/'SISSO_PRIMARY_SELECTION_FREQUENCIES.csv',index=False)
    (DATA/'SISSO_DESCRIPTOR_SUMMARY.json').write_text(json.dumps(dict(statistics=global_stats,representative_3D_models=representatives,canonicalization='Exact operator trees with primary feature names; operand sorting for commutative add/multiply/absolute difference only. No broader algebraic equivalence claimed.',unit_audit='Every operator tree checked; additions/subtractions match units and exponential/log operands are dimensionless.',native_checkpoint_sha256=provenance,models_fitted=False),indent=2)+'\n')

def predictions_and_splits():
    """Independently reconstruct every metric and compound-labelled worst case."""
    summaries=[];sensitivity=[];worst=[];counts=[];membership=[];maxdiff=0.;sources={}
    for ds in [DATASET]:
        base=REPO/f'leakage_free_ensemble_models/{ds}'
        f=metrics(ds)
        sources[ds]=sha(base/'SISSO/results/PER_SPLIT_METRICS.csv')
        ref=json.loads((base/'reference_fixed_three_features/run_manifest.json').read_text())
        expected={r['split']:r for r in ref['partitions']}
        for dim in [2,3]:
            for level in range(9):
                rows=f.query('dimension==@dim and level==@level and partition=="test"')
                pos=rows[rows.R2>0]
                counts.append(dict(dataset=ds,dimension=dim,level=level,n=150,negative_R2=int((rows.R2<0).sum()),missing=0,nonfinite=0))
                sensitivity.append(dict(dataset=ds,dimension=dim,level=level,n_all=150,n_positive_R2=len(pos),n_negative_R2=int((rows.R2<0).sum()),all_MAE=rows.MAE.mean(),all_RMSE=rows.RMSE.mean(),positive_MAE=pos.MAE.mean(),positive_RMSE=pos.RMSE.mean()))
                for metric in ['MAE','RMSE','R2']:
                    a=rows[metric].to_numpy();summaries.append(dict(dataset=ds,dimension=dim,level=level,metric=metric,n=150,minimum=a.min(),q25=np.quantile(a,.25),median=np.median(a),q75=np.quantile(a,.75),maximum=a.max(),mean=a.mean(),SD=a.std(ddof=0)))
                alltest=[]
                for split in range(150):
                    p=base/f'SISSO/level_{level:02d}/results/{dim}D/split_{split:03d}/predictions.csv'
                    d=pd.read_csv(p);assert d.compound.is_unique
                    for part in ['train','test']:
                        g=d.query('partition==@part');key='training_compounds' if part=='train' else 'test_compounds'
                        assert set(g.compound)==set(expected[split][key])
                        e=g.prediction_eV.to_numpy()-g.reference_eV.to_numpy();y=g.reference_eV.to_numpy()
                        actual=np.array([abs(e).mean(),np.sqrt(np.mean(e**2)),1-(e@e)/np.sum((y-y.mean())**2),abs(e).max()])
                        reported=f.query('level==@level and dimension==@dim and split==@split and partition==@part')[['MAE','RMSE','R2','MaxAE']].to_numpy()[0]
                        maxdiff=max(maxdiff,float(abs(actual-reported).max()))
                        np.testing.assert_allclose(actual,reported,rtol=3e-12,atol=2e-12)
                    test=d.query('partition=="test"').copy();test['abs_error']=abs(test.prediction_eV-test.reference_eV);test['split']=split;alltest.append(test)
                    r2=float(rows.loc[rows.split==split,'R2'].iloc[0])
                    membership.append(dict(dataset=ds,dimension=dim,level=level,split=split,R2=r2,test_compounds=test.compound.tolist()))
                combined=pd.concat(alltest,ignore_index=True);r=combined.loc[combined.abs_error.idxmax()]
                worst.append(dict(dataset=ds,dimension=dim,level=level,split=int(r.split),compound=r.compound,reference_eV=r.reference_eV,prediction_eV=r.prediction_eV,absolute_error_eV=r.abs_error))
        print(ds,'all SISSO metrics rederived from predictions',flush=True)
    for name,rows in [('SISSO_ALL_SPLIT_DISTRIBUTIONS',summaries),('SISSO_POSITIVE_R2_SENSITIVITY',sensitivity),('SISSO_WORST_INDIVIDUAL_TEST_CASES',worst),('SISSO_NEGATIVE_R2_COUNTS',counts)]:
        pd.DataFrame(rows).to_csv(DATA/(name+'.csv'),index=False)
    (DATA/'SISSO_TEST_MEMBERSHIP.json').write_text(json.dumps(membership,separators=(',',':'))+'\n')
    proof=dict(passed=True,ensembles=2700,train_test_metrics_checked=5400,all_outer_compound_IDs_match_KRR_reference=True,maximum_metric_difference=maxdiff,source_metrics_sha256=sources,models_fitted=False,weights_changed=False)
    (DATA/'SISSO_PREDICTION_AUDIT.json').write_text(json.dumps(proof,indent=2)+'\n')


def saved_diagnostics():
 X,Y=dataset(DATASET);freq=[];errors=[];phase=[];negative=[];membership=[];distributions=[];sensitivity=[];worst=[];parameters=[];comparisons=[];maxdiff=0.
 metrics_frame=pd.read_csv(BASE/'results/PER_SPLIT_METRICS.csv')
 ref=storage.read_json(BASE/'reference_fixed_three_features/run_manifest.json');expected={x['split']:x for x in ref['partitions']}
 references={s:storage.read_json(BASE/f'reference_fixed_three_features/models/published_squared/split_{s:03d}/ENSEMBLE.json') for s in range(150)}
 def record_params(label,definition):
  for m in definition['members']:
   p=m['params'];keys=['kernel','alpha','gamma'] if p['kernel']=='rbf' else ['kernel','alpha','gamma','degree','coef0'];parameters.append(dict(level=label,**{k:p[k] for k in keys}))
 for s,d in references.items():record_params('reference',d)
 for level in range(9):
  selected=Counter();cases=[]
  rows=metrics_frame.query('level==@level and partition=="test"').sort_values('split');assert rows.split.tolist()==list(range(150));positive=rows[rows.R2>0]
  sensitivity.append(dict(dataset=DATASET,level=level,n_all=150,n_positive_R2=len(positive),n_negative_R2=int((rows.R2<0).sum()),all_MAE=rows.MAE.mean(),all_RMSE=rows.RMSE.mean(),positive_MAE=positive.MAE.mean(),positive_RMSE=positive.RMSE.mean()))
  for metric in ['MAE','RMSE','R2']:
   v=rows[metric].to_numpy();distributions.append(dict(dataset=DATASET,level=level,metric=metric,n=150,minimum=v.min(),q25=np.quantile(v,.25),median=np.median(v),q75=np.quantile(v,.75),maximum=v.max(),mean=v.mean(),SD=v.std()))
  for split in range(150):
   definition=storage.read_json(BASE/f'models/level_{level:02d}/split_{split:03d}/ENSEMBLE.json');benchmark=references[split]
   assert definition['fixed70_30_used'] is False and definition['candidate_count']==33
   for m,b in zip(definition['members'],benchmark['members']):
    assert m['fit_compounds']==b['fit_compounds'] and m['own_validation_compounds']==b['own_validation_compounds'];selected.update(m['features'])
   record_params(f'level_{level:02d}',definition)
   frame=storage.read_csv(BASE/f'results/level_{level:02d}/split_{split:03d}/predictions.csv')
   for partition,key in [('train','training_compounds'),('test','test_compounds')]:
    g=frame[frame.partition==partition];assert set(g.compound)==set(expected[split][key]);e=g.prediction_eV.to_numpy()-g.reference_eV.to_numpy();y=g.reference_eV.to_numpy();actual=np.array([abs(e).mean(),np.sqrt(np.mean(e*e)),1-(e@e)/np.sum((y-y.mean())**2),abs(e).max()]);reported=metrics_frame.query('level==@level and split==@split and partition==@partition')[['MAE','RMSE','R2','MaxAE']].to_numpy()[0];np.testing.assert_allclose(actual,reported,atol=2e-12,rtol=3e-12);maxdiff=max(maxdiff,float(abs(actual-reported).max()))
   test=frame[frame.partition=='test'].copy();test['error']=test.prediction_eV-test.reference_eV;test['absolute_error']=abs(test.error);test['split']=split;cases.append(test)
   for row in test.itertuples():
    phase.append(dict(dataset=DATASET,level=level,split=split,compound=row.compound,target=row.reference_eV,prediction=row.prediction_eV,abs_target=abs(row.reference_eV),sign_error=bool(np.sign(row.prediction_eV)!=np.sign(row.reference_eV))))
    if DATASET=='D1' and row.compound in ['BN','C2','LiBr','LiCl']:errors.append(dict(level=level,split=split,compound=row.compound,target=row.reference_eV,prediction=row.prediction_eV,error=row.error,absolute_error=row.absolute_error))
   r2=float(rows.loc[rows.split==split,'R2'].iloc[0]);member=dict(dataset=DATASET,level=level,split=split,test_compounds=test.compound.tolist());membership.append(member)
   if r2<0:negative.append(dict(**member,R2=r2))
  combined=pd.concat(cases,ignore_index=True);r=combined.loc[combined.absolute_error.idxmax()];worst.append(dict(dataset=DATASET,level=level,split=int(r.split),compound=r.compound,reference_eV=r.reference_eV,prediction_eV=r.prediction_eV,absolute_error_eV=r.absolute_error))
  for f in X:
   m=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',f)
   if m is None or 1<=int(m.group(1))<=level:freq.append(dict(dataset=DATASET,level=level,feature=f,selected_members=selected[f],eligible_members=3000,selection_fraction=selected[f]/3000))
 pd.DataFrame(freq).to_csv(OUT/'MEMBER_FEATURE_SELECTION_FREQUENCY.csv',index=False);pd.DataFrame(distributions).to_csv(OUT/'KRR_ALL_SPLIT_DISTRIBUTIONS.csv',index=False);pd.DataFrame(sensitivity).to_csv(OUT/'KRR_POSITIVE_R2_SENSITIVITY.csv',index=False);pd.DataFrame(worst).to_csv(OUT/'KRR_WORST_TEST_CASES.csv',index=False)
 ph=pd.DataFrame(phase);ph.to_csv(OUT/'PHASE_SIGN_ERRORS_ALL_TEST_APPEARANCES.csv',index=False);ph.groupby(['dataset','level']).agg(test_appearances=('sign_error','size'),sign_errors=('sign_error','sum'),sign_error_fraction=('sign_error','mean')).reset_index().to_csv(OUT/'PHASE_SIGN_ERRORS_SUMMARY.csv',index=False)
 dump(OUT/'NEGATIVE_R2_TEST_MEMBERSHIP.json',negative);dump(OUT/'ALL_TEST_MEMBERSHIP.json',membership)
 if errors:
  e=pd.DataFrame(errors);e.to_csv(OUT/'FOUR_COMPOUND_TEST_PREDICTIONS.csv',index=False);g=e.groupby(['level','compound']);s=g.agg(exposures=('error','size'),target=('target','first'),MAE=('absolute_error','mean'),median_AE=('absolute_error','median'),max_AE=('absolute_error','max'),mean_error=('error','mean')).reset_index();s['RMSE']=g.error.apply(lambda v:np.sqrt(np.mean(v*v))).to_numpy();s.to_csv(OUT/'FOUR_COMPOUND_TEST_SUMMARY.csv',index=False)
 grid=json.loads((BASE/'code/KRR_GRID.json').read_text());value_rows=[];edge_rows=[]
 for level in [f'level_{n:02d}' for n in range(9)]+['reference']:
  for kernel in ['rbf','poly']:
   selected=[p for p in parameters if p['level']==level and p['kernel']==kernel]
   for parameter in ['alpha','gamma']+(['degree','coef0'] if kernel=='poly' else []):
    allowed=sorted({p[parameter] for p in grid['candidates'] if p['kernel']==kernel});counts=Counter(p[parameter] for p in selected)
    for value in allowed:value_rows.append(dict(dataset=DATASET,level=level,kernel=kernel,parameter=parameter,value=value,count=counts[value],kernel_members=len(selected)))
    if parameter in ['alpha','gamma']:
     edge=counts[allowed[0]]+counts[allowed[-1]];edge_rows.append(dict(dataset=DATASET,level=level,kernel=kernel,parameter=parameter,kernel_members=len(selected),low=allowed[0],high=allowed[-1],low_count=counts[allowed[0]],high_count=counts[allowed[-1]],endpoint_count=edge,endpoint_fraction=edge/len(selected) if selected else None,grid_values=len(allowed)))
 pd.DataFrame(edge_rows).to_csv(OUT/'GRID_ENDPOINT_COUNTS.csv',index=False);pd.DataFrame(value_rows).to_csv(OUT/'HYPERPARAMETER_VALUE_COUNTS.csv',index=False)
 dump(OUT/'KRR_PREDICTION_AUDIT.json',dict(passed=True,dataset=DATASET,ensembles=1350,train_test_metric_groups=2700,maximum_metric_difference=maxdiff,member_metadata_records=30000,matched_reference_member_IDs=True,new_fits=0))
 print(DATASET,'KRR diagnostics and grid counts complete',flush=True)

def failure_analysis():
 path=REPO/'Notebooks/invalid_split_analysis/analyze_invalid_splits.py';source=path.read_text();assert source.count('t = int(0.10 * n)')==1;source=source.replace('t = int(0.10 * n)','t = int(np.ceil(0.10 * n))')
 context={'__name__':'existing_failure_analysis','__file__':str(path)};exec(compile(source,str(path),'exec'),context)
 X,Y=dataset(DATASET);compounds=X.index.tolist();krr=pd.read_csv(BASE/'results/PER_SPLIT_METRICS.csv');sisso=pd.read_csv(BASE/'SISSO/results/PER_SPLIT_METRICS.csv');tests,_=context['membership'](len(X))
 def loader(ds,token,symbolic=False):
  level=0 if token=='atomic' else int(token[2:]);frame=(sisso[sisso.dimension==2] if symbolic else krr);frame=frame[frame.level==level];out={'compounds':compounds}
  for partition in ['train','test']:
   g=frame[frame.partition==partition].sort_values('split');assert g.split.tolist()==list(range(150));out[partition]={m:g[m].to_numpy(float) for m in ['R2','RMSE','MAE']}
  if not symbolic:
   residual=[]
   for split in range(150):
    f=storage.read_csv(BASE/f'results/level_{level:02d}/split_{split:03d}/predictions.csv');f=f[f.partition=='test'];assert set(f.compound)=={compounds[i] for i in tests[split]};residual.append(dict(zip(f.compound,f.prediction_eV-f.reference_eV)))
   out['residuals']=residual
  return out
 context.update(DATASETS={DATASET:len(X)},HERE=str(OUT),load_krr=lambda ds,token:loader(ds,token),load_sisso=lambda ds,token:loader(ds,token,True))
 with redirect_stdout(io.StringIO()):context['main']()
 dump(OUT/'FAILURE_ANALYSIS_SPECIFICATION.json',dict(source=str(path.relative_to(REPO)),source_sha256=sha(path),source_functions_reused=True,chance_test_size='ceil(0.10*n)',SISSO_in_legacy_failure_tables='2D',primary_means='all150 outcomes; negative R2 retained',association_not_causation=True))
 print(DATASET,'existing failure/enrichment definitions replayed',flush=True)

def main():
 global OUT,DATA,PFI_SOURCE,SELECTION_SOURCE,ANALYSIS_GIT_REF
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['saved','sisso','pfi','pfi-pilot'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--pfi-source',type=Path,help='Published PFI_CACHE.zip or directory containing level_XX/split_XXX.npz');p.add_argument('--selection-frequencies',type=Path,help='Saved mode output, or published analysis/MEMBER_FEATURE_SELECTION_FREQUENCY.csv');p.add_argument('--git-ref',default='HEAD',help='Git ref for published analysis files absent from the local filesystem');a=p.parse_args()
 if a.output.exists():p.error('Use a new output directory; completed data are never overwritten')
 OUT=DATA=a.output;OUT.mkdir(parents=True);PFI_SOURCE=a.pfi_source;SELECTION_SOURCE=a.selection_frequencies;ANALYSIS_GIT_REF=a.git_ref
 if a.mode=='saved':saved_diagnostics();failure_analysis()
 elif a.mode=='sisso':predictions_and_splits();descriptors()
 elif a.mode=='pfi':aggregate_pfi(DATASET,20);aggregate_across_levels(DATASET)
 else:
  level=4 if DATASET=='D1' else 6;result=one_pfi((DATASET,level,0,20));dump(OUT/'PILOT.json',result)
 if PFI_ZIP is not None:PFI_ZIP.close()
if __name__=='__main__':main()
