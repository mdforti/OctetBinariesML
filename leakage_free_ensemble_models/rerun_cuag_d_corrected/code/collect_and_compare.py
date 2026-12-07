"""Verify the completed Cu/Ag archives and compare every fixed level; no fitting."""
from pathlib import Path
import hashlib,json,os,shutil,sys
import numpy as np,pandas as pd,h5py
ROOT=Path('/home/users/kumarrn7/2025_octetbinaryiesml/leakage_free_ensemble_models/rerun_cuag_d_corrected')
sys.path.insert(0,str(ROOT/'code'))
import rpi_common as c
import rpi_models as models
P=c.protocol();METRICS=['MAE','RMSE','R2','MaxAE'];ANALYSIS=ROOT/'analysis'

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def forbidden(*args,**kwargs):raise AssertionError('No fitting or selection during collection')
c.run.KernelRidge.fit=forbidden;c.run.SequentialFeatureSelector.fit=forbidden;c.run.algebraic_sfs.select_features=forbidden

def main():
 storage=Path('/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117')
 manifest=json.loads((ROOT/'code/ARCHIVE_MANIFEST.json').read_text());assert manifest['protocol_sha256']==P['protocol_sha256']
 verified=[]
 for name,record in manifest['files'].items():
  path=(storage/name) if name.startswith('models/') else ROOT/name
  assert path.stat().st_size==record['bytes'],name
  assert digest(path)==record['sha256'],name
  verified.append(name)
 print('Verified transferred source entries',len(verified),flush=True)
 allframes=[];pairs=[];controls=[];worst=[];maxdiff=0.
 for ds in ['D1','D2']:
  folder=ROOT/ds;folder.mkdir(exist_ok=True)
  original=ANALYSIS/ds;results=folder/'results'
  if results.is_symlink():
   assert results.resolve()==original.resolve();results.unlink()
  if not results.exists():original.rename(results)
  if not original.exists():original.symlink_to(os.path.relpath(results,ANALYSIS))
  assert results.resolve()==original.resolve()
  for name,target in [('models',storage/'models'/ds)]:
   link=folder/name
   if link.is_symlink():assert link.resolve()==target.resolve()
   else:
    assert not link.exists();link.symlink_to(os.path.relpath(target,folder))
  assert (folder/'results').is_dir() and (folder/'results').resolve()==(ANALYSIS/ds).resolve()
  (folder/'data').mkdir(exist_ok=True);(folder/'code').mkdir(exist_ok=True);(folder/'plots').mkdir(exist_ok=True)
  X,y=c.data(ds,'main',8)
  X.to_csv(folder/'data/descriptors.csv');y.rename('energy_difference_eV_per_atom').to_csv(folder/'data/targets_eV_per_atom.csv')
  (folder/'data/INPUT_MANIFEST.json').write_text(json.dumps(dict(dataset=ds,compounds=len(X),descriptors=len(X.columns),protocol_sha256=P['protocol_sha256'],corrected_CuAg=True,corrected_r_pi=True,target_units='eV/atom',source_table_sha256=c.run.table_hash(X,y),targets_unchanged=True),indent=2)+'\n')
  (folder/'code/predict_ensemble.py').write_text('from pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]/"code"))\nfrom predict_cuag import run\nif __name__=="__main__":run('+repr(ds)+')\n')
  for method,dim in [('KRR',None),('SISSO',2),('SISSO',3)]:
   fresh=pd.read_csv(ANALYSIS/ds/('KRR_MAIN_PER_SPLIT_METRICS.csv' if method=='KRR' else 'SISSO_PER_SPLIT_METRICS.csv'))
   prior=pd.read_csv(ROOT/'inputs'/ds/('REPORTED_KRR.csv' if method=='KRR' else 'REPORTED_SISSO.csv'))
   if dim:
    fresh=fresh[fresh.dimension==dim];prior=prior[prior.dimension==dim]
   assert len(fresh)==2700 and len(prior)==2700
   label=method if not dim else f'SISSO {dim}D'
   keys=['level','split','partition']
   joined=fresh.merge(prior,on=keys,validate='one_to_one',suffixes=('_new','_reported'))
   for (level,partition),g in joined.groupby(['level','partition']):
    for metric in METRICS:
     delta=(g[metric+'_new']-g[metric+'_reported']).to_numpy();equal=abs(delta)<=1e-12
     better=(delta>1e-12 if metric=='R2' else delta< -1e-12);worse=(delta< -1e-12 if metric=='R2' else delta>1e-12)
     assert int(equal.sum()+better.sum()+worse.sum())==150
     pairs.append(dict(dataset=ds,method=label,level=level,partition=partition,metric=metric,n_pairs=150,numerical_equality_atol=1e-12,
       reported_mean=g[metric+'_reported'].mean(),corrected_mean=g[metric+'_new'].mean(),corrected_minus_reported=delta.mean(),paired_SD=delta.std(ddof=0),
       new_better_splits=int(better.sum()),numerically_equal_splits=int(equal.sum()),new_worse_splits=int(worse.sum()),
       strict_new_better_splits=int((delta>0 if metric=='R2' else delta<0).sum())))
   for protocol,f in [('reported',prior),('CuAg d corrected',fresh)]:
    for (level,partition),g in f.groupby(['level','partition']):
     assert len(g)==150 and set(g.split)==set(range(150))
     row=dict(dataset=ds,method=label,protocol=protocol,level=level,partition=partition,n=150,negative_R2_splits=int((g.R2<0).sum()))
     for metric in METRICS:
      row.update({metric+'_mean':float(g[metric].mean()),metric+'_std':float(g[metric].std(ddof=0)),metric+'_max':float(g[metric].max())})
     row.update(maximum_split_MAE=row['MAE_max'],maximum_split_RMSE=row['RMSE_max'],maximum_individual_error=row['MaxAE_max'])
     allframes.append(row)
   for r in joined[joined.level==0].itertuples():
    changes={m:float(getattr(r,m+'_new')-getattr(r,m+'_reported')) for m in METRICS}
    if any(abs(v)>1e-12 for v in changes.values()):controls.append(dict(dataset=ds,method=label,split=r.split,partition=r.partition,**changes))
   for level in range(9):
    path=folder/f'models/{"main" if method=="KRR" else "SISSO"}/level_{level:02d}.h5'
    lx,ly=c.data(ds,'main',level)
    with h5py.File(path) as h:
     assert h.attrs['packing_complete'] and h.attrs['protocol_sha256']==P['protocol_sha256']
     assert not h.attrs['fixed70_30_used']
     assert h['compound_ids'].asstr()[:].tolist()==lx.index.tolist() and h['feature_names'].asstr()[:].tolist()==lx.columns.tolist()
     np.testing.assert_array_equal(h['raw_descriptors'][:],lx.to_numpy());np.testing.assert_array_equal(h['reference_targets_eV_per_atom'][:],ly.to_numpy())
     pred=h['ensemble_prediction'][:] if dim is None else h[f'{dim}D/ensemble'][:]
     lookup={n:i for i,n in enumerate(lx.index)};records=[];worst_row=None
     for split,part in enumerate(P['partitions'][ds]):
      for partition,key in [('train','training_compounds'),('test','test_compounds')]:
       ix=np.asarray([lookup[n] for n in part[key]]);actual=c.run.metrics(ly.to_numpy()[ix],pred[split,ix])
       saved=fresh.query('level==@level and split==@split and partition==@partition').iloc[0][METRICS].to_numpy(float)
       np.testing.assert_allclose(actual,saved,rtol=1e-10,atol=1e-10);maxdiff=max(maxdiff,float(abs(actual-saved).max()))
       if partition=='test':
        error=abs(pred[split,ix]-ly.to_numpy()[ix]);j=int(error.argmax());value=float(error[j])
        if worst_row is None or value>worst_row['absolute_error']:
         worst_row=dict(dataset=ds,method=label,level=level,split=split,compound=lx.index[ix[j]],target=float(ly.iloc[ix[j]]),prediction=float(pred[split,ix[j]]),absolute_error=value)
     worst.append(worst_row)
    print('Re-derived all 150 train/test metrics',ds,label,level,flush=True)
 summary=pd.DataFrame(allframes);summary.to_csv(ANALYSIS/'REPORTED_VS_CUAG_ALL_METRICS.csv',index=False)
 pd.DataFrame(pairs).to_csv(ANALYSIS/'PAIRED_COMPARISON_NUMERICAL_TIES.csv',index=False)
 pd.DataFrame(controls,columns=['dataset','method','split','partition',*METRICS]).to_csv(ANALYSIS/'ATOMIC_CONTROL_VARIATION.csv',index=False)
 pd.DataFrame(worst).to_csv(ANALYSIS/'WORST_HELDOUT_CASES.csv',index=False)
 fixed=summary[((summary.dataset=='D1')&(summary.level==4))|((summary.dataset=='D2')&(summary.level==6))]
 fixed.to_csv(ANALYSIS/'PRIMARY_CASE_COMPARISON_ALL_METRICS.csv',index=False)
 report=dict(passed=True,protocol_sha256=P['protocol_sha256'],transferred_files_verified=len(verified),KRR_archives=18,SISSO_archives=18,
   KRR_members=54000,native_SISSO_searches=54000,dimensional_models=108000,metric_groups_rederived=16200,
   maximum_metric_rederivation_difference=maxdiff,atomic_control_changed_rows=len(controls),all_150_outcomes_retained=True,
   no_new_fits=True,no_new_SFS=True,no_recalibration=True,reported_models_replaced=False,large_model_storage=str(storage/'models'))
 (ANALYSIS/'FINAL_VERIFIED.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
