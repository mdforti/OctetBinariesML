from pathlib import Path
import json,hashlib,os,shutil,datetime,importlib.metadata
import numpy as np,h5py
repo=Path('/home/users/kumarrn7/2025_octetbinaryiesml')
root=repo/'leakage_free_ensemble_models/krr_scaling_sensitivity_20261130'
for name in ['code','inputs','plan','gate']:(root/name).mkdir(parents=True,exist_ok=True)
assert not (root/'code/PROTOCOL.json').exists(),'Existing frozen campaign: inspect instead of replacing'
source=repo/'leakage_free_ensemble_models/sisso_full_pool_20261129'
data_path=source/'inputs/D1.npz';link=root/'inputs/D1.npz'
if not link.exists():link.symlink_to('../../sisso_full_pool_20261129/inputs/D1.npz')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
spec=json.loads((source/'code/PROTOCOL.json').read_text())
prior=json.loads((repo/'leakage_free_ensemble_models/rerun_cuag_d_corrected/code/PROTOCOL.json').read_text())
assert prior['protocol_sha256']==spec['baseline_protocol_sha256']
expected=json.loads((repo/'leakage_free_ensemble_models/D1/code/ENVIRONMENT.json').read_text())
versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','mlxtend','joblib','h5py','threadpoolctl']}
assert all(versions[k]==v for k,v in expected.items())
core=repo/'leakage_free_ensemble_models/D1/code/final_krr_weighting.py';shutil.copy2(core,root/'code/core.py')
old=repo/'leakage_free_ensemble_models/D1/code/reproduction_sources/D1_rec4_scaled_sfs65_test/scaled_member_sfs.py'
s=old.read_text();assert s.count('X.shape==(65,72)')==1 and s.count('list(range(1,73))')==1
s=s.replace('X.shape==(65,72)','X.shape[0]==65 and X.shape[1] in (24,72)').replace('list(range(1,73))','list(range(1,X.shape[1]+1))')
s=s.replace('all72_best_subset_feature_lists_exactly_match','all_best_subset_feature_lists_exactly_match')
(root/'code/scaled_sfs.py').write_text(s)
baselines={}
with np.load(data_path,allow_pickle=False) as z:
 d={k:z[k] for k in z.files}
 for level in [0,4]:
  archive=Path('/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117/models/D1/main')/f'level_{level:02d}.h5'
  with h5py.File(archive,'r') as f:
   assert f.attrs['packing_complete'] and f.attrs['protocol_sha256']==prior['protocol_sha256']
   assert f.attrs['core_sha256']==digest(core)
   names=f['feature_names'].asstr()[:].tolist();cols=[d['feature_names'].tolist().index(n) for n in names]
   assert names==spec['inputs']['D1']['levels'][str(level)]
   np.testing.assert_array_equal(f['raw_descriptors'][:],d['X'][:,cols]);np.testing.assert_array_equal(f['reference_targets_eV_per_atom'][:],d['y'])
   assert f['compound_ids'].asstr()[:].tolist()==d['compound_ids'].tolist()
   for a,b in [('fit_index','fit'),('calibration_index','validation'),('outer_train_index','outer_train'),('outer_test_index','outer_test')]:np.testing.assert_array_equal(f[a][:],d[b])
   assert f['complete'][:].all() and f['ensemble_complete'][:].all()
   keys=['selected_mask','candidate','dual','statistics','cv_mse','sfs_path','sfs_cv_mse','sfs_selected_mse','calibration_scale','prediction','score','ensemble_prediction','ensemble_weights','metrics']
   target=root/'inputs'/f'raw_baseline_{level:02d}.npz';np.savez_compressed(target,**{k:f[k][:] for k in keys})
   baselines[str(level)]=dict(file='inputs/'+target.name,sha256=digest(target),source_archive=str(archive),source_archive_sha256=digest(archive),all_150_boundaries_checked=True)
protocol=dict(kind='D1_final_corrected_KRR_scaling_sensitivity_v1',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 dataset='D1',compounds=82,levels=[0,4],dimensions='KRR regression',features={str(k):spec['inputs']['D1']['levels'][str(k)] for k in [0,4]},
 outer_splits=150,outer_seed=42,members=20,member_seed=42,member_fitting_rows=65,member_validation_rows=8,outer_test_rows=9,
 baseline_protocol_sha256=prior['protocol_sha256'],input_file='inputs/D1.npz',input_sha256=digest(data_path),raw_baselines=baselines,
 corrected_r_pi_formula=spec['r_pi_formula'],corrected_CuAg_d_levels=True,target_units='eV/atom',targets_scaled=False,
 SFS=dict(prior['SFS'],scope='Once on65 member-fitting compounds, before fixed-feature KRR tuning',
   scaler='StandardScaler(with_mean=True,with_std=True), fit separately on each SFS training fold'),
 tuning=prior['tuning'],final_preprocessing='Median imputer then StandardScaler fitted on65 only; imputing is inactive for finite current inputs',
 calibration='Own8 validation compounds only; recompute numerical weights with unchanged validation_calibrated_query_precision rule',
 weighting_method='validation_calibrated_query_precision',error_floor_eV_squared=1e-6,fixed70_30_used=False,
 production_final_members=6000,production_ensembles=300,raw_reported_models_refitted=False,
 interpretation='Prespecified paired scaling sensitivity on existing150 development splits. Report every outcome; no automatic adoption or accuracy-based stopping.',
 versions=versions,python_minor='3.10',python_source_version='3.10.18',
 copied_source_sha256={'core.py':digest(root/'code/core.py'),'scaled_sfs.py':digest(root/'code/scaled_sfs.py')},
 scaled_selector_original_source_sha256=digest(old),selector_adaptation='Only generalize24/72 feature-count guards and one audit-key name; search,scaler and scoring arithmetic unchanged')
protocol['scientific_protocol_sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True,allow_nan=False).encode()).hexdigest()
(root/'code/PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
plan=dict(stage='prepared_not_submitted',UTC=protocol['created_UTC'],question='Does fold-local feature standardization change final corrected D1 AtomF/Rec4 KRR performance?',
 local_campaign=str(root),remote_campaign='/scratch/hpc-prf-acetms/hpcroku/octet_krr_scaling_20261130',scientific_protocol_sha256=protocol['scientific_protocol_sha256'],
 production_members=6000,raw_models_reused=True,all_150_raw_boundaries_verified=True,new_SFS=True,
 resources_provisional=dict(CPU_jobs=2,CPUs_per_job=32,CPU_threads_per_member=1),
 next_test='Actual PC2 runtime gate: reproduce saved raw members; compare full scaled SFS paths with native mlxtend; audit scaling and all33-grid CV scores')
(root/'plan/PC2_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(root=str(root),scientific_protocol_sha256=protocol['scientific_protocol_sha256'],versions=versions,raw_baselines=baselines),indent=2))
