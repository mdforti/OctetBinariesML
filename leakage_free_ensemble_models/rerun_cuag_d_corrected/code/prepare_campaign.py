"""Prepare immutable Cu/Ag-only inputs, exact reference gate and original partitions."""
from pathlib import Path
import copy,hashlib,json,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
# This file is installed in the new campaign's code directory.
sys.path.insert(0,str(HERE))
import rpi_common as c
import rpi_models as models
run=c.run

def main():
 prior=run.read(c.REPO/'leakage_free_ensemble_models/rerun_rpi_corrected/code/PROTOCOL.json')
 expected={};grid=list(run.ParameterGrid(prior['tuning']['grid']));assert len(grid)==33
 for ds,level in [('D1',4),('D2',6)]:
  source=c.REPO/f'leakage_free_ensemble_models/rerun_rpi_corrected/{ds}/models/main/level_{level:02d}.h5'
  spec,members,core=models.load_krr(source,0);X,y=c.data(ds,'main',level,False)
  part=prior['partitions'][ds][0]
  assert spec['training_compounds']==part['training_compounds'] and spec['test_compounds']==part['test_compounds']
  records=[]
  with run.h5py.File(source) as f:
   assert f['feature_names'].asstr()[:].tolist()==X.columns.tolist()
   for j,member in enumerate(members):
    pred,score=core.member_prediction_and_score(member,X)
    records.append(dict(member=j,features=member['features'],params=grid[int(f['candidate'][0,j])],
       prediction=pred.tolist(),score=score.tolist(),calibration_scale=float(f['calibration_scale'][0,j])))
  expected[ds]=dict(level=level,split=0,members=records,source_HDF_sha256=core.sha256(source),
     baseline='Reported corrected-r_pi common33 KRR, original Cu/Ag recursion inputs')
 run.write(HERE/'GATE_EXPECTED.json',expected)
 units=copy.deepcopy(prior['sisso']['feature_units'])
 overrides=[]
 for name,metadata in units.items():
  if metadata['unit']=='HamE':
   assert name.startswith('Diff_RS_ZB_');metadata.update(unit='eV',source_unit='eV; Hamiltonian energy confirmed in issue #23');overrides.append(name)
 assert len(overrides)==48
 run.write(HERE/'FEATURE_UNITS.json',dict(feature_units=units,common_eV_inputs=True,merged_energy_features=overrides))
 audit={}
 for ds in ['D1','D2']:
  for level in range(9):
   old,y=c.data(ds,'main',level,False);new,ny=c.data(ds,'main',level,True)
   assert y.equals(ny)
   atomic=[n for n in new if not n.startswith(('Diff_RS_ZB_','Ratio_RS_ZB_'))]
   assert old[atomic].equals(new[atomic])
   changed=new.index[(old!=new).any(axis=1)].tolist()
   assert set(changed)<=set(['CuF','CuCl','CuBr','CuI','AgF','AgCl','AgBr','AgI'])
   assert level!=0 or not changed
   audit[f'{ds}/main/{level}']=dict(rows=len(new),features=len(new.columns),
      previous_table_sha256=run.table_hash(old,y),new_table_sha256=run.table_hash(new,ny),
      changed_compounds=changed,targets_unchanged=True,atomic_columns_unchanged=True)
 # Freeze the old scientific fit implementation and all source/data dependencies.
 paths=[HERE/name for name in ['rpi_common.py','rpi_worker.py','rpi_sisso_native.py','rpi_models.py','rpi_gate.py',
     'prepare_campaign.py','submit_production.py','monitor_production.py','pipeline.py','analyze_rpi.py','production.sbatch','gate.sbatch','analysis.sbatch','GATE_EXPECTED.json','FEATURE_UNITS.json','RUNTIME_CPU_DEPENDENCY.json']]
 paths += [c.FROZEN/name for name in ['run_orbital.py','cv_audit_fixed_worker.py','elysium_orbital_worker.py','PROTOCOL.json']]
 paths += [run.CODE/name for name in ['final_krr_weighting.py','KRR_GRID.json','MODEL_SPECIFICATION.json','ENVIRONMENT.json','hdf5_ensemble.py','data_loader.py','analyze_saved_results.py']]
 paths += [run.ACCEL/name for name in ['algebraic_sfs.py','fast_sfs.py']]
 paths += [c.REPO/'leakage_free_ensemble_models/D1/SISSO/code'/name for name in ['query_precision.py','feature_domains.py','trial_common.py']]
 paths += [c.REPO/name for name in ['data/all_atomic_features.csv','data/Complete_data.csv','data/Diff_&_ratio_rec_coeff_wo.csv',
     'leakage_free_ensemble_models/rerun_cuag_d_corrected/inputs/Diff_&_ratio_rec_coeff_wo_cuag_d_fixed.csv']]
 paths += sorted((HERE.parent/'inputs').glob('D*/*.csv'))
 p=copy.deepcopy(prior)
 p.update(kind='corrected_cuag_d_common33_eV_SISSO_original150_v1',created_UTC=run.now(),
    datasets=['D1','D2'],variants=['main'],main_levels=list(range(9)),orbital_levels=[],input_audit=audit,
    corrected_CuAg_input_commit='0445d58b79',requested_in_issue_comment=6946786487,
    changed_compounds=['CuF','CuCl','CuBr','CuI','AgF','AgCl','AgBr','AgI'],
    previous_KRR_protocol_sha256=prior['protocol_sha256'],
    output='/lustre/kumarrn7/octet_cuag_d_corrected_20261117',
    versions=run.versions(),source_sha256={str(path.relative_to(c.REPO)):run.core.sha256(path) for path in paths},
    fixed_three_descriptor_reference='Unchanged: no Cu/Ag recursion dependency',
    orbital_comparison='Not rerun: corrected orbital-resolved s/p/d inputs were not supplied',
    results_adoption='Separate comparison only; no automatic manuscript or reported-model replacement',
    known_missing_values='Raw source tables contain matching NaNs in unused higher-order columns; every level-0--8 ML input is finite')
 p['sisso']['feature_units']=units
 p.pop('protocol_sha256',None)
 p['protocol_sha256']=hashlib.sha256(json.dumps(p,sort_keys=True,allow_nan=False).encode()).hexdigest()
 run.write(HERE/'PROTOCOL.json',p)
 for ds in ['D1','D2']:
  records=[];loads=[0]*10;counts=[0]*10
  for level in sorted(range(9),key=lambda l:-audit[f'{ds}/main/{l}']['features']**3):
   for split in range(150):
    rank=min(range(10),key=lambda k:(loads[k],counts[k],k));cost=audit[f'{ds}/main/{level}']['features']**3*20
    records.append(dict(dataset=ds,variant='main',level=level,split=split,missing_members=list(range(20)),owner_rank=rank,predicted_cost=cost))
    loads[rank]+=cost;counts[rank]+=1
  assert len(records)==1350
  run.write(HERE/f'TASKS_{ds}.json',dict(scientific_protocol_sha256=p['protocol_sha256'],
    source_worker_sha256=run.core.sha256(c.FROZEN/'elysium_orbital_worker.py'),world=10,records=records,
    rank_predicted_cost=loads,rank_ensembles=counts,ownership='Predefined feature-count workload, no prediction errors or targets'))
 c.protocol()
 print(json.dumps(dict(protocol_sha256=p['protocol_sha256'],KRR_members=54000,native_SISSO_searches=54000,dimensional_models=108000,outer_splits=150,expected_gate_reproductions=40),indent=2))

if __name__=='__main__':main()
