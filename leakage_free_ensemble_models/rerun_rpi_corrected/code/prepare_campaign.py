"""Record corrected deterministic inputs and exact existing partitions; no fits."""
import copy,hashlib,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
import rpi_common as c
run=c.run


def main():
    p=run.read(c.FROZEN/'PROTOCOL.json')
    partitions=copy.deepcopy(p['partitions'])
    grid=run.read(run.CODE/'KRR_GRID.json')['param_grid']
    assert len(list(run.ParameterGrid(grid)))==33
    assert p['tuning']['grid']==grid
    expected={}
    for ds,level in [('D1',4),('D2',6)]:
        spec,runtime=run.final_storage.runtime_from_hdf5(c.REPO/f'leakage_free_ensemble_models/{ds}/level_{level:02d}.h5',0,run.core,dataset=ds)
        X,y=c.data(ds,'main',level,corrected=False)
        part=partitions[ds][0]
        assert spec['training_compounds']==part['training_compounds'] and spec['test_compounds']==part['test_compounds']
        members=[]
        for j,(record,rt) in enumerate(zip(spec['members'],runtime)):
            assert record['fit_compounds']==part['members'][j]['fit_compounds']
            assert record['own_validation_compounds']==part['members'][j]['own_validation_compounds']
            prediction,score=run.core.member_prediction_and_score(rt,X)
            members.append(dict(member=j,features=record['features'],params=record['params'],
                prediction=prediction.tolist(),score=score.tolist(),calibration_scale=record['calibration_scale']))
        expected[ds]=dict(level=level,split=0,members=members,source_HDF_sha256=run.core.sha256(c.REPO/f'leakage_free_ensemble_models/{ds}/level_{level:02d}.h5'))
    run.write(c.HERE/'GATE_EXPECTED.json',expected)
    units={};unit_sources=[];needed=set(c.data('D1','main',8)[0].columns)
    for ds in ('D1','D2'):
        for level in range(9):
            for path in sorted((c.REPO/f'leakage_free_ensemble_models/{ds}/SISSO/level_{level:02d}/inputs').glob('split_*.json')):
                source=run.read(path)
                for member in source['members']:
                    for item in member['mapping']:
                        value={k:item[k] for k in ('unit','source_unit')}
                        if item['feature'] in units:assert units[item['feature']]==value
                        else:units[item['feature']]=value
                unit_sources.append(dict(path=str(path.relative_to(c.REPO)),sha256=run.core.sha256(path)))
                if needed<=set(units):break
            if needed<=set(units):break
        if needed<=set(units):break
    assert needed<=set(units), sorted(needed-set(units))
    run.write(c.HERE/'FEATURE_UNITS.json',dict(feature_units=units,sources=unit_sources))
    source_paths=[c.HERE/name for name in ['rpi_common.py','rpi_worker.py','rpi_sisso_native.py','rpi_gate.py','GATE_EXPECTED.json','FEATURE_UNITS.json','RUNTIME_CPU_DEPENDENCY.json']]
    source_paths += [c.FROZEN/name for name in ['run_orbital.py','cv_audit_fixed_worker.py','elysium_orbital_worker.py','PROTOCOL.json']]
    source_paths += [run.CODE/name for name in ['final_krr_weighting.py','KRR_GRID.json','MODEL_SPECIFICATION.json','ENVIRONMENT.json','hdf5_ensemble.py','data_loader.py']]
    source_paths += [run.ACCEL/name for name in ['algebraic_sfs.py','fast_sfs.py']]
    source_paths += [c.REPO/'leakage_free_ensemble_models/D1/SISSO/code'/name for name in ['query_precision.py','feature_domains.py','trial_common.py']]
    source_paths += [c.REPO/name for name in ['data/all_atomic_features.csv','data/Complete_data.csv','data/Diff_&_ratio_rec_coeff_wo.csv','sp_orbital_study/Diff_ratio_rec_coeff_wo_avg.csv','sp_orbital_study/Diff_ratio_rec_coeff_wo_sp.csv']]
    input_audit={}
    for ds in ('D1','D2'):
        for variant,levels in [('main',range(9)),('avg',range(1,9)),('sp',range(1,9))]:
            for level in levels:
                old,y=c.data(ds,variant,level,corrected=False);new,new_y=c.data(ds,variant,level)
                assert new_y.equals(y) and old.drop(columns='r_pi').equals(new.drop(columns='r_pi'))
                key=f'{ds}/{variant}/{level}'
                input_audit[key]=dict(rows=len(new),features=len(new.columns),original_table_sha256=run.table_hash(old,y),
                    corrected_table_sha256=run.table_hash(new,y),target_unchanged=True,
                    modified_column_only='r_pi',changed_rows=int((old['r_pi']!=new['r_pi']).sum()),
                    maximum_absolute_correction=float((old['r_pi']-new['r_pi']).abs().max()))
    p=dict(kind='corrected_rpi_original150_common33_v1',created_UTC=run.now(),
        r_pi_formula=c.FORMULA,original_input_retained=True,target_units='eV/atom',
        datasets=['D1','D2'],variants=['main','avg','sp'],main_levels=list(range(9)),orbital_levels=list(range(1,9)),
        outer_splits=150,members=20,seed=42,partitions=partitions,
        SFS_once_on_member_fit_before_fixed_feature_tuning=True,SFS=p['SFS'],tuning=p['tuning'],
        member_calibration_fraction=.1,weighting_method=run.core.METHOD,
        error_floor_eV_squared=run.core.ERROR_FLOOR_EV2,fixed70_30_used=False,
        versions=run.versions(),input_audit=input_audit,
        source_sha256={str(path.relative_to(c.REPO)):run.core.sha256(path) for path in source_paths},
        output='/lustre/kumarrn7/octet_rpi_corrected_20261112',
        sisso=dict(version='1.2.6',build='1fac92a548d446b44976c0350f60838c8cc5e6cc',
            CPU_runtime_dependency=run.read(c.HERE/'RUNTIME_CPU_DEPENDENCY.json'),
            native_CPU_library_sha256=run.read(c.HERE/'RUNTIME_CPU_DEPENDENCY.json')['libraries']['lib/libkokkoscore.so.4.7.4'],
            native_binary_sha256='0363611001a1b456182f771b5fe4700fa4982e7a58c2df6937385a383d36c6b8',
            dimensions=[2,3],primary_descriptors='Corrected KRR fitting-only SFS selection for the identical member',
            discovery_and_OLS_fitting='Fitting rows only',calibration='Own member validation rows only',
            weighting_method=run.core.METHOD,predictive_score='conditional_OLS_observation_leverage_v1',
            feature_units=units,threads_per_native_fit=4),
        fixed_three_descriptor_reference='Unchanged: no r_pi dependency; no redundant fits',
        new_seed_confirmation='Delegated to MF; not part of this campaign',
        internal_tuning_scores='Conditional on SFS on the complete member-fitting pool; not an independent inner evaluation.',
        interpretation='Same existing 150 development splits; outer targets excluded from all learned steps. Not fresh external confirmation.',
        execution='Frozen algebraic SFS engine with original direct-score verification and existing CV audit memory-order repair; scientific settings unchanged.')
    p['protocol_sha256']=hashlib.sha256(json.dumps(p,sort_keys=True,allow_nan=False).encode()).hexdigest()
    run.write(c.HERE/'PROTOCOL.json',p)
    for ds in ('D1','D2'):
        records=[]
        for variant,levels in [('main',range(9)),('avg',range(1,9)),('sp',range(1,9))]:
            for level in levels:
                features=input_audit[f'{ds}/{variant}/{level}']['features']
                for split in range(150):
                    records.append(dict(dataset=ds,variant=variant,level=level,split=split,missing_members=list(range(20)),
                        predicted_cost=features**3*20))
        loads=[0]*10;counts=[0]*10
        # Balance each feature level independently, so no rank waits for another
        # rank's KRR outputs and each receives comparable SISSO primary levels.
        for variant,level in sorted(set((r['variant'],r['level']) for r in records),key=lambda k:-(input_audit[f'{ds}/{k[0]}/{k[1]}']['features']**3)):
            for record in [r for r in records if r['variant']==variant and r['level']==level]:
                rank=min(range(10),key=lambda k:(loads[k],counts[k],k))
                record['owner_rank']=rank;loads[rank]+=record['predicted_cost'];counts[rank]+=1
        assert len(records)==3750 and all(counts)
        run.write(c.HERE/f'TASKS_{ds}.json',dict(scientific_protocol_sha256=p['protocol_sha256'],
            source_worker_sha256=run.core.sha256(c.FROZEN/'elysium_orbital_worker.py'),
            world=10,records=records,rank_predicted_cost=loads,rank_ensembles=counts,
            ownership='Greedy predefined candidate-count-cubed workload only; no prediction errors or target values'))
    print(json.dumps(dict(protocol_sha256=p['protocol_sha256'],KRR_members=150000,native_SISSO_searches=54000,
        SISSO_dimensions=[2,3],gate_original_members=40,datasets=['D1','D2'],split_count=150),indent=2))

if __name__=='__main__':main()
