"""Isolated SISSO++ fit: fitting labels only; own-validation-only calibration."""
import argparse,fcntl,os,resource,shutil,time,traceback
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
from pathlib import Path
import numpy as np,pandas as pd
from trial_common import TRIAL,SISSO_ROOT,CORE,SCRATCH,DATASET,LEVEL,BUILD,PARAMS,read,write,sha
from sisso_validation import evaluate_basis,prediction,validation_record
from feature_domains import POLICY,declarations,metadata_headers,validate_values

def run(split,number):
    config=read(TRIAL/'TRIAL_SPECIFICATION.json');campaign=read(SISSO_ROOT/'CAMPAIGN_SPECIFICATION.json')
    assert config['domain_policy']==POLICY
    assert sha(SISSO_ROOT/'DOMAIN_POLICY.json')==config['domain_policy_sha256']
    assert sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json')==config['weight_protocol_sha256']
    assert sha(CORE/'final_krr_weighting.py')==config['core_sha256']
    for name,digest in config['code_sha256'].items():assert sha(SISSO_ROOT/'code'/name)==digest,name
    source=TRIAL/f'inputs/split_{split:03d}.json';partition=read(source);member=partition['members'][number]
    assert member['member']==number
    folder=TRIAL/f'checkpoints/split_{split:03d}/member_{number:02d}';folder.mkdir(parents=True,exist_ok=True)
    scratch=SCRATCH/f'split_{split:03d}/member_{number:02d}'
    signature=sha(TRIAL/'TRIAL_SPECIFICATION.json')+':'+sha(source)
    done=folder/'COMPLETE.json'
    with (folder/'worker.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if done.exists():assert read(done)['input_signature']==signature;return
        start=time.monotonic();phase='load';scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
        try:
            import sissopp,_sissopp
            from sissopp.py_interface.get_solver import get_fs_solver
            from sissopp.postprocess.load_models import load_model
            release=read(SISSO_ROOT/'provenance/INSTALLED_RELEASE_VERIFIED.json')
            assert sissopp.GIT_COMMIT==BUILD and release['official_release']=='1.2.6'
            assert sha(Path(_sissopp.__file__))==release['binary_sha256']
            path=SISSO_ROOT/'inputs/descriptors.csv';assert sha(path)==campaign['descriptors_sha256']
            X=pd.read_csv(path,index_col=0)
            assert not {'energy_diff','reference_eV','target','y'}&set(X.columns)
            fit=member['fit_compounds'];val=member['validation_compounds'];nf=config['sample_counts']['member_fitting'];nv=config['sample_counts']['member_calibration']
            assert len(fit)==nf and len(val)==nv and not set(fit)&set(val)
            assert set(fit)|set(val)==set(partition['training_compounds'])
            assert not (set(fit)|set(val))&set(partition['test_compounds'])
            frame=X.loc[fit,member['features']].copy()
            domains=declarations(member['mapping']);validate_values(domains,frame.to_numpy())
            frame.columns=metadata_headers(domains)
            frame['energy_diff (eV)']=member['fit_targets']
            fits_reused=False
            if (scratch/'models/train_dim_3_model_0.dat').exists():
                assert read(scratch/'FIT_INPUT.json')['input_signature']==signature
                assert read(scratch/'sisso.json')==PARAMS
                cached=pd.read_csv(scratch/'data.csv',index_col=0)
                assert cached.index.tolist()==fit and cached.columns.tolist()==frame.columns.tolist()
                np.testing.assert_allclose(cached.to_numpy(),frame.to_numpy(),rtol=1e-14,atol=1e-14);fits_reused=True
            else:
                frame.to_csv(scratch/'data.csv');write(scratch/'sisso.json',PARAMS)
                write(scratch/'FIT_INPUT.json',dict(input_signature=signature,dataset=DATASET,level=LEVEL,split=split,member=number,
                    fit_compounds=fit,features=member['features'],fit_rows=nf,validation_rows_supplied_to_SISSO=0,outer_test_rows_supplied_to_SISSO=0))
                phase='SISSO descriptor discovery and coefficient fitting'
                inputs=sissopp.Inputs(str(scratch.resolve()/'sisso.json'))
                assert inputs.n_samp_train==nf and inputs.n_samp_test==0 and set(inputs.sample_ids_train)==set(fit)
                space,solver=get_fs_solver(inputs);solver.fit()
            fit_seconds=time.monotonic()-start;outcomes={}
            for dim in [2,3]:
                phase=f'{dim}D verification/calibration'
                try:
                    native_path=scratch/f'models/train_dim_{dim}_model_0.dat';model=load_model(str(native_path.resolve()))
                    assert model.n_samp_train==nf and model.n_samp_test==0 and not model.fix_intercept
                    native_ids=list(model.sample_ids_train);assert set(native_ids)==set(fit)
                    postfix=[f.postfix_expr for f in model.feats]
                    basis=evaluate_basis(postfix,X.loc[native_ids,member['features']].to_numpy())
                    np.testing.assert_allclose(basis,np.column_stack([np.asarray(f.value) for f in model.feats]),rtol=1e-11,atol=1e-10)
                    coefs=np.asarray(model.coefs,dtype=float);assert coefs.shape==(1,dim+1)
                    fitted=basis@coefs[0,:-1]+coefs[0,-1]
                    stored=pd.read_csv(native_path,comment='#',header=None,index_col=0);stored.index=stored.index.astype(str).str.strip()
                    np.testing.assert_allclose(fitted,stored.loc[native_ids].iloc[:,1].to_numpy(float),rtol=1e-10,atol=1e-9)
                    definition=dict(dimension=dim,features=member['features'],mapping=member['mapping'],expressions=[f.expr for f in model.feats],
                        postfix=postfix,expression_units=[str(f.unit) for f in model.feats],coefficients=coefs[0].tolist(),
                        coefficient_order='symbolic terms, then intercept',primary_domains=domains,fit_compounds=fit,
                        validation_compounds=val,input_signature=signature,source_native_model_sha256=sha(native_path),target_units='eV/atom')
                    own_pred=prediction(definition,X.loc[val,member['features']].to_numpy())
                    definition.update(validation_record(member['validation_targets'],own_pred))
                    definition.update(weighting='heldout_validation_inverse_mse',query_dependent_weights=False,
                                      domain_policy=POLICY,weight_protocol_sha256=sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json'))
                    write(folder/f'MODEL_{dim}D.json',definition)
                    phase=f'{dim}D descriptor-only query prediction'
                    raw=X.loc[:,member['features']].to_numpy();pred=prediction(definition,raw)
                    native=np.asarray(model.eval_many(np.ascontiguousarray(raw)),dtype=float).ravel()
                    np.testing.assert_allclose(pred,native,rtol=1e-9,atol=1e-8)
                    query=folder/f'QUERY_{dim}D.npz';tmp=query.with_name(query.stem+f'.tmp.{os.getpid()}.npz')
                    np.savez_compressed(tmp,compounds=X.index.to_numpy(dtype=str),prediction=pred);tmp.replace(query)
                    outcomes[str(dim)]=dict(passed=True,validation_mse=definition['validation_mse'],
                        validation_risk_eV2=definition['validation_risk_eV2'],native_prediction_max_difference=float(np.max(abs(pred-native))))
                except Exception as error:
                    outcomes[str(dim)]=dict(passed=False,phase=phase,error=repr(error),traceback=traceback.format_exc())
            write(done,dict(dataset=DATASET,level=LEVEL,split=split,member=number,input_signature=signature,dimensions=outcomes,
                seconds=time.monotonic()-start,fit_and_import_seconds=fit_seconds,native_fit_reused=fits_reused,
                fixed70_30_used=False,new_SFS_searches=0,worker_loaded_outer_test_targets=False,
                domain_policy=POLICY,weights_validation_only=True,query_dependent_weights=False))
            if all(d['passed'] for d in outcomes.values()):
                os.chdir(TRIAL);shutil.rmtree(scratch)
        except Exception as error:
            write(folder/'FAILED.json',dict(dataset=DATASET,level=LEVEL,split=split,member=number,phase=phase,error=repr(error),traceback=traceback.format_exc()))
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',type=int,required=True);p.add_argument('--member',type=int,required=True)
    a=p.parse_args();run(a.split,a.member)
