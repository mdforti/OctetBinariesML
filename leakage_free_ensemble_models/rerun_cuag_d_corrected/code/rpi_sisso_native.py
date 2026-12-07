"""One native SISSO++ search, with corrected fitting-only KRR primary descriptors.

The child reads fitting targets and its own held-out calibration targets only.
No outer-test target is serialized into its input. Both 2D and 3D models are
retained; dimensions are never selected with outer-test outcomes.
"""
from __future__ import annotations
import argparse,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO/'leakage_free_ensemble_models/D1/SISSO/code'))
import numpy as np,pandas as pd
import query_precision as qp
from feature_domains import POLICY,declarations,metadata_headers,validate_values
from trial_common import PARAMS,BUILD


def execute(source):
    start=time.monotonic()
    inp=json.loads(Path(source).read_text())
    cpu_library=Path(sys.executable).resolve().parents[1]/'lib/libkokkoscore.so.4.7'
    assert hashlib.sha256(cpu_library.read_bytes()).hexdigest()==inp['native_CPU_library_sha256']
    import sissopp,_sissopp
    from sissopp.py_interface.get_solver import get_fs_solver
    from sissopp.postprocess.load_models import load_model
    assert sissopp.GIT_COMMIT==BUILD
    assert hashlib.sha256(Path(_sissopp.__file__).read_bytes()).hexdigest()==inp['native_binary_sha256']
    names=inp['features'];fit=inp['fit_compounds'];val=inp['validation_compounds']
    assert not set(fit)&set(val) and len(fit)==(65 if inp['dataset']=='D1' else 63)
    assert len(val)==(8 if inp['dataset']=='D1' else 7)
    X=pd.DataFrame(inp['query_descriptors'],index=inp['compound_ids'],columns=names)
    fitting_y=pd.Series(inp['fit_targets'],index=fit)
    validation_y=pd.Series(inp['validation_targets'],index=val)
    assert not {'energy_diff','target','y','reference_eV'}&set(X.columns)
    domains=declarations(inp['mapping']);validate_values(domains,X.loc[fit].to_numpy())
    frame=X.loc[fit].copy();frame.columns=metadata_headers(domains)
    frame['energy_diff (eV)']=fitting_y.to_numpy()
    scratch=Path(source).resolve().parent
    os.chdir(scratch)
    frame.to_csv('data.csv');Path('sisso.json').write_text(json.dumps(PARAMS))
    native_inputs=sissopp.Inputs(str(scratch/'sisso.json'))
    assert native_inputs.n_samp_train==len(fit) and native_inputs.n_samp_test==0
    assert set(native_inputs.sample_ids_train)==set(fit)
    space,solver=get_fs_solver(native_inputs);solver.fit()
    outcomes={}
    for dim in (2,3):
        try:
            native_path=scratch/f'models/train_dim_{dim}_model_0.dat'
            model=load_model(str(native_path))
            assert model.n_samp_train==len(fit) and model.n_samp_test==0 and not model.fix_intercept
            native_ids=list(model.sample_ids_train)
            assert set(native_ids)==set(fit)
            postfix=[f.postfix_expr for f in model.feats]
            basis=qp.evaluate_basis(postfix,X.loc[native_ids].to_numpy())
            np.testing.assert_allclose(basis,np.column_stack([np.asarray(f.value) for f in model.feats]),rtol=1e-11,atol=1e-10)
            coef=np.asarray(model.coefs,dtype=float)
            assert coef.shape==(1,dim+1)
            fitted=basis@coef[0,:-1]+coef[0,-1]
            stored=pd.read_csv(native_path,comment='#',header=None,index_col=0)
            stored.index=stored.index.astype(str).str.strip()
            np.testing.assert_allclose(fitted,stored.loc[native_ids].iloc[:,1].to_numpy(float),rtol=1e-10,atol=1e-9)
            definition=dict(dimension=dim,features=names,mapping=inp['mapping'],
                expressions=[f.expr for f in model.feats],postfix=postfix,
                expression_units=[str(f.unit) for f in model.feats],coefficients=coef[0].tolist(),
                coefficient_order='symbolic terms, then intercept',primary_domains=domains,
                fit_compounds=fit,validation_compounds=val,domain_policy=POLICY,
                source_native_model_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
                target_units='eV/atom',weighting=qp.METHOD,query_dependent_weights=True,
                fixed70_30_used=False,input_signature=inp['input_signature'])
            prediction,basis=qp.model_values(definition,X)
            native=np.asarray(model.eval_many(np.ascontiguousarray(X.to_numpy())),dtype=float).ravel()
            np.testing.assert_allclose(prediction,native,rtol=1e-9,atol=1e-8)
            definition['validation_predictions']=prediction[X.index.get_indexer(val)].tolist()
            calibration=qp.calibrate(definition,X.loc[fit],X.loc[val],validation_y)
            score=qp.predictive_score(calibration['score_geometry'],basis)
            assert np.isfinite(score).all() and (score>=1).all()
            outcomes[str(dim)]=dict(passed=True,model=definition,calibration=calibration,
                prediction=prediction.tolist(),score=score.tolist(),native_model_text=native_path.read_text(),
                native_prediction_max_difference=float(np.max(abs(prediction-native))))
        except Exception as error:
            outcomes[str(dim)]=dict(passed=False,error=repr(error),traceback=traceback.format_exc())
    return dict(dataset=inp['dataset'],level=inp['level'],split=inp['split'],member=inp['member'],
        scientific_protocol_sha256=inp['scientific_protocol_sha256'],input_signature=inp['input_signature'],
        dimensions=outcomes,elapsed_seconds=time.monotonic()-start,
        supplied_native_fitting_rows=len(fit),supplied_native_validation_rows=0,
        supplied_native_outer_test_rows=0,outer_test_targets_loaded=False,
        fixed70_30_used=False,weighting=qp.METHOD,score=qp.SCORE)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    value=execute(a.input)
    temporary=a.output.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value,separators=(',',':'),allow_nan=False))
    temporary.replace(a.output)

if __name__=='__main__':main()
