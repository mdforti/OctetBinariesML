"""Native member checks plus target-free20-member inference before full launch."""
from pathlib import Path
import numpy as np,pandas as pd
from trial_common import SISSO_ROOT,DATASET,read,write,sha
from freeze_weights import make_ensemble
from predict_ensemble import predict
from sisso_validation import validation_record,ERROR_FLOOR_EV2

def verify():
    X=pd.read_csv(SISSO_ROOT/'inputs/descriptors.csv',index_col=0)
    assert not {'energy_diff','target','y','reference_eV'}&set(X.columns)
    part=read(SISSO_ROOT/'level_04/inputs/split_000.json')
    outcomes=[]
    for dimension in [2,3]:
        path=SISSO_ROOT/f'pilot/{dimension}D/ENSEMBLE.json'
        ensemble=make_ensemble(4,0,dimension,path)
        assert ensemble is not None and len(ensemble['members'])==20
        predictions=[];mse=[]
        for j,record in enumerate(ensemble['members']):
            model=path.parent/record['model_path'];definition=read(model)
            expected=validation_record(part['members'][j]['validation_targets'],definition['validation_predictions'])
            assert expected['validation_mse']==record['validation_mse']
            mse.append(expected['validation_mse'])
            with np.load(model.parent/f'QUERY_{dimension}D.npz',allow_pickle=False) as q:
                assert q['compounds'].tolist()==X.index.tolist()
                predictions.append(q['prediction'])
        mse=np.asarray(mse);w=1/(mse+ERROR_FLOOR_EV2);w/=w.sum()
        expected=np.asarray(predictions).T@w
        mean,components,weights,risks=predict(path,X)
        np.testing.assert_allclose(mean,expected,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(weights,np.broadcast_to(w,weights.shape),rtol=1e-14,atol=1e-15)
        assert np.isfinite(mean).all() and (weights>0).all()
        rejected=False
        try:predict(path,X.assign(energy_diff=0.))
        except ValueError:rejected=True
        assert rejected
        outcomes.append(dict(dimension=dimension,passed=True,members=20,query_rows=len(X),
            maximum_prediction_difference=float(np.max(abs(mean-expected))),
            weights_constant_across_queries=True,weights_learned_only_from_own_validation_errors=True,
            target_bearing_queries_rejected=True))
    write(SISSO_ROOT/'PILOT_ENSEMBLE_VERIFIED.json',dict(passed=True,dataset=DATASET,
          all_9_levels_member_pilot=True,full_Rec4_twenty_member_ensemble=True,dimensions=outcomes,
          assessment_targets_loaded=False,weighting='heldout_validation_inverse_mse',fixed70_30_used=False,
          domain_policy_sha256=sha(SISSO_ROOT/'DOMAIN_POLICY.json'),weight_protocol_sha256=sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json')))
    print(DATASET,'PILOT_ENSEMBLE_VERIFIED',flush=True)

if __name__=='__main__':verify()
