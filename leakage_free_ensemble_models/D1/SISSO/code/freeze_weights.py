"""Freeze validation-only weights before any assessment targets are loaded."""
from pathlib import Path
import os
import numpy as np
from trial_common import SISSO_ROOT,DATASET,read,write,sha
from sisso_validation import validation_record,ERROR_FLOOR_EV2

def make_ensemble(level,split,dim,output,frozen_models=None):
    trial=SISSO_ROOT/f'level_{level:02d}'
    part=read(trial/f'inputs/split_{split:03d}.json')
    records=[];mses=[]
    for j in range(20):
        base=trial/f'checkpoints/split_{split:03d}/member_{j:02d}'
        marker=base/'COMPLETE.json'
        if not marker.exists() or not read(marker)['dimensions'][str(dim)]['passed']:return None
        path=base/f'MODEL_{dim}D.json';digest=sha(path)
        if frozen_models is not None:assert frozen_models[str(path.relative_to(SISSO_ROOT))]==digest
        definition=read(path);source=part['members'][j]
        assert definition['fit_compounds']==source['fit_compounds']
        assert definition['validation_compounds']==source['validation_compounds']
        assert not set(source['fit_compounds'])&set(source['validation_compounds'])
        assert not (set(source['fit_compounds'])|set(source['validation_compounds']))&set(part['test_compounds'])
        derived=validation_record(source['validation_targets'],definition['validation_predictions'])
        assert derived['validation_mse']==definition['validation_mse']
        assert derived['validation_risk_eV2']==definition['validation_risk_eV2']
        mses.append(derived['validation_mse'])
        records.append(dict(member=j,model_path=os.path.relpath(path,output.parent),model_sha256=digest,
                            validation_mse=derived['validation_mse'],validation_risk_eV2=derived['validation_risk_eV2']))
    risks=np.asarray(mses)+ERROR_FLOOR_EV2;weights=1/risks;weights/=weights.sum()
    assert np.isfinite(weights).all() and (weights>0).all()
    for record,w in zip(records,weights):record['weight']=float(w)
    spec=dict(kind='portable_sisso_validation_mse_v1',dataset=DATASET,level=level,split=split,dimension=dim,
              training_compounds=part['training_compounds'],test_compounds=part['test_compounds'],members=records,
              weighting='heldout_validation_inverse_mse',weights_validation_only=True,query_dependent_weights=False,
              fixed70_30_used=False,EPS_eV_squared=ERROR_FLOOR_EV2,target_units='eV/atom',
              protocol_sha256=sha(trial/'TRIAL_SPECIFICATION.json'),weight_protocol_sha256=sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json'),
              weights_frozen_before_outer_scoring=True,effective_member_count=float(1/np.sum(weights**2)))
    write(output,spec)
    return spec

def freeze_all():
    state=read(SISSO_ROOT/'ALL_MEMBERS_FROZEN.json')
    assert state['frozen_before_outer_scoring'] and state['attempted_members']==27000
    frozen={};missing=[]
    for level in range(9):
        for split in range(150):
            for dim in [2,3]:
                path=SISSO_ROOT/f'level_{level:02d}/models/{dim}D/split_{split:03d}/ENSEMBLE.json'
                spec=make_ensemble(level,split,dim,path,state['model_sha256'])
                if spec is None:missing.append(dict(level=level,split=split,dimension=dim))
                else:frozen[str(path.relative_to(SISSO_ROOT))]=sha(path)
    write(SISSO_ROOT/'ALL_ENSEMBLE_WEIGHTS_FROZEN.json',dict(passed=True,weights_frozen_before_outer_scoring=True,
          weight_protocol_sha256=sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json'),method='heldout_validation_inverse_mse',
          planned_ensembles=2700,complete_ensembles=len(frozen),failed_or_missing=missing,ensemble_sha256=frozen,
          assessment_targets_loaded=False,fixed70_30_used=False,query_dependent_weights=False))
    print(DATASET,'ENSEMBLE_WEIGHTS_FROZEN',len(frozen),'/2700',flush=True)

if __name__=='__main__':freeze_all()
