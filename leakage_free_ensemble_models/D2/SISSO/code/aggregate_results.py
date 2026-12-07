"""Score SISSO ensembles only after members and validation weights are frozen."""
from pathlib import Path
import argparse,os
import numpy as np,pandas as pd
from trial_common import TRIAL,SISSO_ROOT,DATASET,LEVEL,read,write,sha
from sisso_validation import combine_fixed

def metrics(y,p):
    e=p-y
    return dict(MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e*e))),R2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)),MaxAE=float(np.max(abs(e))))

def aggregate():
    assert read(SISSO_ROOT/'ALL_MEMBERS_FROZEN.json')['frozen_before_outer_scoring']
    weights_frozen=read(SISSO_ROOT/'ALL_ENSEMBLE_WEIGHTS_FROZEN.json')
    assert weights_frozen['weights_frozen_before_outer_scoring']
    assert weights_frozen['weight_protocol_sha256']==sha(SISSO_ROOT/'WEIGHT_PROTOCOL.json')
    truth=pd.read_csv(SISSO_ROOT/'inputs/assessment_targets.csv',index_col=0).energy_diff
    rows=[];status=[]
    for split in range(150):
        part=read(TRIAL/f'inputs/split_{split:03d}.json')
        folder=TRIAL/f'checkpoints/split_{split:03d}'
        markers=[folder/f'member_{j:02d}/COMPLETE.json' for j in range(20)]
        for dim in [2,3]:
            missing=[j for j,p in enumerate(markers) if not p.exists()]
            failed=[j for j,p in enumerate(markers) if p.exists() and not read(p)['dimensions'][str(dim)]['passed']]
            if missing or failed:
                status.append(dict(dataset=DATASET,level=LEVEL,split=split,dimension=dim,status='member_failure',missing_members=missing,failed_members=failed))
                continue
            predictions=[];mses=[];ids=None
            ensemble=TRIAL/f'models/{dim}D/split_{split:03d}/ENSEMBLE.json'
            assert weights_frozen['ensemble_sha256'][str(ensemble.relative_to(SISSO_ROOT))]==sha(ensemble)
            saved_ensemble=read(ensemble)
            for j in range(20):
                base=folder/f'member_{j:02d}';model=base/f'MODEL_{dim}D.json';definition=read(model)
                assert definition['fit_compounds']==part['members'][j]['fit_compounds']
                assert definition['validation_compounds']==part['members'][j]['validation_compounds']
                with np.load(base/f'QUERY_{dim}D.npz',allow_pickle=False) as data:
                    if ids is None:ids=data['compounds'].tolist()
                    else:assert ids==data['compounds'].tolist()
                    predictions.append(data['prediction'])
                assert sha(model)==saved_ensemble['members'][j]['model_sha256']
                mses.append(definition['validation_mse'])
            P=np.asarray(predictions).T;pred,W,R=combine_fixed(P,mses)
            np.testing.assert_allclose(W[0],[m['weight'] for m in saved_ensemble['members']],rtol=1e-14,atol=1e-15)
            out=TRIAL/f'results/{dim}D/split_{split:03d}';out.mkdir(parents=True,exist_ok=True)
            table=pd.DataFrame(dict(compound=ids,prediction_eV=pred,reference_eV=truth.loc[ids].to_numpy(),partition=['test' if i in part['test_compounds'] else 'train' for i in ids]))
            table.to_csv(out/'predictions.csv',index=False)
            np.savez_compressed(out/'DETAILS.npz',compounds=np.asarray(ids),components=P,weights=W,
                                validation_mse=np.asarray(mses),validation_risk=R)
            for partition,key in [('train','training_compounds'),('test','test_compounds')]:
                group=table.set_index('compound').loc[part[key]]
                rows.append(dict(dataset=DATASET,level=LEVEL,split=split,dimension=dim,partition=partition,**metrics(group.reference_eV.to_numpy(),group.prediction_eV.to_numpy())))
            status.append(dict(dataset=DATASET,level=LEVEL,split=split,dimension=dim,status='complete',missing_members=[],failed_members=[]))
    out=TRIAL/'results';pd.DataFrame(status).to_csv(out/'ALL_SPLIT_STATUS.csv',index=False)
    frame=pd.DataFrame(rows,columns=['dataset','level','split','dimension','partition','MAE','RMSE','R2','MaxAE']);frame.to_csv(out/'PER_SPLIT_METRICS.csv',index=False);summaries=[]
    for dim in [2,3]:
        for partition in ['train','test']:
            group=frame[(frame.dimension==dim)&(frame.partition==partition)] if len(frame) else pd.DataFrame()
            n=len(group);row=dict(dataset=DATASET,level=LEVEL,dimension=dim,partition=partition,completed_splits=n,planned_splits=150,
                full150_primary_summary=n==150,negative_R2_count=int((group.R2<0).sum()) if n else 0)
            for name in ['MAE','RMSE','R2','MaxAE']:
                row[name+'_mean']=float(group[name].mean()) if n==150 else None
                row[name+'_std']=float(group[name].std(ddof=0)) if n==150 else None
            row['maximum_split_MAE']=float(group.MAE.max()) if n==150 else None
            row['maximum_split_RMSE']=float(group.RMSE.max()) if n==150 else None
            row['maximum_individual_error']=float(group.MaxAE.max()) if n==150 else None
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(out/'SUMMARY_ALL_METRICS.csv',index=False)
    write(out/'ASSESSMENT_COMPLETE.json',dict(planned_ensembles=300,completed_ensembles=sum(s['status']=='complete' for s in status),
        missing_or_failed_ensembles=sum(s['status']!='complete' for s in status),negative_R2_retained=True,
        fixed70_30_used=False,weights_validation_only=True,query_dependent_weights=False))

if __name__=='__main__':aggregate()
