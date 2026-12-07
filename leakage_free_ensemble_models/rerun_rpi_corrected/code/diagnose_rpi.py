"""Describe held-out residuals, negative-R2 cases and weighting concentration; no fits."""
import argparse,io,json,sys
from pathlib import Path
import h5py,numpy as np,pandas as pd
import rpi_common as c
run=c.run
BASE=c.HERE.parent


def main():
    p=c.protocol();checks={}
    for dataset in ['D1','D2']:
        out=BASE/dataset/'results';residuals=[];negative=[];weights_rows=[]
        for level in range(9):
            with h5py.File(BASE/dataset/'models/main'/f'level_{level:02d}.h5','r') as h, h5py.File(c.REPO/f'leakage_free_ensemble_models/{dataset}/level_{level:02d}.h5','r') as legacy:
                ids=h['compound_ids'].asstr()[:].tolist();y=h['reference_targets_eV_per_atom'][:]
                masks=h['selected_mask'][:];names=h['feature_names'].asstr()[:].tolist()
                predictions=h['ensemble_prediction'][:];all_weights=h['ensemble_weights'][:];all_metrics=h['metrics'][:];tests=h['outer_test_index'][:]
                for split,part in enumerate(p['partitions'][dataset]):
                    test=tests[split];prediction=predictions[split,test]
                    truth=y[test];weights=all_weights[split,test]
                    old=pd.read_csv(io.BytesIO(run.final_storage.get_bytes(legacy['files'][f'results/level_{level:02d}/split_{split:03d}/predictions.csv'])))
                    old=old[old.partition=='test'].set_index('compound').loc[[ids[i] for i in test]]
                    np.testing.assert_allclose(old.reference_eV,truth,rtol=1e-12,atol=1e-12)
                    assert np.isfinite(weights).all() and (weights>0).all()
                    np.testing.assert_allclose(weights.sum(axis=1),1,atol=1e-12,rtol=1e-12)
                    neff=1/np.sum(weights**2,axis=1)
                    weights_rows.append(dict(dataset=dataset,level=level,split=split,model='KRR',
                        effective_members_mean=float(neff.mean()),effective_members_min=float(neff.min()),
                        largest_member_weight=float(weights.max())))
                    for position,index in enumerate(test):
                        residuals.append(dict(dataset=dataset,level=level,split=split,compound=ids[index],reference_eV_per_atom=float(y[index]),
                            prediction_eV_per_atom=float(prediction[position]),error_eV_per_atom=float(prediction[position]-y[index]),
                            absolute_error_eV_per_atom=float(abs(prediction[position]-y[index])),
                            previous_prediction_eV_per_atom=float(old.prediction_eV.iloc[position]),
                            previous_absolute_error_eV_per_atom=float(abs(old.prediction_eV.iloc[position]-y[index])),
                            effective_members=float(neff[position]),largest_member_weight=float(weights[position].max())))
                    r2=float(all_metrics[split,1,2])
                    if r2<0:
                        worst=int(np.argmax(abs(prediction-truth)))
                        negative.append(dict(dataset=dataset,model='KRR',dimension=0,level=level,split=split,R2=r2,
                            MAE=float(np.mean(abs(prediction-truth))),RMSE=float(np.sqrt(np.mean((prediction-truth)**2))),
                            MaxAE=float(np.max(abs(prediction-truth))),test_target_SD=float(np.std(truth)),
                            worst_compound=ids[test[worst]],test_compounds=';'.join(ids[i] for i in test),
                            rpi_selected_members=int(masks[split,:,names.index('r_pi')].sum()),
                            largest_member_weight=float(weights.max()),effective_members_min=float(neff.min())))
            with h5py.File(BASE/dataset/'models/SISSO'/f'level_{level:02d}.h5','r') as h:
                ids=h['compound_ids'].asstr()[:].tolist();y=h['reference_targets_eV_per_atom'][:]
                for dim in [2,3]:
                    predictions=h[f'{dim}D/ensemble'][:];all_weights=h[f'{dim}D/weights'][:];all_metrics=h[f'{dim}D/metrics'][:]
                    for split,part in enumerate(p['partitions'][dataset]):
                        ix=np.asarray([ids.index(x) for x in part['test_compounds']]);truth=y[ix]
                        prediction=predictions[split,ix];weights=all_weights[split,ix]
                        assert np.isfinite(weights).all() and (weights>0).all()
                        np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12,atol=1e-12)
                        neff=1/np.sum(weights**2,axis=1)
                        weights_rows.append(dict(dataset=dataset,level=level,split=split,model=f'{dim}D SISSO',
                            effective_members_mean=float(neff.mean()),effective_members_min=float(neff.min()),largest_member_weight=float(weights.max())))
                        r2=float(all_metrics[split,1,2])
                        if r2<0:
                            worst=int(np.argmax(abs(prediction-truth)))
                            negative.append(dict(dataset=dataset,model='SISSO',dimension=dim,level=level,split=split,R2=r2,
                                MAE=float(np.mean(abs(prediction-truth))),RMSE=float(np.sqrt(np.mean((prediction-truth)**2))),
                                MaxAE=float(np.max(abs(prediction-truth))),test_target_SD=float(np.std(truth)),
                                worst_compound=ids[ix[worst]],test_compounds=';'.join(ids[i] for i in ix),
                                largest_member_weight=float(weights.max()),effective_members_min=float(neff.min())))
        frame=pd.DataFrame(residuals);frame.to_csv(out/'KRR_OUTER_TEST_RESIDUALS.csv',index=False)
        pd.DataFrame(negative).to_csv(out/'NEGATIVE_R2_SPLITS.csv',index=False)
        pd.DataFrame(weights_rows).to_csv(out/'OUTER_WEIGHT_CONCENTRATION.csv',index=False)
        individual=[]
        for (level,compound),group in frame.groupby(['level','compound']):
            error=group.error_eV_per_atom.to_numpy()
            individual.append(dict(dataset=dataset,level=level,compound=compound,test_inclusions=len(group),
                MAE=float(np.mean(abs(error))),RMSE=float(np.sqrt(np.mean(error**2))),bias=float(error.mean()),
                worst_absolute_error=float(np.max(abs(error))),previous_MAE=float(group.previous_absolute_error_eV_per_atom.mean())))
        pd.DataFrame(individual).to_csv(out/'PER_COMPOUND_OUTER_ERRORS.csv',index=False)
        reflevel=4 if dataset=='D1' else 6
        selected=frame[frame.level==reflevel]
        selected.nlargest(20,'absolute_error_eV_per_atom').to_csv(out/'REFERENCE_CASE_WORST_OUTER_ERRORS.csv',index=False)
        neg=pd.DataFrame(negative);main_neg=neg[(neg.model=='KRR')&(neg.level==reflevel)]
        best=selected.loc[selected.absolute_error_eV_per_atom.idxmax()]
        checks[dataset]=dict(reference_level=reflevel,negative_R2_splits=int(len(main_neg)),
            worst_individual_error=best.to_dict(),new_negative_R2_cases=main_neg.to_dict('records'))
        print(dataset,'predefined reference case:',json.dumps(checks[dataset]),flush=True)
    atomic=pd.read_csv(c.REPO/'data/all_atomic_features.csv',index_col=0)
    report=atomic[['r_s_A','r_p_A','r_s_B','r_p_B','r_pi','r_sigma']].copy()
    report=report.rename(columns={'r_pi':'original_r_pi'})
    report['corrected_r_pi']=(report.r_p_A-report.r_s_A).abs()+(report.r_p_B-report.r_s_B).abs()
    report['correction_Angstrom']=report.corrected_r_pi-report.original_r_pi
    report['r_sigma_recomputed']=abs((report.r_s_A+report.r_p_A)-(report.r_s_B+report.r_p_B))
    np.testing.assert_allclose(report.r_sigma,report.r_sigma_recomputed,rtol=0,atol=1e-12)
    assert (report.original_r_pi!=report.corrected_r_pi).all() and (report.corrected_r_pi>=0).all()
    report.to_csv(BASE/'analysis/R_PI_INPUT_CORRECTION.csv')
    run.write(BASE/'analysis/RESIDUAL_DIAGNOSTICS.json',dict(protocol_sha256=p['protocol_sha256'],datasets=checks,
        source_sha256=run.core.sha256(Path(__file__)),weight_interpretation='Relative reliability scores; effective member count is descriptive, not a calibrated confidence measure',
        outer_targets_used_only_for_scoring=True,training_or_weights_changed=False,new_fits=0))

if __name__=='__main__':main()
