"""Original KRR fitting with SFS refitted inside member tuning folds.

The recursion order is supplied by the previously frozen training-only order
selection. Every member excludes its calibration compounds from SFS and tuning.
The original grids, counts, splits and polynomial SFS criterion are retained.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits
from reviewer_protocol import OrderConfig,fingerprint,descriptor_hash,sha256,write_json
from shared_sfs import original_parameter_grid
from nested_krr import make_predictor
from fast_sfs import select_features


def fit_member(number,X,y,calibration,level,folder,protocol_hash,config=None,grid=None):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    config=OrderConfig(recursion_order=level) if config is None else config
    points=original_parameter_grid('D1')[level] if grid is None else grid
    signature={'protocol_sha256':protocol_hash,'training_data_sha256':fingerprint(X,y),
               'calibration_descriptors_sha256':descriptor_hash(calibration),'level':level,'member':number}
    marker=folder/'fit_complete.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if previous['signature']!=signature: raise RuntimeError('Changed strict member checkpoint')
        for name,expected in previous['artifact_sha256'].items():
            if sha256(folder/name)!=expected: raise RuntimeError('Changed strict member artifact')
        return number
    splitter=ShuffleSplit(config.tuning_splits,test_size=config.tuning_validation_fraction,random_state=config.seed)
    scores=np.full((config.tuning_splits,len(points)),np.inf)
    folds=[]
    with threadpool_limits(1):
        for fold,(train,validation) in enumerate(splitter.split(X)):
            selection_file=folder/f'inner_{fold:02d}_selection.json'
            if selection_file.exists():
                cached=json.loads(selection_file.read_text())
                if cached['signature']!=signature: raise RuntimeError('Changed strict SFS checkpoint')
                selection=cached['selection']
            else:
                write_json(folder/'status.json',{'stage':'SFS_inside_tuning_fold','member':number,'fold':fold})
                selection=select_features(X.iloc[train],y.iloc[train],config)
                write_json(selection_file,{'signature':signature,'selection':selection})
            names=selection['features']
            if selection['fit_compounds']!=X.iloc[train].index.tolist():
                raise RuntimeError('SFS checkpoint belongs to a different tuning training fold')
            for candidate,params in enumerate(points):
                model=make_predictor(params,scale=False)
                model.fit(X.iloc[train].loc[:,names],y.iloc[train])
                prediction=model.predict(X.iloc[validation].loc[:,names])
                scores[fold,candidate]=np.mean((prediction-y.iloc[validation].to_numpy())**2)
            folds.append({'fold':fold,'fit_compounds':X.iloc[train].index.tolist(),
                'validation_compounds':X.iloc[validation].index.tolist(),'features':names})
        mean=scores.mean(axis=0); best=int(np.argmin(mean))
        if not np.isfinite(mean[best]): raise RuntimeError('No finite parameter candidate')
        final_file=folder/'final_selection.json'
        if final_file.exists():
            cached=json.loads(final_file.read_text())
            if cached['signature']!=signature: raise RuntimeError('Changed final SFS checkpoint')
            selected=cached['selection']
        else:
            selected=select_features(X,y,config)
            write_json(final_file,{'signature':signature,'selection':selected})
        features=selected['features']; model=make_predictor(points[best],scale=False)
        model.fit(X.loc[:,features],y)
        prediction=model.predict(calibration.loc[:,features])
    held=set(calibration.index)
    if held&set(selected['fit_compounds']): raise RuntimeError('Calibration compound reached final member SFS')
    for fold in folds:
        if held&set(fold['fit_compounds']+fold['validation_compounds']):
            raise RuntimeError('Calibration compound reached member parameter tuning')
    audit={'member':number,'fit_compounds':X.index.tolist(),'calibration_compounds':calibration.index.tolist(),
        'features':features,'best_params':points[best],'inner_cv_mse':float(mean[best]),
        'candidate_mean_CV_MSE':mean.tolist(),'tuning_folds':folds,
        'SFS_refitted_within_every_tuning_training_fold':True,'calibration_targets_passed_to_fitter':False}
    joblib.dump(model,folder/'model.joblib',compress=3)
    write_json(folder/'training_audit.json',audit)
    import pandas as pd
    pd.DataFrame({'prediction_eV':prediction},index=calibration.index).to_csv(folder/'calibration_predictions.csv',index_label='compound')
    artifacts=['model.joblib','training_audit.json','calibration_predictions.csv','final_selection.json']
    artifacts.extend(f'inner_{fold:02d}_selection.json' for fold in range(config.tuning_splits))
    write_json(marker,{'signature':signature,'artifact_sha256':{name:sha256(folder/name) for name in artifacts}})
    write_json(folder/'status.json',{'stage':'complete','member':number})
    return number


def calibration_risks(predictions,targets,cv_mse):
    P=np.asarray(predictions,dtype=float); y=np.asarray(targets,dtype=float); cv=np.asarray(cv_mse,dtype=float)
    mask=np.isfinite(P)
    if P.ndim!=2 or len(y)!=len(P) or cv.shape!=(P.shape[1],) or not np.isfinite(y).all() or not np.isfinite(cv).all():
        raise ValueError('Invalid training calibration data')
    if not mask.any(axis=0).all(): raise ValueError('Every model requires calibration predictions')
    errors=(np.nan_to_num(P)-y[:,None])**2
    full_cal=np.array([errors[mask[:,j],j].mean() for j in range(P.shape[1])])
    leave_out=np.full_like(P,np.nan)
    for i,j in zip(*np.where(mask)):
        others=mask[:,j].copy(); others[i]=False
        leave_out[i,j]=errors[others,j].mean() if others.any() else cv[j]
    return P,y,cv,mask,full_cal,leave_out


def fit_original_weight_parameters(predictions,targets,cv_mse):
    """Learn the original risk-mix coefficient from training-heldout predictions.

    Each row contributes through members never trained on it. Its own error is
    excluded from the calibration-risk estimates used to predict that row.
    Uniform weighting is included; the outer test is never an input.
    """
    P,y,cv,mask,full_cal,leave_out=calibration_risks(predictions,targets,cv_mse)
    rows=mask.any(axis=1)
    results=[]; best=None
    for inverse in (False,True):
        alphas=np.linspace(0,1,101) if inverse else [0.]
        for alpha in alphas:
            risk=alpha*cv[None,:]+(1-alpha)*np.nan_to_num(leave_out)
            raw=np.where(mask,1/(risk+1e-6) if inverse else 1.,0.)
            denominator=raw.sum(axis=1)
            fitted=np.sum(raw*np.nan_to_num(P),axis=1)[rows]/denominator[rows]
            loss=float(np.mean((fitted-y[rows])**2))
            record={'alpha':float(alpha),'inverse_MSE':bool(inverse),'calibration_CV_MSE':loss}
            results.append(record)
            if best is None or loss<best['calibration_CV_MSE']-1e-12:
                best=record
    risk=best['alpha']*cv+(1-best['alpha'])*full_cal
    weights=1/(risk+1e-6) if best['inverse_MSE'] else np.ones(P.shape[1])
    weights/=weights.sum()
    return weights,{'method':'training_calibrated_original_weight_family',**best,
        'weights':weights.tolist(),'effective_members':float(1/(weights@weights)),
        'calibration_rows_covered':int(rows.sum()),'training_rows':len(y),
        'rows_with_multiple_OOB_members':int((mask.sum(axis=1)>1).sum()),
        'uncovered_training_row_positions':np.where(~rows)[0].tolist(),
        'model_calibration_MSE':full_cal.tolist(),'model_inner_CV_MSE':cv.tolist(),
        'candidate_weighting_rules':results,
        'scope':'Weight fitting within outer training, conditional on the training-selected order; not an independent final test estimate'}
