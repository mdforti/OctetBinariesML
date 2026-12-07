"""Validation-only regularization of individual weights; all KRRs stay frozen."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import ShuffleSplit
from reviewer_protocol import fingerprint,sha256,write_json
from validation_only import validation_mse_weights
from strict_original_pipeline import fit_original_weight_parameters
from nested_krr import original_parameter_grid
from predict_ensemble import load_ensemble,predict_ensemble


def validation_components(P,y):
    P=np.asarray(P,dtype=float);y=np.asarray(y,dtype=float)
    validation_mse_weights(P,y)  # Validate alignment, finite labels and coverage.
    mask=np.isfinite(P);uniform=np.full(len(y),np.nan);inverse=uniform.copy()
    for i in np.flatnonzero(mask.any(axis=1)):
        members=np.flatnonzero(mask[i]);risk=[]
        for j in members:
            other=mask[:,j].copy();other[i]=False
            # Explicit exclusion avoids cancellation when the omitted target is
            # extreme. This row's target cannot enter either prediction below.
            risk.append(float(np.mean((P[other,j]-y[other])**2)))
        raw=1/(np.asarray(risk)+1e-6)
        uniform[i]=P[i,members].mean();inverse[i]=P[i,members]@raw/raw.sum()
    return uniform,inverse,mask.sum(axis=1)


def learn_weights(P,y):
    inverse_weights,baseline=validation_mse_weights(P,y)
    uniform,inverse,counts=validation_components(P,y);y=np.asarray(y,dtype=float)
    usable=np.isfinite(uniform)&np.isfinite(inverse)
    delta=inverse[usable]-uniform[usable];denominator=float(delta@delta)
    trust=float(np.clip(delta@(y[usable]-uniform[usable])/denominator,0,1)) if denominator>0 else 0.
    weights=(1-trust)/len(inverse_weights)+trust*inverse_weights
    prediction=uniform[usable]+trust*delta
    learning={'method':'validation_learned_shrinkage_of_individual_inverse_MSE_weights',
        'inverse_weight_trust':trust,'weights':weights.tolist(),
        'individual_inverse_validation_weights':inverse_weights.tolist(),
        'member_validation_MSE':baseline['member_validation_MSE'],
        'member_validation_counts':baseline['member_validation_counts'],
        'training_rows_with_OOB_predictions':int(usable.sum()),
        'training_rows_with_multiple_OOB_members':int((counts>1).sum()),
        'training_calibration_fit_MSE_not_independent_accuracy':float(np.mean((prediction-y[usable])**2)),
        'calibration_uniform_MSE':float(np.mean((uniform[usable]-y[usable])**2)),
        'calibration_inverse_leave_self_out_MSE':float(np.mean((inverse[usable]-y[usable])**2)),
        'formula':f'w[j]=(1-trust)/{len(weights)}+trust*normalized_inverse_validation_MSE[j]',
        'trust_fitting':'Exact constrained least squares on member-held-out predictions. Each calibration row is excluded from its own member-risk estimate.',
        'KRRs_features_parameters_changed':False,'kernel_groups_used':False,
        'fixed_70_30_error_mix_used':False,'effective_members':float(1/(weights@weights)),
        'scope':'Weight fitting inside training only; its fit loss is not an independent performance estimate.'}
    return weights,learning,{'uniform':uniform,'inverse_leave_self_out':inverse,'n_OOB_members':counts}


def collect_fixed_pool(folder,X,y):
    """Read and check the ORIGINAL unrestricted KRRs. Never fit an estimator."""
    folder=Path(folder);grid=original_parameter_grid('D1')[4]
    assert len(grid)==21 and X.index.equals(y.index) and 'energy_diff' not in X
    full=folder/'ensemble.joblib';base=load_ensemble(full) if full.exists() else None
    snapshots={};members=[];P=np.full((len(X),20),np.nan)
    if base is not None:
        frozen=json.loads((folder/'MODEL_FROZEN.json').read_text())
        assert sha256(full)==frozen['model_sha256'] and base['training_compounds']==X.index.tolist()
        snapshots[str(full)]=sha256(full)
    for j,(fit,held) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(X)):
        child=folder/f'member_{j:02d}';marker=json.loads((child/'fit_complete.json').read_text())
        for name,expected in marker['artifact_sha256'].items():
            path=child/name;assert sha256(path)==expected,str(path)
            snapshots[str(path)]=expected
        audit=json.loads((child/'training_audit.json').read_text())
        assert audit['fit_compounds']==X.iloc[fit].index.tolist()
        assert marker['signature']['training_data_sha256']==fingerprint(X.iloc[fit],y.iloc[fit])
        scores=np.asarray(audit['candidate_mean_CV_MSE']);assert scores.shape==(21,) and np.isfinite(scores).all()
        assert audit['best_params']==grid[int(np.argmin(scores))]
        model=joblib.load(child/'model.joblib');names=audit['features']
        if base is not None:
            assert names==base['members'][j]['features']
            assert joblib.hash(model)==joblib.hash(base['members'][j]['model'])
        for key,value in audit['best_params'].items():assert model.named_steps['krr'].get_params()[key]==value
        P[held,j]=model.predict(X.iloc[held].loc[:,names])
        members.append({'member':j,'model':model,'features':names,'inner_cv_mse':audit['inner_cv_mse']})
    return members,P,snapshots


def candidate_weights(method,members,P,y):
    if method=='validation_learned_weight_shrinkage':
        weights,learning,_=learn_weights(P,y)
    elif method=='validation_selected_original_risk_mix':
        cv=np.array([member['inner_cv_mse'] for member in members])
        weights,learning=fit_original_weight_parameters(P,y,cv)
        learning.update(kernel_groups_used=False,KRRs_features_parameters_changed=False,
            fixed_70_30_error_mix_used=False,
            scope='Original risk-weight family with coefficient selected from training-held-out predictions; weight fit loss is not independent accuracy.')
    else:raise ValueError('Unrecognized weight-only candidate')
    return weights,learning


def member_predictions(members,X):
    if 'energy_diff' in X:raise ValueError('Descriptor-only inputs required')
    return np.column_stack([member['model'].predict(X.loc[:,member['features']]) for member in members])


def verify_snapshots(snapshots):
    for name,value in snapshots.items():assert sha256(Path(name))==value,name


def freeze_weight_file(source,weights,learning,path,training_ids):
    """Store scalar weights only, referencing unchanged existing model bytes."""
    source=Path(source);base=load_ensemble(source)
    assert base['training_compounds']==list(training_ids) and len(base['members'])==20
    weights=np.asarray(weights,dtype=float)
    assert weights.shape==(20,) and np.isfinite(weights).all() and (weights>=0).all() and np.isclose(weights.sum(),1.)
    write_json(path,{'kind':'weights_for_unchanged_twenty_KRRs','source_ensemble':str(source.resolve()),
        'source_ensemble_sha256':sha256(source),'training_compounds':list(training_ids),
        'weights':weights.tolist(),'learning':learning,'base_KRRs_changed':False,
        'feature_lists_changed':False,'KRR_parameters_changed':False})


def load_weight_file(path,base_override=None):
    config=json.loads(Path(path).read_text())
    if config.get('kind')!='weights_for_unchanged_twenty_KRRs':raise ValueError('Wrong weight file')
    source=Path(base_override or config['source_ensemble'])
    if sha256(source)!=config['source_ensemble_sha256']:raise ValueError('Base ensemble changed')
    base=load_ensemble(source);weights=np.asarray(config['weights'],dtype=float)
    if len(base['members'])!=20:raise ValueError('Expected original twenty KRRs')
    if weights.shape!=(20,) or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1.):raise ValueError('Invalid individual weights')
    if base['training_compounds']!=config['training_compounds']:raise ValueError('Wrong training compounds')
    bundle=dict(base);bundle['members']=[dict(member,weight=float(weight)) for member,weight in zip(base['members'],weights)]
    return bundle
