"""Validation-calibrated query precision for unchanged sklearn KRR members.

Version1 reproduces the D1 development rule. It supplies point predictions and
relative reliability scores,not a calibrated ensemble posterior or optimality
claim. No function in this module selects features,parameters or fits a KRR.
"""
from pathlib import Path
import hashlib,json
import joblib,numpy as np,pandas as pd
from scipy.linalg import cholesky,solve_triangular

METHOD='validation_calibrated_query_precision'
VERSION=1
ERROR_FLOOR_EV2=1e-6
FORBIDDEN_TARGET_COLUMNS={'energy_diff','reference_eV','target','y'}


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text())


def descriptor_frame(query,features):
    if not isinstance(query,pd.DataFrame):raise TypeError('Use a descriptor DataFrame')
    if FORBIDDEN_TARGET_COLUMNS.intersection(query.columns):raise ValueError('Descriptors only;target columns are forbidden')
    if FORBIDDEN_TARGET_COLUMNS.intersection(features):raise ValueError('A target cannot be a selected feature')
    if not query.index.is_unique or len(query)==0:raise ValueError('Unique identifiers and at least one query are required')
    return query.loc[:,features].astype(float).replace([np.inf,-np.inf],np.nan)


def prepare_member(model,features):
    """Factor only the saved fitting matrix;no targets are accepted."""
    if len(features)!=len(set(features)):raise ValueError('Duplicate features')
    if FORBIDDEN_TARGET_COLUMNS.intersection(features):raise ValueError('Target selected as a descriptor')
    krr=model.named_steps['krr'];A=np.asarray(krr.X_fit_);alpha=float(krr.alpha)
    if A.ndim!=2 or A.shape[1]!=len(features) or not np.isfinite(A).all():raise ValueError('Invalid saved fitting matrix')
    if not np.isfinite(alpha) or alpha<=0:raise ValueError('A positive scalar KRR alpha is required')
    K=krr._get_kernel(A);L=cholesky(K+alpha*np.eye(len(A)),lower=True)
    return dict(model=model,features=list(features),factor=L)


def member_prediction_and_score(member,query):
    frame=descriptor_frame(query,member['features']);model=member['model'];krr=model.named_steps['krr']
    B=model[:-1].transform(frame);cross=krr._get_kernel(B,krr.X_fit_);diagonal=np.diag(krr._get_kernel(B))
    solved=solve_triangular(member['factor'],cross.T,lower=True,check_finite=True)
    latent=diagonal-np.sum(solved*solved,axis=0);tolerance=1e-9*np.maximum(1,abs(diagonal))
    if not np.all(latent>=-tolerance):raise ArithmeticError('Kernel variance negative beyond numerical tolerance')
    score=float(krr.alpha)+np.maximum(latent,0.)
    pred=np.asarray(model.predict(frame),dtype=float)
    if not np.isfinite(score).all() or not (score>0).all() or not np.isfinite(pred).all():raise ArithmeticError('Nonfinite member prediction or reliability score')
    return pred,score


def scale_from_validation(truth,prediction,score,error_floor_squared=ERROR_FLOOR_EV2):
    truth=np.asarray(truth,dtype=float);prediction=np.asarray(prediction,dtype=float);score=np.asarray(score,dtype=float)
    if truth.ndim!=1 or truth.shape!=prediction.shape or truth.shape!=score.shape or len(truth)<2:raise ValueError('Aligned validation vectors required')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or not np.isfinite(score).all() or not (score>0).all():raise ValueError('Invalid validation values')
    if not np.isfinite(error_floor_squared) or error_floor_squared<=0:raise ValueError('Positive declared squared error floor required')
    scale=float(np.mean(((prediction-truth)**2+error_floor_squared)/score))
    if not np.isfinite(scale) or scale<=0:raise ArithmeticError('Invalid calibration scale')
    return scale


def calibrate_member(member,validation_X,validation_y,fitting_compounds):
    """Only this member's held-out calibration labels enter the API."""
    if not isinstance(validation_y,pd.Series) or not validation_y.index.equals(validation_X.index):raise ValueError('Validation targets must align exactly with descriptors')
    if set(fitting_compounds)&set(validation_X.index):raise ValueError('Calibration rows overlap member fitting rows')
    prediction,score=member_prediction_and_score(member,validation_X)
    scale=scale_from_validation(validation_y.to_numpy(),prediction,score)
    return dict(calibration_scale=scale,own_predictions=prediction.tolist(),own_kernel_variance=score.tolist(),
        own_squared_errors=((prediction-validation_y.to_numpy())**2).tolist(),own_validation_compounds=validation_X.index.tolist(),fit_compounds=list(fitting_compounds))


def combine(predictions,calibrated_scores):
    predictions=np.asarray(predictions,dtype=float);calibrated_scores=np.asarray(calibrated_scores,dtype=float)
    if predictions.ndim!=2 or predictions.shape!=calibrated_scores.shape:raise ValueError('Aligned compound-by-member arrays required')
    if not np.isfinite(predictions).all() or not np.isfinite(calibrated_scores).all() or not (calibrated_scores>0).all():raise ValueError('Finite predictions and positive risks required')
    weights=1/calibrated_scores;weights/=weights.sum(axis=1,keepdims=True)
    if not np.isfinite(weights).all() or not (weights>0).all():raise ArithmeticError('Invalid normalized precision weights')
    prediction=np.sum(predictions*weights,axis=1)
    return prediction,weights


def load_source_members(source_path):
    """Load existing native D1 or D2 checkpoints by checked reference."""
    source_path=Path(source_path);spec=read_json(source_path);runtime=[]
    if len(spec['members'])!=20:raise ValueError('Expected20 native KRR members')
    for j,item in enumerate(spec['members']):
        if item['member']!=j:raise ValueError('Unexpected member ordering')
        if 'model_path' in item:
            path=Path(item['model_path']);expected=item['model_sha256'];payload=joblib.load(path) if sha256(path)==expected else None
            model=payload
        else:
            path=source_path.parent/item['checkpoint_path'];expected=item['checkpoint_sha256'];payload=joblib.load(path) if sha256(path)==expected else None
            model=payload['model'] if payload is not None else None
        if model is None:raise ValueError('Changed source KRR checkpoint:'+str(path))
        member=prepare_member(model,item['features']);member.update(member=j,source_model_path=str(path),source_model_sha256=expected,source_payload=payload)
        runtime.append(member)
    return spec,runtime


def runtime_from_spec(model_path):
    """Load a frozen ensemble rule,without initializing any dataset or targets."""
    spec=read_json(model_path)
    if spec.get('method')!=METHOD or spec.get('fixed70_30_used') is not False:raise ValueError('Unsupported weighting rule')
    if spec.get('EPS_eV_squared')!=ERROR_FLOOR_EV2:raise ValueError('Error floor differs from version1')
    source_path=Path(spec['source_ensemble'])
    if sha256(source_path)!=spec['source_sha256']:raise ValueError('Source ensemble changed')
    original,runtime=load_source_members(source_path)
    if len(spec['members'])!=len(runtime) or original['training_compounds']!=spec['training_compounds']:raise ValueError('Source/member schema mismatch')
    for record,member in zip(spec['members'],runtime):
        if record['member']!=member['member'] or record['features']!=member['features']:raise ValueError('Feature routing changed')
        scale=float(record['calibration_scale'])
        if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid frozen scale')
        member['calibration_scale']=scale
    return spec,runtime


def predict_runtime(runtime,query):
    predictions=[];scores=[]
    for member in runtime:
        prediction,score=member_prediction_and_score(member,query);predictions.append(prediction);scores.append(member['calibration_scale']*score)
    components=np.array(predictions).T;calibrated_scores=np.array(scores).T;prediction,weights=combine(components,calibrated_scores)
    return prediction,components,weights,calibrated_scores


def predict(model_path,query):
    spec,runtime=runtime_from_spec(model_path)
    return predict_runtime(runtime,query)
