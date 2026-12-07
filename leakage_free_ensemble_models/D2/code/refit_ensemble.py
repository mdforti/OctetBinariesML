"""Refit one common33 ensemble using raw data and fitting-only feature selection.

The default reuses the verified SFS lists for exactly the same fitting compounds.
--redo-sfs repeats the original forward-floating ten-fold SFS from raw inputs.
All 33 KRR candidates are then evaluated from scratch on ten fitting-pool holdouts.
No outer-test labels are passed to selection, tuning, fitting or calibration.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import joblib,numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV,KFold,ShuffleSplit
from sklearn.pipeline import Pipeline
from mlxtend.feature_selection import SequentialFeatureSelector
from threadpoolctl import threadpool_limits
from data_loader import load_dataset
import final_krr_weighting as core
import hdf5_ensemble as storage

DATASET='D2'
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level',type=int,choices=range(9),default=4)
    p.add_argument('--split',type=int,choices=range(150),default=0)
    p.add_argument('--reference',action='store_true',help='Use the three fixed published descriptors without SFS')
    p.add_argument('--redo-sfs',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Use a new output directory; final artifacts are never overwritten')
    if a.reference and a.redo_sfs:p.error('The fixed-three benchmark does not use SFS')
    lock=core.read_json(ROOT/'code/MODEL_SPECIFICATION.json');grid=core.read_json(ROOT/'code/KRR_GRID.json')
    assert grid['candidate_count']==33 and lock['core_sha256']==core.sha256(Path(core.__file__))
    X,y=load_dataset(DATASET,REPO)
    if a.reference:
        X=pd.DataFrame(dict(feature_1=(X['IP_B (eV_IP)']-X['EA_B (eV_IP)'])/X.r_p_A**2,
            feature_2=abs(X.r_s_A-X.r_p_B)/np.exp(X.r_s_A),feature_3=abs(X.r_p_B-X.r_s_B)/np.exp(X.r_d_A)),index=X.index)
        source=ROOT/f'reference_fixed_three_features/models/published_squared/split_{a.split:03d}/ENSEMBLE.json'
    else:source=ROOT/f'models/level_{a.level:02d}/split_{a.split:03d}/ENSEMBLE.json'
    old=storage.read_json(source);train=old['training_compounds'];test=old['test_compounds'];records=[]
    assert set(train).isdisjoint(test)
    audits=[]
    with threadpool_limits(1):
        for j,(fi,vi) in enumerate(ShuffleSplit(20,test_size=.1,random_state=42).split(train)):
            fit=[train[i] for i in fi];validation=[train[i] for i in vi];saved=old['members'][j]
            assert fit==saved['fit_compounds'] and validation==saved['own_validation_compounds']
            assert (set(fit)|set(validation)).isdisjoint(test)
            if a.reference:names=['feature_1','feature_2','feature_3']
            elif a.redo_sfs:
                import re
                eligible=[f for f in X if (m:=re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)',f)) is None or 1<=int(m.group(1))<=a.level]
                selector=SequentialFeatureSelector(KernelRidge(kernel='poly'),k_features='best',forward=True,floating=True,
                    scoring='neg_mean_squared_error',cv=KFold(10,shuffle=True,random_state=42),n_jobs=1)
                selector.fit(X.loc[fit,eligible],y.loc[fit]);names=list(selector.k_feature_names_)
            else:
                names=saved['features']
                audit=ROOT/f'audits/level_{a.level:02d}/split_{a.split:03d}/TRAINING_AUDIT.json.gz'
                record=json.loads(json.loads(gzip.decompress(storage.read_bytes(audit)))['members'][j]['training_audit_json'])
                assert record['fit_compounds']==fit and record['features']==names
                assert hashlib.sha256(X.loc[fit,names].to_csv().encode()).hexdigest()==record['training_descriptors_sha256']
                assert hashlib.sha256(y.loc[fit].to_csv().encode()).hexdigest()==record['training_targets_sha256']
            T=X.loc[fit,names];assert np.isfinite(T.to_numpy()).all()
            search=GridSearchCV(KernelRidge(),grid['param_grid'],scoring='neg_mean_squared_error',
                cv=ShuffleSplit(10,test_size=.2,random_state=42),n_jobs=1,error_score='raise')
            search.fit(T.to_numpy(),y.loc[fit].to_numpy())
            model=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
                ('scale','passthrough'),('krr',KernelRidge(**search.best_params_))]).fit(T,y.loc[fit])
            member=core.prepare_member(model,names)
            calibration=core.calibrate_member(member,X.loc[validation],y.loc[validation],fit)
            a.output.mkdir(parents=True,exist_ok=True)
            checkpoint=a.output/f'checkpoints/member_{j:02d}.joblib';checkpoint.parent.mkdir(parents=True,exist_ok=True);joblib.dump(model,checkpoint,compress=3)
            model_path=a.output/f'models/level_{0 if a.reference else a.level:02d}/split_{a.split:03d}/ENSEMBLE.json'
            records.append(dict(member=j,features=names,params=search.best_params_,fit_compounds=fit,
                own_validation_compounds=validation,checkpoint_path=os.path.relpath(checkpoint,model_path.parent),model_format='pipeline',
                model_sha256=core.sha256(checkpoint),**{k:v for k,v in calibration.items() if k not in ['fit_compounds','own_validation_compounds']}))
            audits.append(dict(member=j,candidates=search.cv_results_['params'],
                mean_CV_MSE=(-search.cv_results_['mean_test_score']).tolist(),best_candidate_index=int(search.best_index_)))
    spec=dict(kind='portable_final_validation_weighting_v1',version=1,method=core.METHOD,dataset=DATASET,level=0 if a.reference else a.level,
        split=a.split,training_compounds=train,test_compounds=test,members=records,EPS_eV_squared=core.ERROR_FLOOR_EV2,
        fixed70_30_used=False,core_sha256=lock['core_sha256'],candidate_count=33,grid_version='common33')
    model_path.parent.mkdir(parents=True,exist_ok=True);model_path.write_text(json.dumps(spec,indent=2)+'\n')
    (a.output/'TRAINING_AUDIT.json').write_text(json.dumps(dict(SFS_redone=a.redo_sfs,reference_no_SFS=a.reference,
        members=audits,outer_test_labels_used=False),indent=2)+'\n')
    print('Fitted 20 members with the common33 grid and validation-calibrated query weighting; no outer-test targets used.')

if __name__=='__main__':main()
