"""Correct Cu/Ag recursion inputs with corrected r_pi and the audited common33 fit engine."""
from __future__ import annotations
import hashlib,json,os,re,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
FROZEN=REPO/'sp_orbital_study/leakage_free_common33/code'
sys.path.insert(0,str(FROZEN))
import cv_audit_fixed_worker
run=cv_audit_fixed_worker.run
worker=cv_audit_fixed_worker.worker
ORIGINAL_DATA=run.data
FORMULA='abs(r_p_A-r_s_A)+abs(r_p_B-r_s_B)'


def data(dataset,variant,level,corrected=True):
    """Correct r_pi in both arms; change only Cu/Ag recursion values in new arm."""
    assert variant=='main', 'Orbital-resolved corrected Cu/Ag inputs are not available'
    X,y=run.load_dataset(dataset,REPO)
    pattern=r'(?:Diff|Ratio)_RS_ZB_[ab]_(\d+)_(?:ave|min|max)'
    names=[n for n in X if (m:=re.fullmatch(pattern,n)) is None or 1<=int(m.group(1))<=level]
    X=X.loc[:,names].copy()
    X['r_pi']=(X['r_p_A']-X['r_s_A']).abs()+(X['r_p_B']-X['r_s_B']).abs()
    if corrected:
        table=run.pd.read_csv(HERE.parent/'inputs/Diff_&_ratio_rec_coeff_wo_cuag_d_fixed.csv',index_col=0)
        cols=[n for n in names if re.fullmatch(pattern,n)]
        X.loc[:,cols]=table.loc[X.index,cols].to_numpy()
    assert len(X)==(82 if dataset=='D1' else 78)
    assert run.np.isfinite(X.to_numpy()).all() and run.np.isfinite(y).all()
    assert not run.core.FORBIDDEN_TARGET_COLUMNS.intersection(X.columns)
    return X,y


def protocol():
    p=run.read(HERE/'PROTOCOL.json')
    unsigned={k:v for k,v in p.items() if k!='protocol_sha256'}
    assert hashlib.sha256(json.dumps(unsigned,sort_keys=True,allow_nan=False).encode()).hexdigest()==p['protocol_sha256']
    assert p['r_pi_formula']==FORMULA and p['fixed70_30_used'] is False
    for name,digest in p['source_sha256'].items():
        assert run.core.sha256(REPO/name)==digest, 'Changed protocol source: '+name
    return p


def install():
    run.data=data
    run.protocol=protocol


def reconstruct(dataset,variant,level,result):
    X,_=data(dataset,variant,level)
    names=[X.columns[i] for i in result['selected']]
    selected=run.np.asarray(result['selected'],dtype=int)
    fit=run.np.asarray(result['fit_index'],dtype=int)
    params=list(run.ParameterGrid(protocol()['tuning']['grid']))[int(result['candidate'])]
    model=run.final_storage.ArrayPipeline(X.to_numpy()[fit][:,selected],run.np.asarray(result['dual'],dtype=float),run.np.asarray(result['statistics'],dtype=float),params)
    rt=run.core.prepare_member(model,names)
    rt['calibration_scale']=float(result['calibration_scale'])
    prediction,score=run.core.member_prediction_and_score(rt,X)
    run.np.testing.assert_allclose(prediction,result['prediction'],rtol=1e-10,atol=1e-10)
    run.np.testing.assert_allclose(score,result['score'],rtol=1e-9,atol=1e-9)
    return rt

install()
