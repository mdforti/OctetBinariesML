"""Predict with a saved eV-class SISSO ensemble; no discovery or fitting."""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[1]/'leakage_free_ensemble_models/rerun_rpi_corrected/code'))
import rpi_common as c
import rpi_models as models
import numpy as np
import pandas as pd

def run(dataset):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['SISSO'],default='SISSO')
    parser.add_argument('--level',type=int,choices=range(9),required=True)
    parser.add_argument('--dimension',type=int,choices=[2,3],required=True)
    parser.add_argument('--split',type=int,choices=range(150),default=0,
                        help='Fixed saved outer ensemble; default 0, never chosen by test error')
    parser.add_argument('--package',type=Path)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--details',type=Path)
    args=parser.parse_args()
    query=pd.read_csv(args.input,index_col=0,float_precision='round_trip')
    forbidden=c.run.core.FORBIDDEN_TARGET_COLUMNS|{'energy_difference_eV_per_atom','reference_eV_per_atom'}
    if forbidden&set(query):parser.error('Input must contain descriptors only; remove target/reference columns')
    if {'r_p_A','r_s_A','r_p_B','r_s_B'}<=set(query):
        query['r_pi']=(query.r_p_A-query.r_s_A).abs()+(query.r_p_B-query.r_s_B).abs()
    package=args.package or ROOT/dataset/'models/SISSO'/f'level_{args.level:02d}.h5'
    spec=json.loads((ROOT/'code/RUN_SPECIFICATION.json').read_text())
    with models.h5py.File(package,'r') as handle:
        assert handle.attrs['protocol_sha256']==spec['protocol_sha256']
        assert handle.attrs['dataset']==dataset and handle.attrs['level']==args.level
    prediction,components,weights,risk=models.predict_sisso(package,args.dimension,args.split,query)
    assert np.isfinite(prediction).all() and np.isfinite(risk).all() and (risk>0).all()
    np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12,atol=1e-12)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(compound=query.index,energy_difference_RS_minus_ZB_eV_per_atom=prediction)).to_csv(args.output,index=False)
    if args.details:
        args.details.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.details,compound_ids=query.index.to_numpy(dtype=str),components=components,weights=weights,relative_risks=risk)
    print(json.dumps(dict(dataset=dataset,model='SISSO',level=args.level,dimension=args.dimension,split=args.split,
                          queries=len(query),new_fits=0,weights_recomputed_from_query_descriptors=True)))
