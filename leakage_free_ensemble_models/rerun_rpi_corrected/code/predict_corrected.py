"""Predict from one saved twenty-member ensemble; no selection, tuning or fitting."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import rpi_common as c
import rpi_models as models


def run(dataset):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level',type=int,choices=range(9),required=True)
    p.add_argument('--split',type=int,choices=range(150),default=0,help='Predefined saved outer ensemble; default 0, never chosen by test error')
    p.add_argument('--model',choices=['KRR','SISSO','orbital_avg','orbital_sp'],default='KRR')
    p.add_argument('--dimension',type=int,choices=[2,3]);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--details',type=Path)
    a=p.parse_args()
    if a.model=='SISSO' and a.dimension is None:p.error('Choose --dimension 2 or 3 for SISSO')
    if a.model.startswith('orbital_') and a.level==0:p.error('Use the shared atomic KRR model for level zero')
    query=pd.read_csv(a.input,index_col=0,float_precision='round_trip')
    forbidden=c.run.core.FORBIDDEN_TARGET_COLUMNS|{'energy_difference_eV_per_atom','reference_eV_per_atom'}
    if forbidden&set(query):p.error('Input must contain descriptors only; remove the target/reference energy column')
    radii={'r_p_A','r_s_A','r_p_B','r_s_B'}
    if radii<=set(query):query['r_pi']=(query.r_p_A-query.r_s_A).abs()+(query.r_p_B-query.r_s_B).abs()
    kind={'KRR':'main','SISSO':'SISSO','orbital_avg':'avg','orbital_sp':'sp'}[a.model]
    package=c.HERE.parent/dataset/'models'/kind/f'level_{a.level:02d}.h5'
    if a.model=='SISSO':prediction,components,weights,risk=models.predict_sisso(package,a.dimension,a.split,query)
    else:prediction,components,weights,risk=models.predict_krr(package,a.split,query)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(compound=query.index,energy_difference_RS_minus_ZB_eV_per_atom=prediction)).to_csv(a.output,index=False)
    if a.details:
        a.details.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(a.details,compound_ids=query.index.to_numpy(dtype=str),components=components,weights=weights,relative_risks=risk)
    print(json.dumps(dict(dataset=dataset,model=a.model,level=a.level,split=a.split,dimension=a.dimension,
        queries=len(query),output=str(a.output),new_fits=0,weights_recomputed_from_query_descriptors=True)))
