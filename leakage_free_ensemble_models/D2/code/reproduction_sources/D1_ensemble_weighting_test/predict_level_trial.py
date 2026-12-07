"""Descriptor-only inference from an isolated original-grid feature-level trial."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'D1_best_model_test'))
from predict_ensemble import predict_ensemble


def load_reference_ensemble(path):
    record=json.loads(Path(path).read_text())
    if record.get('kind')!='original_KRR_feature_level_trial' or len(record['members'])!=20:
        raise ValueError('Invalid feature-level trial manifest')
    members=[]
    for member in record['members']:
        source=Path(member['model_path'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=member['model_sha256']:
            raise ValueError('Changed referenced KRR model')
        members.append(dict(member,model=joblib.load(source)))
    weights=np.asarray([m['weight'] for m in members])
    if not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1.):
        raise ValueError('Invalid individual member weights')
    return {'format_version':1,'members':members,'training_compounds':record['training_compounds'],
        'required_features':sorted(set().union(*(set(m['features']) for m in members)))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--member-output',type=Path)
    args=parser.parse_args()
    for path in (args.output,args.member_output):
        if path and path.exists():parser.error('Use a new prediction output path')
    X=pd.read_csv(args.input,index_col=0)
    result,parts=predict_ensemble(load_reference_ensemble(args.model),X)
    result.to_csv(args.output)
    if args.member_output:parts.to_csv(args.member_output)


if __name__=='__main__':main()
