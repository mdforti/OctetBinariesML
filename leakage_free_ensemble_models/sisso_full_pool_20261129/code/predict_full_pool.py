"""Descriptor-only inference from one full-pool SISSO HDF5 package."""
import argparse,json
import h5py,numpy as np,pandas as pd
import query_precision as qp

def model_at(group,split,member):
    index=20*split+member;offset=group['model_offsets'][index:index+2]
    return json.loads(group['model_bytes'][int(offset[0]):int(offset[1])].tobytes())

def predict_archive(path,dimension,split,query):
    assert dimension in [2,3] and split in range(150)
    predictions=[];scores=[];scales=[]
    with h5py.File(path,'r') as h:
        assert h.attrs['format']=='octet_full_pool_sisso_v1' and h.attrs['packing_complete']
        assert not h.attrs['SFS_used'] and not h.attrs['KRR_fit_used'] and not h.attrs['fixed70_30_used']
        group=h[str(dimension)+'D']
        for member in range(20):
            record=model_at(group,split,member);model=record['model'];cal=record['calibration']
            prediction,basis=qp.model_values(model,query)
            predictions.append(prediction);scores.append(qp.predictive_score(cal['score_geometry'],basis));scales.append(cal['calibration_scale'])
    C=np.asarray(predictions).T;U=np.asarray(scores).T
    prediction,weights,risks=qp.combine(C,U,np.asarray(scales))
    return prediction,C,weights

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive');parser.add_argument('query_csv');parser.add_argument('--dimension',type=int,choices=[2,3],required=True)
    parser.add_argument('--split',type=int,default=0);parser.add_argument('--output',required=True)
    a=parser.parse_args();query=pd.read_csv(a.query_csv,index_col=0)
    prediction,_,_=predict_archive(a.archive,a.dimension,a.split,query)
    pd.DataFrame({'prediction_eV_per_atom':prediction},index=query.index).to_csv(a.output)
