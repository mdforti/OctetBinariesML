"""Descriptor-only inference from a complete scaled-KRR HDF5 level package."""
import argparse,json
import h5py,numpy as np,pandas as pd
from scipy.linalg import cholesky
import core

class Preprocessing:
    def __init__(self,median,mean,scale):self.statistics_=np.asarray(median);self.mean_=np.asarray(mean);self.scale_=np.asarray(scale)
    def transform(self,values):
        a=np.array(values,dtype=float,copy=True,order='K')
        assert a.ndim==2 and a.shape[1]==len(self.statistics_) and not np.isinf(a).any()
        rows,columns=np.where(np.isnan(a));a[rows,columns]=self.statistics_[columns]
        a-=self.mean_;a/=self.scale_;return a

class ArrayKRR:
    def __init__(self,A,dual,params):
        self.X_fit_=A;self.dual_coef_=np.asarray(dual);self.alpha=float(params['alpha']);self.params=params
    def _get_kernel(self,X,Y=None):
        X=np.asarray(X);Y=X if Y is None else np.asarray(Y);gamma=self.params.get('gamma');gamma=1/X.shape[1] if gamma is None else float(gamma)
        if self.params['kernel']=='poly':
            a=X@Y.T;a*=gamma;a+=self.params.get('coef0',1.);a**=self.params.get('degree',3);return a
        assert self.params['kernel']=='rbf'
        a=-2*(X@Y.T);a+=np.einsum('ij,ij->i',X,X)[:,None];a+=np.einsum('ij,ij->i',Y,Y)[None,:]
        np.maximum(a,0,out=a)
        if X is Y:np.fill_diagonal(a,0.)
        a*=-gamma;np.exp(a,out=a);return a

class ArrayPipeline:
    def __init__(self,A,dual,params,median,mean,scale):
        self.krr=ArrayKRR(A,dual,params);self.prep=Preprocessing(median,mean,scale);self.named_steps={'krr':self.krr}
    def __getitem__(self,item):
        if isinstance(item,slice) and item.start is None and item.stop==-1 and item.step is None:return self.prep
        raise TypeError('Only stored preprocessing is available')
    def predict(self,values):return self.krr._get_kernel(self.prep.transform(values),self.krr.X_fit_)@self.krr.dual_coef_

def from_result(value):
    order=value['fit_matrix_order'];assert order in ['C','F']
    A=np.array(value['X_fit'],dtype=float,order=order);z=value['scaler'];assert z['enabled']
    return ArrayPipeline(A,value['dual'],value['params'],value['median'],z['mean'],z['scale'])

def predict_archive(path,split,query):
    assert isinstance(query,pd.DataFrame) and not core.FORBIDDEN_TARGET_COLUMNS.intersection(query.columns)
    predictions=[];risks=[]
    with h5py.File(path,'r') as h:
        assert h.attrs['format']=='octet_scaled_krr_v1' and h.attrs['packing_complete'] and h.attrs['fixed70_30_used']==False
        names=h['feature_names'].asstr()[:].tolist();grid=json.loads(h.attrs['candidate_grid_json'])
        assert 0<=split<150
        for member in range(20):
            selected=h['selected_mask'][split,member].astype(bool);ix=np.flatnonzero(selected)
            order=h['fit_matrix_order'][split,member].decode();A=np.array(h['X_fit'][split,member][:,ix],order=order)
            model=ArrayPipeline(A,h['dual'][split,member],grid[int(h['candidate'][split,member])],
                h['median'][split,member,ix],h['scaler_mean'][split,member,ix],h['scaler_scale'][split,member,ix])
            runtime=core.prepare_member(model,[names[i] for i in ix]);pred,score=core.member_prediction_and_score(runtime,query)
            predictions.append(pred);risks.append(float(h['calibration_scale'][split,member])*score)
    components=np.asarray(predictions).T;pred,weights=core.combine(components,np.asarray(risks).T)
    return pred,components,weights

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',required=True);p.add_argument('--split',required=True,type=int);p.add_argument('--query',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    query=pd.read_csv(a.query,index_col=0);prediction,_,_=predict_archive(a.archive,a.split,query)
    pd.DataFrame({'prediction_eV_per_atom':prediction},index=query.index).to_csv(a.output,index_label='compound')
if __name__=='__main__':main()
