from pathlib import Path
import hashlib,json,os
SISSO_ROOT=Path(__file__).resolve().parents[1]
DATASET='D2'
LEVEL=int(os.environ.get('OCTET_SISSO_LEVEL','0'))
assert 0<=LEVEL<=8
TRIAL=SISSO_ROOT/f'level_{LEVEL:02d}'
REPO=next(p for p in SISSO_ROOT.parents if (p/'data/all_atomic_features.csv').is_file())
CORE=REPO/'leakage_free_ensemble_models'/DATASET/'code'
SCRATCH=Path('/home/storage/kumarrn7/octet_binaries_ml/sisso_domain_validation_mse_20261108')/DATASET/f'level_{LEVEL:02d}'
PYTHON='/home/storage/kumarrn7/software/sissopp-1.2.6/bin/python'
BUILD='1fac92a548d446b44976c0350f60838c8cc5e6cc'
PARAMS={'data_file':'data.csv','property_key':'energy_diff','desc_dim':3,
    'n_sis_select':100,'max_leaves':4,'max_rung':2,'calc_type':'regression',
    'min_abs_feat_val':1e-5,'max_abs_feat_val':1e8,'n_residual':10,
    'n_models_store':1,'n_rung_generate':1,'n_rung_store':0,
    'leave_out_frac':0.0,'leave_out_inds':[],'verbose':False,
    'opset':['add','sub','abs_diff','mult','div','inv','abs','exp','log','sq','cb','sqrt','cbrt','neg_exp']}

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)
