"""Audit the shared electronic targets or reproduce the historical IF cells.

--mode target requires --primary-source-dir or explicit --fetch-primary.
Pinned primary sources are read and hash-checked, never executed or republished.
--mode curation only reconstructs the two documented historical illustration
cells; it does not establish a prospective cleaning rule or the full historical
production chain. No KRR/SISSO/SFS fit or target change is performed.
Use a new --output directory. D2 is checked as the fixed subset of D1.
"""
from pathlib import Path
import argparse,ast,collections,hashlib,json,re,subprocess,textwrap,urllib.request
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from ase.data import chemical_symbols
import hdf5_ensemble as storage
REPO=Path(__file__).resolve().parents[3]
OUT=None
SOURCES=[{'file': 'ai4materials.models.rst', 'source_path': 'docs/ai4materials.models.rst', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/docs/ai4materials.models.rst', 'sha256': '88acc7c364652368c249bbf097eb3bebb5b0b4ec60ebcf117a4c730a5a8d8e5f'}, {'file': 'l1_l0.py', 'source_path': 'ai4materials/models/l1_l0.py', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/ai4materials/models/l1_l0.py', 'sha256': '4505cbe65de6c1b7428ccf1abce3ee3b8a4ca4c9973e3c14ef07d5efa664fc41'}, {'file': 'utils_binaries.py', 'source_path': 'ai4materials/utils/utils_binaries.py', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/ai4materials/utils/utils_binaries.py', 'sha256': '2ebda856aedf7f3786c77a26debeb50a3eb8055b85390d71d22a8fc865b0738c'}, {'file': 'unit_conversion.py', 'source_path': 'ai4materials/utils/unit_conversion.py', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/ai4materials/utils/unit_conversion.py', 'sha256': '38fdf22916e7d24fa8c1f51bd9a6811b8529799e2157bc7754f46bcc37fb8e4e'}, {'file': 'units.txt', 'source_path': 'ai4materials/utils/units.txt', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/ai4materials/utils/units.txt', 'sha256': '8e7bc00e7d71d1c15c34e2a2c4ccb25b7dd85daaf8c01a98c37491c5da0695b6'}, {'file': 'binaries_ghiringhelli2015.json', 'source_path': 'ai4materials/data/db_ase/binaries_ghiringhelli2015.json', 'url': 'https://raw.githubusercontent.com/angeloziletti/ai4materials/36a339bab90d49468fc54261623d87ce419f459d/ai4materials/data/db_ase/binaries_ghiringhelli2015.json', 'sha256': 'b13e1b412f979c987f16406c5775e48208e8938f67236f9033a873fe99cb1743'}]
SOURCE_COMMIT='36a339bab90d49468fc54261623d87ce419f459d'
PRIMARY_DIR=None
FETCH=False
PRIMARY_CACHE={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return storage.read_json(p)
def primary_bytes(name):
 if name in PRIMARY_CACHE:return PRIMARY_CACHE[name]
 spec=next(x for x in SOURCES if x['file']==name)
 if PRIMARY_DIR:raw=(PRIMARY_DIR/name).read_bytes()
 elif FETCH:
  with urllib.request.urlopen(spec['url'],timeout=60) as r:raw=r.read()
 else:raise ValueError('Pass --primary-source-dir or --fetch-primary')
 if hashlib.sha256(raw).hexdigest()!=spec['sha256']:raise ValueError('Primary-source checksum differs: '+name)
 PRIMARY_CACHE[name]=raw
 return raw
def primary_text(name):return primary_bytes(name).decode()


def composition(formula):
    atoms = []
    for symbol, count in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
        atoms.extend([chemical_symbols.index(symbol)] * int(count or 1))
    return tuple(sorted(atoms))

def curation():
    atomic=pd.read_csv(REPO/'data/atomic_features.csv',index_col=0)
    atomic.index=atomic.index.map(lambda c:'SnSn' if c=='Sn2' else c)
    recursion=pd.read_csv(REPO/'data/Diff_&_ratio_rec_coeff_wo.csv',index_col=0)
    joined=pd.concat([atomic,recursion],axis=1).dropna(axis=1)
    result={};flagged=set()
    for key,values,expected,notebook,index in [
        ('target_only',atomic[['energy_diff']],{'BN','C2'},'outliers_detection_ele_feat.ipynb',4),
        ('recursion_ratio',joined[['Ratio_RS_ZB_b_2_max']],{'LiBr','LiCl'},'outliers_detection_ele_recur.ipynb',6)]:
        model=IsolationForest(contamination=.02,random_state=15)
        flags=model.fit_predict(values)
        compounds=values.index[flags==-1].tolist()
        assert set(compounds)==expected,(key,compounds)
        scores=model.score_samples(values);decision=model.decision_function(values)
        assert np.array_equal(flags==-1,decision<0)
        frame=pd.DataFrame(dict(compound=values.index,input_value=values.iloc[:,0],score_samples=scores,decision_function=decision,flag=flags))
        frame.to_csv(OUT/f'R3_CURATION_{key}.csv',index=False)
        source=REPO/'outliers_detection'/notebook;cell=read(source)['cells'][index]
        result[key]=dict(notebook=str(source.relative_to(REPO)),notebook_sha256=sha(source),cell=index,saved_execution_count=cell.get('execution_count'),input_columns=values.columns.tolist(),n_rows=len(values),explicit_settings=dict(contamination=.02,random_state=15),replay_effective_settings=model.get_params(),effective_max_samples=int(model.max_samples_),offset=float(model.offset_),outlier_rule='decision_function<0, equivalently score_samples<offset_',flagged_compounds=compounds,preprocessing='raw single column; no scaling or winsorization in this cell',replay_sklearn_version=sklearn.__version__)
        flagged.update(compounds)
    a=pd.read_csv(REPO/'data/all_atomic_features.csv',index_col=0)
    manifest=read(REPO/'leakage_free_ensemble_models/D2/reference_fixed_three_features/run_manifest.json')
    first=manifest['partitions'][0]
    d2=set(first['training_compounds'])|set(first['test_compounds'])
    assert len(d2)==78 and set(a.index)-d2==flagged,(set(a.index)-d2,flagged)
    result['scope']='Reconstruction of saved target-only/ratio-only illustration cells. Earlier exploratory multivariate/winsorized cells are not merged into this rule. Historical original environment is not inferred.'
    result['D2_excluded_compounds']=sorted(flagged)
    result['plotted_input_column']='Ratio_RS_ZB_b_2_max'
    result['correct_symbol']='(b_2)^max_r'
    result['D1_primary_D2_fixed_sensitivity']=True
    (OUT/'CURATION_RECONSTRUCTION.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Historical illustration cells reconstructed; no prospective exclusion rule claimed.')


def target_source():
    manifest = {'commit':SOURCE_COMMIT,'files':SOURCES}
    for item in manifest['files']:
        assert hashlib.sha256(primary_bytes(item['file'])).hexdigest() == item['sha256']
    docs = primary_text('ai4materials.models.rst')
    block = docs[docs.index('    dict_delta_e = dict('):]
    block = block[:block.index("    df_atomic_features['target']")]
    expression = ast.parse(textwrap.dedent(block)).body[0].value
    assert isinstance(expression, ast.Call) and expression.func.id == 'dict'
    targets = {composition(k.arg): ast.literal_eval(k.value) for k in expression.keywords}
    assert len(targets) == 82
    # Check the actual energy arithmetic, independently of the target dictionary.
    code = primary_text('l1_l0.py')
    assert 'energy_diff = (energy_label_1 - energy_label_0).item(0)' in code
    assert 'energy_diff = energy_diff / 2.0' in code
    assert 'rocksalt  --> label=1' in code and 'zincblende --> label=0' in code
    assert 'energy_list = [item * 0.5 for item in energy_list]' in primary_text('utils_binaries.py')
    joule_per_eV = float(re.search(r'electronVolt\s*=\s*([\deE.+-]+)\s*\* J', primary_text('units.txt')).group(1))
    database = json.loads(primary_text('binaries_ghiringhelli2015.json'))
    phases = collections.defaultdict(dict)
    for item in database.values():
        if not isinstance(item, dict) or 'numbers' not in item:
            continue
        assert len(item['numbers']) == 2
        sg = item['data']['spgroup_nb']
        # For elemental A=A cases the same geometries have enhanced symmetry.
        phase = {225: 'RS', 221: 'RS', 216: 'ZB', 227: 'ZB'}[sg]
        key = tuple(sorted(item['numbers']))
        assert phase not in phases[key]
        phases[key][phase] = item
    assert len(phases) == 82 and all(set(v) == {'RS', 'ZB'} for v in phases.values())
    native = pd.read_csv(REPO / 'data/all_atomic_features.csv', index_col=0).energy_diff
    rows = []
    for formula, stored in native.items():
        key = composition(formula)
        rs, zb = phases[key]['RS'], phases[key]['ZB']
        cell = (rs['data']['energy_total'] - zb['data']['energy_total']) / joule_per_eV
        per_atom = cell / 2
        rows.append(dict(compound=formula,stored_target_eV_per_atom=float(stored),
            source_example_eV_per_atom=targets[key],raw_RS_total_J=rs['data']['energy_total'],
            raw_ZB_total_J=zb['data']['energy_total'],cell_atoms=2,
            raw_RS_minus_ZB_eV_per_AB=cell,raw_RS_minus_ZB_eV_per_atom=per_atom,
            stored_minus_source_eV_per_atom=float(stored)-targets[key],
            source_minus_raw_eV_per_atom=targets[key]-per_atom,
            RS_NOMAD_uri=rs['data']['nmd_uri'],ZB_NOMAD_uri=zb['data']['nmd_uri']))
    audit = pd.DataFrame(rows)
    assert len(audit) == 82
    assert abs(audit.stored_minus_source_eV_per_atom).max() < 2.2e-8
    assert abs(audit.source_minus_raw_eV_per_atom).max() < 1e-9
    csv_checks = []
    for name in ['Complete_data.csv','New_Complete_data.csv','New_Complete_data_wo.csv',
                 'all_atomic_features.csv','all_atomic_features_renamed.csv','atomic_features.csv',
                 'diff_ele_features.csv','ele_feature_with_EN.csv']:
        frame = pd.read_csv(REPO / 'data' / name, index_col=0)
        column = 'energy_diff' if 'energy_diff' in frame else r'$\Delta E (RS-ZB)$'
        current = {composition(str(f)): float(v) for f,v in frame[column].items()}
        max_diff = max(abs(current[composition(f)] - value) for f,value in native.items())
        assert len(current) == 82 and max_diff == 0
        csv_checks.append(dict(file='data/'+name,rows=len(current),max_difference=max_diff))
    history = subprocess.run(['git','show','6243862d50:data/atomic_features.csv'],cwd=REPO,capture_output=True,text=True)
    historical = history.stdout if history.returncode==0 else (REPO/'data/atomic_features.csv').read_text()
    from io import StringIO
    old = pd.read_csv(StringIO(historical),index_col=0).energy_diff
    old_by_composition = {composition(f): float(v) for f,v in old.items()}
    historical_diff = max(abs(old_by_composition[composition(f)]-v) for f,v in native.items())
    assert historical_diff == 0
    out = OUT
    audit.to_csv(out / 'TARGET_NORMALIZATION_ALL82.csv',index=False)
    report = dict(rows=82,source_commit=manifest['commit'],source_units='eV/atom',
        definition='(E_RS(two-atom cell)-E_ZB(two-atom cell))/2',
        per_AB_formula_unit_value_is='2 * stored target',
        source_joule_per_eV=joule_per_eV,normalization_confirmed=True,
        machine_readable_target_source_identified=True,
        maximum_stored_vs_source_difference_eV_per_atom=float(abs(audit.stored_minus_source_eV_per_atom).max()),
        maximum_source_vs_raw_difference_eV_per_atom=float(abs(audit.source_minus_raw_eV_per_atom).max()),
        source_raw_structures=164,atoms_in_each_source_cell=2,
        all_target_CSVs=csv_checks,initial_atomic_CSV_commit='6243862d50',
        initial_atomic_CSV_max_difference=historical_diff, historical_commit_checked=history.returncode==0,
        printed_SI_variant_cause_confirmed=False,
        small_stored_vs_example_precision_difference_cause_confirmed=False,
        targets_changed=False,model_fits=0,
        interpretation='Formation references cancel at fixed composition. This cancellation does not choose atom versus formula-unit normalization.')
    (out / 'TARGET_NORMALIZATION_VERIFIED.json').write_text(json.dumps(report,indent=2)+'\n')
    print('All82 source targets and two-atom normalization verified; targets unchanged.')
    return report


def main():
 global OUT,PRIMARY_DIR,FETCH
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['target','curation'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--primary-source-dir',type=Path);p.add_argument('--fetch-primary',action='store_true');a=p.parse_args()
 if a.output.exists():p.error('Use a new output directory')
 if a.mode=='target' and not (a.primary_source_dir or a.fetch_primary):p.error('target mode needs primary sources')
 OUT=a.output;OUT.mkdir(parents=True);PRIMARY_DIR=a.primary_source_dir;FETCH=a.fetch_primary
 if a.mode=='target':target_source()
 else:curation()
if __name__=='__main__':main()
