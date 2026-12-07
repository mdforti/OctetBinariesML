"""Render the completed Cu/Ag comparison with the established notebook styles."""
from pathlib import Path
import ast,contextlib,hashlib,importlib.util,io,json,os,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'analysis/matplotlib_cache'))
sys.path.insert(0,str(ROOT/'code'))
import rpi_common as c
old=c.REPO/'leakage_free_ensemble_models/rerun_rpi_corrected/code/render_rpi_results.py'
spec=importlib.util.spec_from_file_location('cuag_existing_plot_styles',old);render=importlib.util.module_from_spec(spec);spec.loader.exec_module(render)
render.BASE=ROOT

def benchmark(ds):
 source=ROOT/'inputs'/ds/'REFERENCE_HORIZONTAL_LINES.csv';f=pd.read_csv(source)
 return f[f.reference_version=='corrected_three_descriptors_no_SFS'].copy(),{'unchanged_reference_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
render.benchmark=benchmark

# These two functions use the previously corrected nine-level zero-fill and SD convention.
source=c.REPO/'leakage_free_ensemble_models/rerun_sisso_ev/analysis_code/render_results.py'
nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ['primary','distributions']]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'accepted primary/distribution plotting functions','exec'),globals())

def comparisons(dataset,method,part,destination):
 frame=pd.read_csv(ROOT/'analysis/REPORTED_VS_CUAG_ALL_METRICS.csv')
 panels=[('MAE_mean','Mean MAE (eV/atom)'),('RMSE_mean','Mean RMSE (eV/atom)'),('R2_mean','Mean R²'),
  ('MaxAE_mean','Mean split MaxAE (eV/atom)'),('maximum_split_MAE','Maximum split MAE (eV/atom)'),
  ('maximum_split_RMSE','Maximum split RMSE (eV/atom)'),('maximum_individual_error','Worst individual error (eV/atom)'),('negative_R2_splits','Negative-R² splits')]
 plt.rcdefaults();fig,axes=plt.subplots(2,4,figsize=(18,9))
 for ax,(key,label) in zip(axes.flat,panels):
  for protocol,title,color,marker in [('reported','Reported revision','#0072B2','s'),('CuAg d corrected','Cu/Ag d corrected','#009E73','D')]:
   g=frame.query('dataset==@dataset and method==@method and partition==@part and protocol==@protocol').sort_values('level')
   assert len(g)==9 and (g.n==150).all()
   ax.plot(g.level,g[key],color=color,marker=marker,label=title,lw=1.6,ms=4)
  ax.set_title(label,fontsize=10);ax.grid(alpha=.2)
  ax.set_xticks(range(9),['AtomF']+[f'Rec{i}' for i in range(1,9)],rotation=35,fontsize=8)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,.96))
 fig.suptitle(f'{dataset}: {method}, outer {part}, all 150 splits',y=.995,fontsize=14)
 fig.text(.5,.012,'Mean split MaxAE, maximum split error and worst individual error are distinct statistics. All finite outcomes are retained.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.89))
 name=f'{method.replace(" ","_")}_{part.upper()}_REPORTED_VS_CUAG'
 for ext in ['pdf','png']:fig.savefig(destination/(name+'.'+ext),dpi=160,bbox_inches='tight')
 plt.close(fig)

def main():
 assert json.loads((ROOT/'analysis/FINAL_VERIFIED.json').read_text())['passed']
 provenance=dict(protocol_sha256=c.protocol()['protocol_sha256'],new_fits=0,new_SFS=0,reported_models_replaced=False,datasets={})
 for ds in ['D1','D2']:
  dest=ROOT/ds/'plots';dest.mkdir(exist_ok=True)
  provenance['datasets'][ds]=dict(performance=render.corrected_performance(ds,dest),PFI=render.pfi(ds,dest),SISSO=render.descriptors(ds,dest))
  for method in ['KRR','SISSO 2D','SISSO 3D']:
   for part in ['train','test']:comparisons(ds,method,part,dest)
  print('Rendered performance, all-metric comparisons, PFI and term frequencies',ds,flush=True)
 combined=ROOT/'analysis/plots';combined.mkdir(exist_ok=True)
 primary(2,combined);primary(3,combined);distributions(combined)
 provenance['files']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for d in [ROOT/'D1/plots',ROOT/'D2/plots',combined] for p in d.iterdir() if p.suffix in ['.pdf','.png']}
 provenance['source_sha256']={str(p.relative_to(c.REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),old,source,c.REPO/'Notebooks/krr_sisso_compare.ipynb',c.REPO/'KRR_ensamble_ML_model/feat_imp.ipynb',c.REPO/'sp_orbital_study/sisso_feat_imp.py']}
 (ROOT/'analysis/PLOT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print('PLOTS_COMPLETE',len(provenance['files']),flush=True)

if __name__=='__main__':main()
