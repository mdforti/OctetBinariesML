"""Render the corrected campaign with the repository's existing notebook styles."""
from __future__ import annotations
import argparse,ast,contextlib,hashlib,importlib.util,io,json,os,sys
from collections import Counter
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'analysis/matplotlib_cache'))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
import rpi_common as c
run=c.run
BASE=c.HERE.parent
sys.path.insert(0,str(run.CODE))
import analyze_saved_results as diag
LABELS=['AtomF']+[f'AtomF+Rec{x}' for x in '₁₂₃₄₅₆₇₈']
METRICS=('MAE','RMSE','R2','MaxAE')


def functions(source,namespace):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'original notebook plotting functions','exec'),namespace)


def benchmark(dataset):
    path=run.CODE/'render_final_comparisons.py'
    spec=importlib.util.spec_from_file_location('rpi_benchmarks_'+dataset,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=c.REPO/'leakage_free_ensemble_models'/dataset
    frame,sources=module.reference_metrics(dataset,'both')
    return frame,sources


def notebook_context(dataset):
    nbpath=c.REPO/'Notebooks/krr_sisso_compare.ipynb';nb=json.loads(nbpath.read_text())
    plt.rcdefaults();fw,fh=plt.rcParams['figure.figsize']
    context=dict(np=np,pd=pd,plt=plt,mticker=mticker,models=LABELS,fw=fw,fh=fh,DS=dataset,N_SAMPLES=82 if dataset=='D1' else 78)
    functions(''.join(nb['cells'][6]['source']),context)
    code=''.join(nb['cells'][7]['source']).replace(' (eV)',' (eV/atom)')
    functions(code,context)
    return context,nbpath


def corrected_performance(dataset,destination):
    root=BASE/dataset/'results';krr=pd.read_csv(root/'KRR_MAIN_ALL_METRICS.csv');sisso=pd.read_csv(root/'SISSO_ALL_METRICS.csv')
    refs,sources=benchmark(dataset);refs.to_csv(root/'REFERENCE_HORIZONTAL_LINES.csv',index=False)
    ctx,nbpath=notebook_context(dataset)
    tables={'krr':krr,'sisso':sisso[sisso.dimension==2],'sisso3d':sisso[sisso.dimension==3]}
    def series(curve,part,metric,kind):
        group=tables[curve].query('partition==@part').sort_values('level');assert group.level.tolist()==list(range(9))
        key=metric+'_'+{'mean':'mean','std':'std','max':'max'}[kind]
        return group[key].to_numpy()
    ctx['series']=series;ctx['ACTIVE']=['krr','sisso','sisso3d']
    ctx['CURVES']={
        'krr':dict(label='KRR ensemble',color='#000080',ls='-',mk={'train':'o','test':'s'}),
        'sisso':dict(label='2D SISSO ensemble',color='#ff7f0e',ls='--',mk={'train':'^','test':'v'}),
        'sisso3d':dict(label='3D SISSO ensemble',color='#d62728',ls=':',mk={'train':'<','test':'>'})}
    ctx['METRIC_NAMES']={'R2':'R² Score','MAE':'MAE','RMSE':'RMSE','MaxAE':'split MaxAE'}
    ctx['REFERENCES']=[]
    for version,group in refs.groupby('reference_version'):
        corrected=version=='corrected_three_descriptors_no_SFS'
        label='Reference KRR: corrected 3 descriptors' if corrected else 'Paper reference KRR'
        ctx['REFERENCES'].append((label,group,dict(color='#2ca02c' if corrected else '#6A3D9A',linestyle='--' if corrected else ':')))
    def ref_value(frame,metric,part,kind):
        row=frame[frame.partition==part].iloc[0]
        key=('maximum_split_'+metric) if kind=='max' else metric+'_mean'
        value=float(row.get(key,np.nan));error=row.get(metric+'_std',np.nan)
        return value,None if kind=='max' or pd.isna(error) else float(error)
    ctx['reference_value']=ref_value
    for metric in METRICS:
        for kind in (['mean','max'] if metric in ('MAE','RMSE') else ['mean']):
            fig,tp,disp=ctx['make_figure'](metric,kind)
            name=f'{tp}_{metric}_{dataset}_KRR_SISSO'
            fig.savefig(destination/(name+'.pdf'),bbox_inches='tight')
            fig.savefig(destination/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
    return dict(notebook=str(nbpath.relative_to(c.REPO)),notebook_sha256=run.core.sha256(nbpath),reference_sources=sources,
        all150_splits=True,negative_R2_retained=True,statistic_SD='population split SD',original_notebook_functions_reused=True)


def comparisons(dataset,destination):
    frame=pd.read_csv(BASE/dataset/'results/PAPER_PREVIOUS_CORRECTED_COMPARISON.csv')
    refs,_=benchmark(dataset)
    panels=[('MAE_mean','Mean MAE (eV/atom)'),('RMSE_mean','Mean RMSE (eV/atom)'),('R2_mean','Mean R²'),
        ('MaxAE_mean','Mean split MaxAE (eV/atom)'),('maximum_split_MAE','Maximum split MAE (eV/atom)'),
        ('maximum_split_RMSE','Maximum split RMSE (eV/atom)'),('maximum_individual_error','Worst individual error (eV/atom)'),('negative_R2_splits','Negative-R² splits')]
    for part in ('train','test'):
        plt.rcdefaults();fig,axes=plt.subplots(2,4,figsize=(18,9))
        for ax,(key,label) in zip(axes.flat,panels):
            for method,title,color,marker in [('paper_global_SFS_70_30','Paper feature-level models','#777777','o'),
                ('previous_final_wrong_rpi','Previous revised input','#0072B2','s'),('corrected_rpi','Corrected rπ','#009E73','D')]:
                group=frame[(frame.partition==part)&(frame.comparison_method==method)].sort_values('level')
                assert len(group)==9
                ax.plot(group.level,group[key],marker=marker,color=color,label=title,lw=1.6,ms=4)
            for _,row in refs[refs.partition==part].iterrows():
                value=row.get(key,np.nan)
                if pd.notna(value):
                    corrected=row.reference_version=='corrected_three_descriptors_no_SFS'
                    ax.axhline(value,color='#E69F00' if corrected else '#6A3D9A',ls='--' if corrected else ':',lw=1.3,
                        label='Corrected 3-descriptor reference' if corrected else 'Paper 3-descriptor reference')
            ax.set_title(label,fontsize=10);ax.grid(alpha=.2)
            ax.set_xticks(range(9),['AtomF']+[f'Rec{i}' for i in range(1,9)],rotation=35,fontsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.96),fontsize=9)
        fig.suptitle(f'{dataset}: outer {part}, all 150 splits',fontsize=14,y=.995)
        fig.text(.5,.012,'Unavailable historical statistics are left blank. Maximum split error and worst individual error are distinct quantities.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.04,1,.89))
        for suffix in ('pdf','png'):fig.savefig(destination/f'ALL_NINE_{part.upper()}_COMPARISON.{suffix}',dpi=160,bbox_inches='tight')
        plt.close(fig)


def pfi(dataset,destination):
    root=BASE/dataset/'results';fixed_level=4 if dataset=='D1' else 6
    fixed=pd.read_csv(root/f'PFI_{dataset}_ALL_LEVELS.csv').query('level==@fixed_level').nlargest(15,'mean_MAE_increase')
    average=pd.read_csv(root/f'PFI_{dataset}_NINE_LEVEL_AVERAGE.csv').head(18)
    nbpath=c.REPO/'KRR_ensamble_ML_model/feat_imp.ipynb';nb=json.loads(nbpath.read_text());previous=Path.cwd()
    try:
        os.chdir(destination)
        for kind,frame,index in [('fixed',fixed,7),('average',average,13)]:
            plt.rcdefaults();shown=frame.copy();shown['feature']=shown.feature.map(diag.label)
            if kind=='average':shown['count']=100*shown.selection_fraction
            shown=shown.rename(columns={'mean_MAE_increase':'importance_mean','split_SD' if kind=='fixed' else 'average_split_SD':'importance_std'})
            context=dict(plt=plt,np=np,pd=pd,cm=cm,Normalize=Normalize,make_axes_locatable=make_axes_locatable,df=shown)
            code=''.join(nb['cells'][index]['source'])
            name=f'PFI_{dataset}_Rec{fixed_level}' if kind=='fixed' else f'PFI_{dataset}_NINE_LEVEL_AVERAGE'
            if kind=='fixed':code=code.replace('permutation_importance_with_ab6.pdf',name+'.pdf')
            else:
                code=code[:code.index('print("Ensemble Feature Importance Summary:')]
                code=code.replace('Avg_ensemble_permutation_importance.pdf',name+'.pdf')
                code=code.replace("Normalize(vmin=df['count'].min(), vmax=total_models)","Normalize(vmin=0, vmax=100)")
                code=code.replace('Number of Models (n)','Eligible member selections (%)').replace("f'n={int(count)}'","f'{count:.0f}%'").replace('i + 0.55','i')
            code=code.replace('Performance Loss (MAE)','MAE increase (eV/atom)' if kind=='fixed' else 'Mean MAE increase (eV/atom)')
            code=code.replace("ax.set_xlim(0, max(df['importance_mean'] + df['importance_std']) * 1.15)","ax.set_xlim(min(0,float((df['importance_mean']-df['importance_std']).min())*1.1), max(float((df['importance_mean']+df['importance_std']).max())*1.15,1e-6))")
            code=code.replace("ax.set_xlim(0, max(df['importance_mean'] + df['importance_std']) * 1.1)","ax.set_xlim(min(0,float((df['importance_mean']-df['importance_std']).min())*1.1), max(float((df['importance_mean']+df['importance_std']).max())*1.1,1e-6))")
            with contextlib.redirect_stdout(io.StringIO()):exec(compile(code,'original PFI notebook cell','exec'),context)
            context['fig'].savefig(name+'.png',dpi=120,bbox_inches='tight');plt.close('all')
            frame.to_csv(root/(name+'_PLOTTED.csv'),index=False)
    finally:os.chdir(previous)
    return dict(notebook=str(nbpath.relative_to(c.REPO)),sha256=run.core.sha256(nbpath),cells=[7,13],
        repeats_per_split=20,outer_splits=150,averaged_levels=9,
        average_errorbar='Sample SD over the 150 equal-nine-level split means, with zeros for unused/ineligible level features',
        selection_frequency='Selected member lists / eligible member lists; atomic denominator 27000, recursion-order-dependent denominator otherwise')


def descriptors(dataset,destination):
    nbpath=c.REPO/'sisso_ensemble/2D/Results/Results.ipynb';nb=json.loads(nbpath.read_text());ctx=dict(plt=plt)
    functions(''.join(nb['cells'][4]['source']),ctx)
    for dim in (2,3):
        plt.rcdefaults();frame=pd.read_csv(BASE/dataset/'results'/f'SISSO_{dim}D_TERM_FREQUENCIES.csv');top=frame.head(15)
        counter=Counter({'$'+r.latex+'$':r.count for r in top.itertuples()})
        fig,ax=ctx['plot_counter'](counter,title=f'{dataset}, {dim}D SISSO: {len(frame):,} distinct terms; {27000*dim:,} selections',top_k=15,label_fontsize=10)
        ax.set_xlabel('Number of term selections',fontweight='bold')
        for patch,row in zip(ax.patches,reversed(list(top.itertuples()))):
            ax.text(patch.get_width()+top['count'].max()*.012,patch.get_y()+patch.get_height()/2,f'{100*row.fraction:.2f}%',va='center',fontsize=9)
        ax.set_xlim(0,top['count'].max()*1.18)
        for ext in ('pdf','png'):fig.savefig(destination/f'SISSO_{dataset}_{dim}D_TERM_FREQUENCIES.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    return dict(notebook=str(nbpath.relative_to(c.REPO)),sha256=run.core.sha256(nbpath),canonicalization='Exact operator trees; sort operands for commutative add, multiply and absolute difference only')


def orbital(dataset,destination):
    frame=pd.read_csv(BASE/dataset/'results/KRR_PER_SPLIT_METRICS.csv');main=frame[(frame.variant=='main')&(frame.level==0)].copy()
    parts=[]
    for variant in ('avg','sp'):
        copy=main.copy();copy['variant']=variant;parts.append(copy)
    rows=pd.concat([frame[frame.variant!='main']]+parts,ignore_index=True)
    from render_orbital_publication import render
    run.OUT=BASE/'analysis'
    path=destination/f'ORBITAL_RESOLUTION_{dataset}.pdf'
    render(dataset,rows,path)
    # Also emit a directly viewable raster of the same paired data.
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for row,part in enumerate(('train','test')):
        for ax,metric in zip(axes[row],METRICS):
            for variant,color,marker in [('avg','#000080','s'),('sp','#ff7f0e','o')]:
                group=rows[(rows.partition==part)&(rows.variant==variant)]
                means=group.groupby('level')[metric].mean();std=group.groupby('level')[metric].std(ddof=0)
                ax.errorbar(means.index,means,std,color=color,marker=marker,label=variant,capsize=2)
            ax.set_title(f'{part}: {metric}');ax.grid(alpha=.2);ax.set_xticks(range(9));ax.set_xlabel('Recursion order')
    axes[0,0].legend(frameon=False);fig.suptitle(dataset+': paired orbital inputs, mean ± population split SD');fig.tight_layout()
    fig.savefig(destination/f'ORBITAL_RESOLUTION_{dataset}.png',dpi=160,bbox_inches='tight');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['D1','D2']);args=parser.parse_args()
    for dataset in ([args.dataset] if args.dataset else ['D1','D2']):
        destination=BASE/dataset/'plots';destination.mkdir(parents=True,exist_ok=True)
        report=dict(dataset=dataset,performance=corrected_performance(dataset,destination))
        comparisons(dataset,destination);report['PFI']=pfi(dataset,destination);report['SISSO']=descriptors(dataset,destination)
        orbital(dataset,destination)
        report.update(generator_sha256=run.core.sha256(Path(__file__)),protocol_sha256=c.protocol()['protocol_sha256'],new_fits=0,
            plots={p.name:run.core.sha256(p) for p in destination.iterdir() if p.suffix in ['.pdf','.png']})
        run.write(BASE/dataset/'results/PLOT_PROVENANCE.json',report)
        print('PLOTS_COMPLETE',dataset,len(report['plots']),flush=True)

if __name__=='__main__':main()
