"""Render the eV SISSO results with the repository's existing figure styles."""
from pathlib import Path
import contextlib, hashlib, io, json, os, sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'analysis/matplotlib_cache'))
sys.path.insert(0,str(ROOT/'code'))
import campaign as c
import render_rpi_results as render
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

def primary(dimension, destination):
    frames=[];means=[]
    for ds in ('D1','D2'):
        sparse=pd.read_csv(ROOT/ds/'results/SISSO_PRIMARY_SELECTION_FREQUENCIES.csv').query('dimension==@dimension')
        index=pd.MultiIndex.from_product([sorted(sparse.feature.unique()),range(9)],names=['feature','level'])
        f=sparse.set_index(['feature','level']).reindex(index).reset_index()
        f['dataset']=ds;f['count']=f['count'].fillna(0).astype(int);f['frac']=f['count']/(3000*dimension)
        f['feature_set']=f.level.map(lambda n:'atomic' if n==0 else f'ab{n}')
        for name,g in f.groupby('feature'):
            count=int(sparse.loc[sparse.feature==name,'count'].sum())
            np.testing.assert_allclose(g.frac.mean(),count/(27000*dimension),rtol=1e-14,atol=1e-16)
            means.append(dict(dataset=ds,dimension=dimension,feature=name,count=count,mean_fraction=g.frac.mean(),
                              SD_across_nine_levels=g.frac.std(ddof=1),nonzero_levels=int((g['count']>0).sum())))
        frames.append(f)
    source=(c.REPO/'sp_orbital_study/sisso_feat_imp.py').read_text()
    block=source[source.index('def consensus('):source.index('# ---- Fig 2:')]
    block=block.replace("n_sets=('feature_set', 'nunique')","n_sets=('count', lambda a: int((a > 0).sum()))")
    block=block.replace('consensus primary-feature importance ','primary-feature selection frequency ')
    block=block.replace('2D SISSO ensemble',f'{dimension}D SISSO ensemble')
    block=block.replace('sisso_featimp_consensus_D1_D2',f'SISSO_{dimension}D_PRIMARY_FREQUENCIES')
    plt.rcdefaults();fw,fh=plt.rcParams['figure.figsize']
    context=dict(freq=pd.concat(frames,ignore_index=True),plt=plt,np=np,pd=pd,cm=cm,Normalize=Normalize,Patch=Patch,os=os,
                 OUT=str(destination),fw=fw,fh=fh,DATASETS=['D1','D2'],DS_LABEL={'D1':'D1 — 82 compounds','D2':'D2 — 78 compounds'},
                 to_latex=render.diag.label,is_rec=lambda n:n.startswith(('Diff_','Ratio_')),C_ATOM='#8a8a8a',C_REC='#000080')
    with contextlib.redirect_stdout(io.StringIO()):exec(compile(block,'existing SISSO primary-frequency plot','exec'),context)
    plt.close('all')
    pd.DataFrame(means).to_csv(ROOT/'analysis'/f'SISSO_{dimension}D_PRIMARY_NINE_LEVEL_MEANS.csv',index=False)

def distributions(destination):
    for dim,color in ((2,'#ff7f0e'),(3,'#d62728')):
        plt.rcdefaults();fig,axes=plt.subplots(2,2,figsize=(12.8,9.6))
        for i,ds in enumerate(('D1','D2')):
            ctx,_=render.notebook_context(ds)
            f=pd.read_csv(ROOT/ds/'results/SISSO_PER_SPLIT_METRICS.csv').query('dimension==@dim and partition=="test"')
            for j,metric in enumerate(('MAE','RMSE')):
                ax=axes[i,j];values=[f.query('level==@level')[metric].to_numpy() for level in range(9)]
                assert all(len(v)==150 for v in values)
                ax.boxplot(values,positions=np.arange(9),widths=.55,patch_artist=True,showfliers=True,
                    boxprops=dict(facecolor=color,alpha=.25,edgecolor=color),medianprops=dict(color=color,linewidth=1.5),
                    flierprops=dict(marker='o',markersize=3,markerfacecolor='none',markeredgecolor=color,alpha=.55))
                for level in range(9):
                    neg=f.query('level==@level and R2<0');ax.scatter(np.full(len(neg),level),neg[metric],s=17,color='#c00000',zorder=4)
                ctx['style_axis'](ax,f'Test {metric} (eV/atom)')
                ax.text(.03,.95,f'{ds}, SISSO {dim}D',transform=ax.transAxes,va='top',fontweight='bold',
                        bbox=dict(facecolor='white',edgecolor='.6',boxstyle='round,pad=.2'))
                ax.set_ylim(bottom=0)
        fig.subplots_adjust(left=.08,right=.99,top=.97,bottom=.17,hspace=.72,wspace=.22)
        for ext in ('pdf','png'):fig.savefig(destination/f'SISSO_{dim}D_ALL_SPLIT_DISTRIBUTIONS.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)

def main():
    render.BASE=ROOT
    original_benchmark=render.benchmark
    def benchmark(ds):
        frame,sources=original_benchmark(ds)
        return frame[frame.reference_version=='corrected_three_descriptors_no_SFS'].copy(),sources
    render.benchmark=benchmark
    provenance=dict(native_protocol_sha256=json.loads((ROOT/'code/RUN_SPECIFICATION.json').read_text())['protocol_sha256'],
                    new_fits=0,all_150_outcomes_retained=True,reference='Corrected fixed-three-descriptor KRR; unchanged',datasets={})
    for ds in ('D1','D2'):
        results=ROOT/ds/'results';link=results/'KRR_MAIN_ALL_METRICS.csv'
        source=c.BASE_CODE.parent/ds/'results/KRR_MAIN_ALL_METRICS.csv'
        if link.is_symlink():assert link.resolve()==source.resolve()
        else:
            assert not link.exists();link.symlink_to(os.path.relpath(source,results))
        destination=ROOT/ds/'plots';destination.mkdir(exist_ok=True)
        provenance['datasets'][ds]=dict(performance=render.corrected_performance(ds,destination),
                                        descriptors=render.descriptors(ds,destination))
    combined=ROOT/'analysis/plots';combined.mkdir(exist_ok=True)
    primary(2,combined);primary(3,combined);distributions(combined)
    provenance['plots']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for folder in (ROOT/'D1/plots',ROOT/'D2/plots',combined) for p in folder.iterdir() if p.suffix in ('.pdf','.png')}
    provenance['sources']={str(p.relative_to(c.REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__),c.BASE_CODE/'render_rpi_results.py',c.REPO/'sp_orbital_study/sisso_feat_imp.py')}
    (ROOT/'analysis/PLOT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('PLOTS_COMPLETE',len(provenance['plots']),flush=True)

if __name__=='__main__':
    main()
