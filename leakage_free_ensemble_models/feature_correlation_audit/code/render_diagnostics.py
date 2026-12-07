"""Standalone diagnostic figures; does not modify the manuscript's figures."""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import audit

ROOT=audit.ROOT
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})


def label(name):
    match=re.fullmatch(r'(Diff|Ratio)_RS_ZB_([ab])_(\d+)_(ave|min|max)',name)
    if match:
        op,coefficient,order,aggregate=match.groups();aggregate='avg' if aggregate=='ave' else aggregate
        return ('Δ' if op=='Diff' else 'ratio ')+coefficient+order+' ('+aggregate+')'
    return name.split(' (')[0]


def save(fig,name,out):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(out/(name+'.png'),bbox_inches='tight')
    plt.close(fig)


def main():
    out=ROOT/'analysis';figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    assert json.loads((out/'INDEPENDENT_VERIFICATION.json').read_text())['passed']
    summary=pd.read_csv(out/'LEVEL_SUMMARY.csv')
    features=pd.read_csv(out/'FEATURE_CORRELATION_PFI.csv')
    pairs=pd.read_csv(out/'SELECTED_PAIR_CORRELATIONS.csv.gz')
    groups=pd.read_csv(out/'GROUP_PFI_EXACT_MEMBERSHIP_SUMMARY.csv')
    plotted=[];heatmaps=[]
    for ds,level in [('D1',4),('D2',6)]:
        s=summary[summary.dataset==ds].sort_values('level')
        fig,axes=plt.subplots(1,2,figsize=(12,4.1),constrained_layout=True)
        for tag,color in [('90','#006d2c'),('80','#a65e00')]:
            axes[0].plot(s.level,100*s['member_fraction_any_strong_pair_'+tag],'-o',color=color,
                         label='|correlation| ≥ 0.'+tag)
        axes[0].set(ylim=(0,103),ylabel='Members containing a correlated pair (%)',xlabel='Feature level')
        axes[0].legend(loc='lower right',frameon=False)
        axes[1].plot(s.level,s.mean_selected_features,'-o',color='black',label='Selected features')
        axes[1].plot(s.level,s.mean_member_affected_features_90,'-s',color='#006d2c',label='With correlated partner (≥0.90)')
        axes[1].plot(s.level,s.mean_effective_rank,'--^',color='#a65e00',label='Entropy effective rank')
        axes[1].set(ylabel='Mean per member',xlabel='Feature level')
        axes[1].legend(frameon=False,fontsize=8)
        for ax in axes:
            ax.set_xticks(range(9),['AtomF']+[f'Rec{i}' for i in range(1,9)],rotation=35)
            ax.grid(axis='y',alpha=.18)
        fig.suptitle(ds+': correlations among the actual SFS selections\n3,000 members per level; fitting compounds only',fontsize=12)
        save(fig,ds+'_CORRELATION_PREVALENCE',figures)

        f=features[(features.dataset==ds)&(features.level==level)].nlargest(18,'mean_PFI')
        names=f.feature.tolist();q=pairs[(pairs.dataset==ds)&(pairs.level==level)]
        values=q.set_index(['feature_a','feature_b']);fig,axes=plt.subplots(1,2,figsize=(15,8),constrained_layout=True)
        for ax,method in zip(axes,['Pearson','Spearman']):
            matrix=np.full((len(names),len(names)),np.nan);np.fill_diagonal(matrix,1)
            for i,a in enumerate(names):
                for j,b in enumerate(names[:i]):
                    row=values.loc[(a,b)] if (a,b) in values.index else values.loc[(b,a)]
                    if row['member_'+method+'_valid']>=30:matrix[i,j]=matrix[j,i]=row['member_'+method+'_median']
            cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#d0d0d0')
            image=ax.imshow(matrix,vmin=-1,vmax=1,cmap=cmap)
            ax.set_xticks(range(len(names)),[label(n) for n in names],rotation=90,fontsize=8)
            ax.set_yticks(range(len(names)),[label(n) for n in names],fontsize=8)
            ax.set_title('Median selected-pair '+method)
            fig.colorbar(image,ax=ax,shrink=.65,label='Signed correlation')
        fig.suptitle(f'{ds} Rec{level}: top 18 existing PFI features\nCorrelations use member-fitting data; grey means fewer than 30 valid co-selections',fontsize=12)
        save(fig,ds+f'_Rec{level}_SELECTED_CORRELATIONS',figures)
        heatmaps.extend(dict(dataset=ds,level=level,display_rank=i+1,feature=n,label=label(n)) for i,n in enumerate(names))

        selected=groups[(groups.dataset==ds)&(groups.level==level)&(groups.splits_present>=30)].nlargest(10,'mean_group_PFI').sort_values('mean_group_PFI')
        fig,ax=plt.subplots(figsize=(13,7),constrained_layout=True)
        y=np.arange(len(selected))
        ax.barh(y,selected.mean_group_PFI,color='#006d2c',alpha=.8,label='Joint permutation of group')
        ax.plot(selected.mean_sum_individual_PFI,y,'o',mfc='white',mec='black',ms=6,label='Sum of individual PFI')
        labels=[]
        for row in selected.itertuples():
            names=json.loads(row.features)
            chunks=[' + '.join(label(n) for n in names[i:i+3]) for i in range(0,len(names),3)]
            labels.append('\n'.join(chunks)+f'  [{row.splits_present}/150]')
            plotted.append(dict(dataset=ds,level=level,group_id=row.group_id,features=row.features,
                                splits_present=row.splits_present,group_PFI=row.mean_group_PFI,sum_individual_PFI=row.mean_sum_individual_PFI))
        ax.set_yticks(y,labels,fontsize=8)
        ax.set_xlabel('Mean increase in outer-test MAE (eV/atom)')
        ax.set_title(f'{ds} Rec{level}: joint versus individual permutations\nExact groups occurring in at least 30 splits; top 10 by joint PFI')
        ax.legend(loc='lower right',frameon=False,fontsize=9)
        ax.axvline(0,color='black',lw=.6);ax.grid(axis='x',alpha=.15)
        fig.text(.5,-.025,'Means condition on the stated group membership. Brackets show occurrence/150. Group PFI is not additive or causal.',ha='center',fontsize=9)
        save(fig,ds+f'_Rec{level}_GROUPED_PFI',figures)
    pd.DataFrame(plotted).to_csv(out/'PLOTTED_GROUP_PFI.csv',index=False)
    pd.DataFrame(heatmaps).to_csv(out/'HEATMAP_FEATURES.csv',index=False)
    audit.dump(out/'FIGURE_PROVENANCE.json',dict(passed=True,source_sha256=audit.sha(Path(__file__)),
        diagnostic_figures=6,PDFs=6,PNGs=6,heatmap_display='top18 existing PFI; median conditional selected-pair correlations; minimum30 valid co-selections',
        grouped_display='exact groups with>=30 of150 occurrences, top10 by conditional mean joint PFI; all groups remain in complete tables',
        bar_values_are_conditional_on_exact_membership=True,SDs_in_complete_CSV_not_CIs=True,paper_figures_changed=False,
        files={str(p.relative_to(ROOT)):audit.sha(p) for p in sorted(figures.iterdir()) if p.suffix in ['.pdf','.png']}))
    print('Saved six standalone diagnostic figures (PDF and PNG); original paper figures unchanged.')


if __name__=='__main__':main()
