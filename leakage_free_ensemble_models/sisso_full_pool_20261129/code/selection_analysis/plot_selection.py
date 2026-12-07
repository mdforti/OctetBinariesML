"""Plot the saved SISSO selection comparison; no models or predictions are fitted."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from feature_labels import label
from selection_records import file_sha

WITH, WITHOUT = '#000080', '#ff7f0e'


def save(fig, folder, name):
    paths = []
    for extension in ['pdf', 'png']:
        path = folder / f'{name}.{extension}'
        fig.savefig(path, dpi=180, bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def plot(root):
    verified = json.loads((root / 'COMPARISON_VERIFIED.json').read_text())
    assert verified['passed'] and verified['matched_model_pairs'] == 108000
    for name, digest in verified['output_sha256'].items():
        assert file_sha(root / name) == digest
    folder = root / 'plots'
    folder.mkdir(exist_ok=True)
    pooled = pd.read_csv(root / 'PRIMARY_NINE_LEVEL_COMPARISON.csv')
    frequency = pd.read_csv(root / 'PRIMARY_FEATURE_FREQUENCIES.csv')
    overlap = pd.read_csv(root / 'OVERLAP_BY_LEVEL.csv')
    all_nine = overlap.groupby(['dataset', 'dimension'], as_index=False).agg(
        paired_models=('members', 'sum'),
        mean_primary_jaccard=('mean_primary_jaccard', 'mean'),
        same_primary_set_fraction=('mean_same_primary_set', 'mean'),
        mean_shared_symbolic_fraction=('mean_symbolic_term_overlap', 'mean'),
        same_symbolic_set_fraction=('mean_same_symbolic_set', 'mean'),
        full_pool_uses_feature_excluded_by_sfs_fraction=('mean_full_pool_uses_feature_excluded_by_sfs', 'mean'))
    assert (all_nine.paired_models == 27000).all()
    all_nine.to_csv(root / 'OVERLAP_ALL_NINE.csv', index=False)
    plt.rcParams.update({'font.size':10, 'axes.labelweight':'bold', 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42})
    outputs = []
    displayed = []
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    for i, dataset in enumerate(['D1', 'D2']):
        for j, dimension in enumerate([2, 3]):
            ax = axes[i, j]
            subset = pooled.query('dataset==@dataset and dimension==@dimension').copy()
            subset['rank'] = subset[['with_sfs_fraction', 'without_sfs_fraction']].max(axis=1)
            shown = subset.sort_values(['rank', 'feature'], ascending=[False, True]).head(15).iloc[::-1]
            positions = np.arange(len(shown))
            ax.barh(positions - .18, 100 * shown.with_sfs_fraction, height=.34, color=WITH, label='With KRR-SFS screen')
            ax.barh(positions + .18, 100 * shown.without_sfs_fraction, height=.34, color=WITHOUT, label='Without SFS: full pool')
            ax.set_yticks(positions, [label(name) for name in shown.feature])
            ax.set_title(f'{dataset}, {dimension}D SISSO', loc='left', fontweight='bold')
            ax.set_xlabel('Selected terms containing the primary feature (%)')
            ax.grid(axis='x', alpha=.2)
            ax.set_axisbelow(True)
            displayed.extend(dict(dataset=dataset, dimension=dimension, feature=row.feature,
                                  with_sfs_fraction=row.with_sfs_fraction, without_sfs_fraction=row.without_sfs_fraction)
                             for row in shown.itertuples())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.005))
    fig.tight_layout(rect=(0, .035, 1, .965), h_pad=3, w_pad=3)
    fig.text(.5, .005, 'All nine levels, 150 splits and 20 members; same primary can occur in several terms. Top 15 by maximum frequency across either workflow.',
             ha='center', fontsize=9)
    outputs += save(fig, folder, 'PRIMARY_SELECTION_COMPARISON')
    pd.DataFrame(displayed).to_csv(folder / 'PRIMARY_BAR_VALUES.csv', index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    curves = [('mean_primary_jaccard', 'Mean primary-set overlap (Jaccard)', '#555555', '-'),
              ('mean_same_primary_set', 'Exactly the same primary set', '#009E73', '--'),
              ('mean_symbolic_term_overlap', 'Shared symbolic terms / dimension', WITH, '-.'),
              ('mean_same_symbolic_set', 'Exactly the same formula set', '#CC79A7', ':')]
    for i, dataset in enumerate(['D1', 'D2']):
        for j, dimension in enumerate([2, 3]):
            ax = axes[i, j]
            subset = overlap.query('dataset==@dataset and dimension==@dimension').sort_values('level')
            assert subset.level.tolist() == list(range(9))
            for field, title, color, style in curves:
                ax.plot(subset.level, 100 * subset[field], label=title, color=color, linestyle=style, marker='o', markersize=4)
            ax.set_title(f'{dataset}, {dimension}D SISSO', loc='left', fontweight='bold')
            ax.set_xticks(range(9), ['AtomF'] + [f'Rec{k}' for k in range(1, 9)], rotation=35)
            ax.set_ylim(-2, 102)
            ax.grid(alpha=.2)
            ax.set_ylabel('Matched-member selection agreement (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, .04, 1, .93), h_pad=3)
    fig.text(.5, .005, 'Each point compares 3,000 member pairs with identical fitting, validation and test compounds. Formula order and commutative operand order are ignored.', ha='center', fontsize=9)
    outputs += save(fig, folder, 'SELECTION_OVERLAP_BY_LEVEL')
    heatmap_values = []
    for dataset in ['D1', 'D2']:
        for dimension in [2, 3]:
            subset = frequency.query('dataset==@dataset and dimension==@dimension').copy()
            rank = subset.groupby('feature')[['with_sfs_term_fraction', 'without_sfs_term_fraction']].max().max(axis=1)
            names = sorted(rank.index, key=lambda name:(-rank[name], name))[:24]
            left = subset.pivot(index='feature', columns='level', values='with_sfs_term_fraction').reindex(index=names, columns=range(9))
            right = subset.pivot(index='feature', columns='level', values='without_sfs_term_fraction').reindex(index=names, columns=range(9))
            delta = right - left
            maximum = max(float(np.nanmax(left.to_numpy())), float(np.nanmax(right.to_numpy())), .01) * 100
            scale = max(float(np.nanmax(abs(delta.to_numpy()))), .01) * 100
            fig, axes = plt.subplots(1, 3, figsize=(17, 10), sharey=True)
            for ax, values, title in [(axes[0],left,'With KRR-SFS screen'),(axes[1],right,'Without SFS: full pool'),(axes[2],delta,'Without − with SFS')]:
                cmap = plt.colormaps['RdBu_r' if ax is axes[2] else 'viridis'].copy()
                cmap.set_bad('#dddddd')
                kwargs = dict(norm=TwoSlopeNorm(vcenter=0, vmin=-scale, vmax=scale)) if ax is axes[2] else dict(vmin=0, vmax=maximum)
                im = ax.imshow(np.ma.masked_invalid(100 * values.to_numpy()), cmap=cmap, aspect='auto', **kwargs)
                ax.set_title(title, fontweight='bold')
                ax.set_xticks(range(9), ['AtomF'] + [f'Rec{k}' for k in range(1, 9)], rotation=40, ha='right')
                ax.set_yticks(range(len(names)), [label(name) for name in names])
                fig.colorbar(im, ax=ax, fraction=.035, pad=.03, label='Percentage points' if ax is axes[2] else 'Selected terms (%)')
            fig.suptitle(f'{dataset}, {dimension}D SISSO: primary-feature selection by level', fontweight='bold')
            fig.tight_layout(rect=(0, .045, 1, .96), w_pad=2.5)
            fig.text(.5, .007, 'Gray: outside that level’s candidate pool. Zero: no selected term used it, including SFS exclusions. Top 24 by maximum frequency in either workflow at any level.', ha='center', fontsize=9)
            outputs += save(fig, folder, f'PRIMARY_SELECTION_HEATMAP_{dataset}_{dimension}D')
            for name in names:
                for level in range(9):
                    heatmap_values.append(dict(dataset=dataset, dimension=dimension, feature=name, level=level,
                                               with_sfs=left.loc[name,level], without_sfs=right.loc[name,level], difference=delta.loc[name,level]))
    pd.DataFrame(heatmap_values).to_csv(folder / 'HEATMAP_VALUES.csv', index=False)
    receipt = dict(passed=True, plot_source_sha256=file_sha(__file__), figures=[str(path.relative_to(root)) for path in outputs],
                   input_sha256=verified['output_sha256'], output_sha256={str(path.relative_to(root)):file_sha(path) for path in outputs},
                   plotted_values={**{str(p.relative_to(root)):file_sha(p) for p in folder.glob('*.csv')},
                                   'OVERLAP_ALL_NINE.csv':file_sha(root / 'OVERLAP_ALL_NINE.csv')},
                   statistics='Unweighted term-selection frequencies and paired structural agreement; not predictive or causal importance',
                   no_model_fits=True, existing_paper_assets_modified=False)
    (root / 'PLOTS_VERIFIED.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['input_sha256','output_sha256','plotted_values']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    plot(args.root)
