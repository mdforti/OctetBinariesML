"""Generate the paired orbital-resolution figures and tables from audited fits.

The plotting functions are reused from the repository's original orbital
notebook. This only reads saved results; it never selects features or fits KRR.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import analyze_orbitals as analysis

run = analysis.run
np = analysis.np
pd = analysis.pd
ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / 'analysis'   # corrected Cu/Ag d level run
METRICS = ('MAE', 'RMSE', 'R2', 'MaxAE')


def render(dataset, rows, destination):
    os.environ['MPLCONFIGDIR'] = str(run.OUT / 'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    current = ['train']

    def stats(ds, variant, level, metric):
        order = 0 if level == 'none' else int(level[2:])
        values = rows.loc[(rows.variant == variant) & (rows.level == order)
                          & (rows.partition == current[0]), metric].to_numpy()
        assert len(values) == 150
        return dict(mean=values.mean(), std=values.std(ddof=0))

    namespace = dict(np=np, CANON=['none'] + [f'ab{i}' for i in range(1, 9)],
        MODELS=['AtomF'] + [f'AtomF+Rec{sub}' for sub in '₁₂₃₄₅₆₇₈'], stats=stats,
        CURVES=dict(avg=dict(label='Paired averaged', color='#000080', ls='-', mk='s'),
                    sp=dict(label=r'Paired $s/p$ resolved', color='#ff7f0e', ls='--', mk='o')))
    for node in analysis.plotting_functions().values():
        exec(compile(ast.Module(body=[node], type_ignores=[]),
                     'original_orbital_plot_functions', 'exec'), namespace)

    fig, axes = plt.subplots(4, 2, figsize=(6.8, 7.5), sharex=True)
    labels = ('MAE (eV/atom)', 'RMSE (eV/atom)', r'$R^2$', 'MaxAE (eV/atom)')
    for row, (metric, label) in enumerate(zip(METRICS, labels)):
        for col, partition in enumerate(('train', 'test')):
            current[0] = partition
            ax = axes[row, col]
            namespace['draw_metric'](ax, dataset, metric, label, xlabels=(row == 3))
            ax.yaxis.label.set_size(9)
            ax.tick_params(labelsize=8)
            ax.set_title(f"({chr(97 + 2*row + col)}) {partition.capitalize()}",
                         loc='left', fontsize=9)
            for tick in ax.get_xticklabels():
                tick.set_fontsize(8)
            for spine in ax.spines.values():
                spine.set_linewidth(1.3)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(dataset, fontsize=11, fontweight='bold', y=0.995)
    fig.tight_layout(h_pad=0.7, w_pad=1.1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches='tight')
    plt.close(fig)


def table(dataset, rows, destination):
    lines = [r'\begin{table}[!htbp]\RKaddbegin', r'\centering\footnotesize',
        r'\setlength{\tabcolsep}{3pt}',
        r'\caption{\RKnew{Paired orbital-resolution comparison on ' + dataset
        + r': mean outer-test metrics $\pm$ population SD across all 150 splits. '
        + r'MAE, RMSE and MaxAE are in eV/atom; MaxAE is averaged over the '
        + r'within-split maxima. The last column counts negative-$R^2$ splits. '
        + r'The shared atomic-only control is listed once.}}',
        r'\label{tab:orbital_' + dataset + '}',
        r'\begin{tabular}{llrrrrr}', r'\toprule',
        r'Order & Inputs & MAE & RMSE & $R^2$ & MaxAE & $R^2<0$ \\', r'\midrule']
    for level in range(9):
        for variant in (['avg'] if level == 0 else ['avg', 'sp']):
            selected = rows.loc[(rows.partition == 'test') & (rows.variant == variant)
                                & (rows.level == level)]
            assert len(selected) == 150
            cells = [str(level), 'AtomF' if level == 0 else ('avg' if variant == 'avg' else r'$s/p$')]
            cells += [f'${selected[m].mean():.3f} \\pm {selected[m].std(ddof=0):.3f}$'
                      for m in METRICS]
            cells.append(str(int((selected.R2 < 0).sum())))
            lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\RKaddend\end{table}', '']
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines))


def generate(manuscript):
    protocol = run.read(ROOT / 'code/PROTOCOL.json')
    notebook = run.REPO / 'sp_orbital_study/sp_vs_averaged_results.ipynb'
    notebook_hash = run.core.sha256(notebook)
    expected_keys = set((v, n, part, split) for v in ('avg', 'sp') for n in range(9)
                        for part in ('train', 'test') for split in range(150))
    validated = {}
    # Preflight both datasets before rendering or copying any output.
    for dataset in ('D1', 'D2'):
        folder = ANALYSIS / dataset / 'results'
        audit = run.read(folder / 'FINAL_AUDIT.json')
        assert audit['completed_new_members'] == 48000 and audit['completed_new_ensembles'] == 2400
        assert audit['protocol_sha256'] == protocol['protocol_sha256']
        assert audit['analysis_source_sha256'] == run.core.sha256(ROOT / 'code/analyze_orbitals.py')
        assert audit['plotting_functions_source_sha256'] == notebook_hash
        rows = pd.read_csv(folder / 'PER_SPLIT_METRICS.csv')
        keys = list(rows[['variant', 'level', 'partition', 'split']].itertuples(index=False, name=None))
        assert len(keys) == 5400 and len(set(keys)) == 5400 and set(keys) == expected_keys
        assert np.isfinite(rows[list(METRICS)].to_numpy()).all()
        assert (rows.loc[rows.level == 0, 'new_fit'] == False).all()
        assert (rows.loc[rows.level != 0, 'new_fit'] == True).all()
        validated[dataset] = (audit, rows)
    summary = dict(UTC=run.now(), protocol_sha256=protocol['protocol_sha256'],
                   plotting_functions_source_sha256=notebook_hash,
                   plotting='Original orbital notebook draw_metric/style_axis, publication-size layout.',
                   uncertainty='Population SD across overlapping development splits, not an independent confidence interval.',
                   manuscript_inputs_are_paired=True, main_paper_models_unchanged=True,
                   datasets={}, input_sha256={}, generated_artifacts={})
    for dataset in ('D1', 'D2'):
        folder = ANALYSIS / dataset / 'results'
        audit, rows = validated[dataset]
        metrics = {}
        for metric in METRICS:
            pairs = rows.query('partition == "test"').pivot(
                index=['level', 'split'], columns='variant', values=metric)
            delta = pairs.sp - pairs.avg
            assert (delta.loc[0] == 0).all()
            by_level = delta.groupby(level='level').mean().loc[1:8]
            metrics[metric] = dict(sp_better_levels=int(((by_level > 0) if metric == 'R2'
                                                       else (by_level < 0)).sum()),
                sp_minus_avg_mean_by_level={str(k):float(v) for k,v in by_level.items()},
                paired_difference_SD_by_level={str(k):float(v) for k,v in
                    delta.groupby(level='level').std(ddof=0).loc[1:8].items()})
        summary['datasets'][dataset] = metrics
        for name in ['PER_SPLIT_METRICS.csv', 'ALL_METRICS.csv', 'PAIRED_SP_MINUS_AVG.csv', 'FINAL_AUDIT.json']:
            path = folder / name
            summary['input_sha256'][str(path.relative_to(run.REPO))] = run.core.sha256(path)
        figure = ANALYSIS / dataset / 'plots/orbital_resolution_paper_format.pdf'
        tab = ANALYSIS / dataset / 'tables/orbital_test_metrics.tex'
        render(dataset, rows, figure)
        table(dataset, rows, tab)
        for path in [figure, tab]:
            summary['generated_artifacts'][str(path.relative_to(run.REPO))] = run.core.sha256(path)
        if manuscript is not None:
            number = 20 if dataset == 'D1' else 21
            shutil.copyfile(figure, manuscript / f'RK_figures/Figure__S{number:02d}.pdf')
            shutil.copyfile(tab, manuscript / f'RK_tables/orbital_{dataset}.tex')
    summary['input_sha256'][str(notebook.relative_to(run.REPO))] = notebook_hash
    summary['generator_sha256'] = run.core.sha256(Path(__file__))
    run.write(ANALYSIS / 'ORBITAL_PAPER_RESULTS.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript-dir', type=Path)
    args = parser.parse_args()
    if args.manuscript_dir is not None:
        assert (args.manuscript_dir / 'RK_ASSETS.json').is_file()
    generate(args.manuscript_dir)
