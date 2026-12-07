"""Export the shared-SFS experiment's saved errors without fitting any model."""
from pathlib import Path
import argparse
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/octet_shared_sfs_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(output):
    output = Path(output)
    table = pd.read_csv(output / 'per_split_metrics.csv')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout='constrained')
    for ax, metric, label in zip(axes.flat, ['MAE', 'RMSE', 'R2', 'MaxAE'],
                                 ['MAE (eV)', 'RMSE (eV)', 'R²', 'Maximum individual error (eV)']):
        for method, color, style, title in [
            ('shared_training_only_SFS', '#215C95', '-o', 'SFS within outer training'),
            ('historical_global_features_REFERENCE', '#777777', '--s', 'Historical features: leaked reference'),
        ]:
            values = table.loc[table.method == method].sort_values('split')
            ax.plot(values.split, values[metric], style, color=color, label=title, markersize=5)
        ax.axvspan(-.35, .35, color='#EDE4D8', alpha=.5)
        ax.set(xlabel='Outer split (0 = familiar diagnostic)', ylabel=label, xticks=range(6))
        ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    fig.suptitle('D1 · fixed AtomF + Rec4 · shared SFS CV10 · original 20-KRR ensemble\n'
                 'Each split: 73 training / 9 test compounds; five additional overlapping resampling checks', fontsize=12)
    fig.savefig(output / 'split_comparison.pdf')
    fig.savefig(output / 'split_comparison.png', dpi=160)
    plt.close(fig)
    familiar = pd.read_csv(output / 'split_000/assessment.csv', index_col=0)
    reference = pd.read_csv(output / 'split_000/historical_feature_reference/predictions.csv', index_col=0)
    errors = pd.DataFrame({'Training-only shared SFS': familiar.residual_eV,
                          'Historical features: leaked reference': reference.prediction_eV - reference.reference_eV})
    order = familiar.absolute_error_eV.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9.5, 5), layout='constrained')
    positions = np.arange(len(order))
    for offset, column, color in [(-.18, errors.columns[0], '#215C95'), (.18, errors.columns[1], '#888888')]:
        ax.barh(positions + offset, errors.loc[order, column], height=.34, label=column, color=color)
    ax.set(yticks=positions, yticklabels=order, xlabel='Prediction − reference (eV)',
           title='Familiar split 0: individual errors (diagnostic comparison)')
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=.8)
    ax.grid(axis='x', alpha=.2)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(output / 'familiar_split_errors.pdf')
    fig.savefig(output / 'familiar_split_errors.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    plot_results(parser.parse_args().run)
