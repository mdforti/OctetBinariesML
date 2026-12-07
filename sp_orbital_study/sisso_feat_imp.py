"""Feature importance for the 2D SISSO ensembles.

SISSO has no permutation importance stored, but the repo keeps every selected 2D
descriptor expression and how often it was chosen across the ensemble
(sisso_ensemble/2D/Results/descriptor_frequencies.json: 6000 descriptor
selections per dataset x feature-set = 150 splits x 20 members x 2 dimensions).

The natural SISSO importance is therefore the *selection frequency* of each
PRIMARY feature: how often a feature enters a selected descriptor. This mirrors
the "count" (consensus) axis of KRR_ensamble_ML_model/feat_imp.ipynb.

Outputs (all NEW files, written into sp_orbital_study/):
    sisso_feature_frequencies.csv          per dataset x feature-set x feature
    sisso_featimp_consensus_D1_D2.pdf      consensus across the 9 feature sets
    sisso_featimp_ab3_D1_D2.pdf            single feature set, atomic vs recursion
"""
import os
import re
import json
import collections

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

REPO = '/home/users/fortimtb/storage/CuadernoTrabajo/2025_OctetBinariesML'
OUT = os.path.join(REPO, 'sp_orbital_study')
FREQ = json.load(open(os.path.join(REPO, 'sisso_ensemble', '2D', 'Results',
                                   'descriptor_frequencies.json')))

SETS = ['atomic'] + ['ab%d' % i for i in range(1, 9)]
DATASETS = ['D1', 'D2']
DS_LABEL = {'D1': 'D1 — 82 compounds (with outliers)',
            'D2': 'D2 — 78 compounds (outliers removed)'}
C_ATOM, C_REC = '#8a8a8a', '#000080'
fw, fh = plt.rcParams['figure.figsize']

# SISSO operator / function tokens that are NOT features
FUNCS = {'log', 'ln', 'sqrt', 'cbrt', 'exp', 'abs', 'sq', 'cb', 'inv', 'sin', 'cos'}
IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')

# ---- ground-truth feature names, to validate the token parser -----------------
atomic_cols = [c.split(' (')[0] for c in
               pd.read_csv(os.path.join(REPO, 'data', 'all_atomic_features.csv'),
                           index_col=0).columns]
rec_cols = list(pd.read_csv(os.path.join(REPO, 'data',
                                         'Diff_&_ratio_rec_coeff_wo.csv'),
                            index_col=0).columns)
KNOWN = set(atomic_cols) | set(rec_cols)


def feature_tokens(expr):
    """unique primary-feature names appearing in a descriptor expression"""
    return {t for t in IDENT.findall(expr) if t not in FUNCS}


def is_rec(f):
    return f.startswith(('Diff_', 'Ratio_'))


# ---- LaTeX labels (same convention as feat_imp.ipynb) ------------------------
_STAT = {'max': r'\max', 'min': r'\min', 'ave': r'\mathrm{avg}'}


def to_latex(f):
    m = re.match(r'(Diff|Ratio)_RS_ZB_([ab])_(\d+)_(max|min|ave)$', f)
    if m:
        kind, coef, k, stat = m.groups()
        return r'$(%s_{%s})^{%s}_{%s}$' % (coef, k, _STAT[stat],
                                           r'\Delta' if kind == 'Diff' else 'r')
    if f in ('r_pi', 'r_sigma'):
        return r'$r_\%s$' % f[2:]
    m = re.match(r'r_([spd])_([AB])$', f)
    if m:
        return r'$r^{%s}_{%s}$' % m.groups()
    m = re.match(r'E_(HOMO|LUMO)_([AB])$', f)
    if m:
        return r'$E^{\mathrm{%s}}_{%s}$' % m.groups()
    m = re.match(r'Val_elec_([AB])$', f)
    if m:
        return r'$\mathrm{Val\_elec}_{%s}$' % m.group(1)
    m = re.match(r'([A-Za-z]+)_([AB])$', f)
    if m:
        return r'$%s_{%s}$' % m.groups()
    return f.replace('_', r'\_')


# ---- build the frequency table ----------------------------------------------
rows, unknown = [], collections.Counter()
for ds in DATASETS:
    for fs in SETS:
        cnt = FREQ[ds][fs]
        total = sum(cnt.values())
        fc = collections.Counter()
        for expr, n in cnt.items():
            for t in feature_tokens(expr):
                fc[t] += n
                if t not in KNOWN:
                    unknown[t] += n
        for feat, n in fc.items():
            rows.append(dict(dataset=ds, feature_set=fs, feature=feat,
                             count=n, total=total, frac=n / total))
freq = pd.DataFrame(rows)
freq.to_csv(os.path.join(OUT, 'sisso_feature_frequencies.csv'), index=False)
print('unrecognised tokens (should be empty):', dict(unknown))
print('descriptor instances per (dataset, set):',
      freq.groupby(['dataset', 'feature_set']).total.first().unique())


# ---- Fig 1: consensus across the 9 feature sets ------------------------------
def consensus(ds, top=18):
    d = freq[freq.dataset == ds]
    g = (d.groupby('feature')
           .agg(frac_mean=('frac', 'mean'), frac_std=('frac', 'std'),
                n_sets=('feature_set', 'nunique'))
           .fillna({'frac_std': 0}).reset_index()
           .sort_values('frac_mean', ascending=False).head(top).reset_index(drop=True))
    return g


fig, axes = plt.subplots(1, 2, figsize=(2.4 * fw, 1.9 * fh))
cmap = plt.get_cmap('viridis')
for ax, ds in zip(axes, DATASETS):
    g = consensus(ds)
    norm = Normalize(vmin=1, vmax=g['n_sets'].max())
    y = np.arange(len(g))
    ax.barh(y, g['frac_mean'], xerr=g['frac_std'], capsize=3,
            color=[cmap(norm(c)) for c in g['n_sets']], edgecolor='k', linewidth=.5,
            error_kw={'linewidth': 1, 'capthick': 1})
    ax.set_yticks(y)
    ax.set_yticklabels([to_latex(f) for f in g['feature']], fontsize=11)
    for i, f in enumerate(g['feature']):
        ax.plot(-0.012, i, 'o', ms=6, color=(C_REC if is_rec(f) else C_ATOM), clip_on=False)
    ax.set_xlabel('mean selection frequency\n(fraction of selected descriptors)',
                  fontweight='bold', fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.3, ls='--')
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.set_title(DS_LABEL[ds], fontweight='bold', fontsize=11)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.02)
    cb.set_label('# feature sets using it', fontweight='bold', fontsize=9)
axes[0].legend(handles=[Patch(color=C_ATOM, label='atomic'),
                        Patch(color=C_REC, label='recursion')],
               frameon=False, fontsize=9, loc='lower right')
fig.suptitle('2D SISSO ensemble — consensus primary-feature importance '
             '(selection frequency across the 9 feature sets)',
             y=1.01, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'sisso_featimp_consensus_D1_D2.pdf'), bbox_inches='tight', dpi=300)
fig.savefig(os.path.join(OUT, 'sisso_featimp_consensus_D1_D2.png'), bbox_inches='tight', dpi=200)
print('wrote sisso_featimp_consensus_D1_D2.pdf/.png')


# ---- Fig 2: a single feature set (ab3), atomic vs recursion -------------------
FS = 'ab3'
fig, axes = plt.subplots(1, 2, figsize=(2.2 * fw, 1.6 * fh))
for ax, ds in zip(axes, DATASETS):
    d = (freq[(freq.dataset == ds) & (freq.feature_set == FS)]
         .sort_values('frac', ascending=False).head(15).reset_index(drop=True))
    y = np.arange(len(d))
    ax.barh(y, d['frac'], color=[C_REC if is_rec(f) else C_ATOM for f in d['feature']],
            alpha=.9, edgecolor='k', linewidth=.5)
    ax.set_yticks(y)
    ax.set_yticklabels([to_latex(f) for f in d['feature']], fontsize=11)
    ax.set_xlabel('selection frequency (fraction of 6000 descriptors)',
                  fontweight='bold', fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.3, ls='--')
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.set_title('%s — $\\mathit{AtomF}+\\mathit{Rec}_3$' % ds, fontweight='bold', fontsize=11)
axes[0].legend(handles=[Patch(color=C_ATOM, label='atomic'),
                        Patch(color=C_REC, label='recursion')],
               frameon=False, fontsize=9, loc='lower right')
fig.suptitle('2D SISSO ensemble — primary-feature selection frequency, $\\mathit{Rec}_3$ model',
             y=1.02, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'sisso_featimp_ab3_D1_D2.pdf'), bbox_inches='tight', dpi=300)
fig.savefig(os.path.join(OUT, 'sisso_featimp_ab3_D1_D2.png'), bbox_inches='tight', dpi=200)
print('wrote sisso_featimp_ab3_D1_D2.pdf/.png')
