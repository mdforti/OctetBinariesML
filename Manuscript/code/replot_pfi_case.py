"""Redraw the detailed-case PFI figure for another feature level, with RK's plotting code unchanged.

Uses render_rpi_results.py (the 'fixed' branch of its pfi function: notebook cell 7 of
KRR_ensamble_ML_model/feat_imp.ipynb) and the saved all-level PFI table of the corrected Cu/Ag run.
No model is fitted and no permutation is repeated.
Usage: python3 Manuscript/code/replot_pfi_case.py D2 4 OUTDIR     (from the repository root)
"""
import contextlib, importlib.util, io, json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')

REPO = Path(__file__).resolve().parents[2]
CUAG = REPO / 'leakage_free_ensemble_models/rerun_cuag_d_corrected'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/replot_pfi_mpl')
sys.path.insert(0, str(CUAG / 'code'))
spec = importlib.util.spec_from_file_location('rpi_render', REPO / 'leakage_free_ensemble_models/rerun_rpi_corrected/code/render_rpi_results.py')
render = importlib.util.module_from_spec(spec); spec.loader.exec_module(render)
render.BASE = CUAG
plt, pd, np, cm = render.plt, render.pd, render.np, render.cm


def fixed_case(dataset, level, destination):
    destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(CUAG / dataset / 'results' / f'PFI_{dataset}_ALL_LEVELS.csv').query('level==@level').nlargest(15, 'mean_MAE_increase')
    nb = json.loads((REPO / 'KRR_ensamble_ML_model/feat_imp.ipynb').read_text())
    name = f'PFI_{dataset}_Rec{level}'
    shown = frame.copy(); shown['feature'] = shown.feature.map(render.diag.label)
    shown = shown.rename(columns={'mean_MAE_increase': 'importance_mean', 'split_SD': 'importance_std'})
    context = dict(plt=plt, np=np, pd=pd, cm=cm, Normalize=render.Normalize, make_axes_locatable=render.make_axes_locatable, df=shown)
    code = ''.join(nb['cells'][7]['source']).replace('permutation_importance_with_ab6.pdf', name + '.pdf')
    code = code.replace('Performance Loss (MAE)', 'MAE increase (eV/atom)')
    # same axis-limit replacements as render_rpi_results.pfi, taken from its source so they stay identical
    src = (REPO / 'leakage_free_ensemble_models/rerun_rpi_corrected/code/render_rpi_results.py').read_text()
    for line in src.split('\n'):
        s = line.strip()
        if s.startswith('code=code.replace("ax.set_xlim('):
            exec(s, dict(code=code), loc := {}) if False else None
            ns = dict(code=code); exec(s, ns); code = ns['code']
    previous = Path.cwd()
    try:
        os.chdir(destination)
        plt.rcdefaults()
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, 'original PFI notebook cell', 'exec'), context)
        context['fig'].savefig(name + '.png', dpi=120, bbox_inches='tight'); plt.close('all')
    finally:
        os.chdir(previous)
    frame.to_csv(destination / (name + '_PLOTTED.csv'), index=False)
    return destination / (name + '.pdf')


if __name__ == '__main__':
    ds, lv, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    print(fixed_case(ds, lv, out))
