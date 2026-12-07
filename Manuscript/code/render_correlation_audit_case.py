"""Redraw RK's correlation-audit figures for another detailed case, with his rendering code unchanged.

Reads the complete audit tables (all nine levels of D1 and D2) in
leakage_free_ensemble_models/feature_correlation_audit/analysis and runs code/render_diagnostics.py with only
the case list and the output folder replaced. Nothing in RK's analysis/ or figures/ folders is modified.
Usage: python3 Manuscript/code/render_correlation_audit_case.py D2 4 OUTDIR     (from the repository root)
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
CODE = REPO / 'leakage_free_ensemble_models/feature_correlation_audit/code'
ds, level, outdir = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
outdir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))
src = (CODE / 'render_diagnostics.py').read_text()
for old, new in (("for ds,level in [('D1',4),('D2',6)]:", f"for ds,level in [({ds!r},{level})]:"),
                 ("figures=ROOT/'figures';figures.mkdir(exist_ok=True)", "figures=OUTDIR"),
                 ("pd.DataFrame(plotted).to_csv(out/'PLOTTED_GROUP_PFI.csv'", "pd.DataFrame(plotted).to_csv(OUTDIR/'PLOTTED_GROUP_PFI.csv'"),
                 ("pd.DataFrame(heatmaps).to_csv(out/'HEATMAP_FEATURES.csv'", "pd.DataFrame(heatmaps).to_csv(OUTDIR/'HEATMAP_FEATURES.csv'"),
                 ("audit.dump(out/'FIGURE_PROVENANCE.json'", "audit.dump(OUTDIR/'FIGURE_PROVENANCE.json'")):
    assert src.count(old) == 1, old
    src = src.replace(old, new)
src = src.replace("files={str(p.relative_to(ROOT)):audit.sha(p)", "files={p.name:audit.sha(p)")
ns = {'__name__': 'render_case', '__file__': str(CODE / 'render_diagnostics.py'), 'OUTDIR': outdir}
exec(compile(src, 'render_diagnostics.py (case and output folder replaced)', 'exec'), ns)
ns['main']()
