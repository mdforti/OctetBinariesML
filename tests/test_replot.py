"""Replot test: regenerate the result figures from the aggregate results and compare them with the committed ones.

Runs rerun_cuag_d_corrected/code/render_cuag_results.py in a temporary copy of the committed files
(the working tree is not touched) and requires every regenerated PNG to equal the committed PNG
pixel for pixel. PDFs are not compared: their bytes carry creation dates.
Usage: python3 tests/test_replot.py            (from the repository root; needs git)
"""
import io, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = 'leakage_free_ensemble_models/rerun_cuag_d_corrected'


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, check=True).stdout


def committed_tree(dest):
    """Copy the committed files (in the development repository, only those of the public release)."""
    paths = ROOT / 'release' / 'paths_revision.txt'
    selection = [l.strip() for l in paths.read_text().splitlines()
                 if l.strip() and not l.startswith(('#', '!'))] if paths.exists() else []
    files = git('ls-tree', '-r', '--name-only', 'HEAD', '--', *selection).decode().split('\n')
    tarfile.open(fileobj=io.BytesIO(git('archive', 'HEAD', '--', *filter(None, files)))).extractall(dest)


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGBA'))


def main():
    with tempfile.TemporaryDirectory(prefix='replot_') as tmp:
        tmp = Path(tmp)
        committed_tree(tmp)
        expected = {p.relative_to(tmp).as_posix(): p.read_bytes() for p in [q for pattern in ('D?/plots/*.png', 'analysis/plots/*.png') for q in (tmp / CAMPAIGN).glob(pattern)]}
        started = time.time()
        run = subprocess.run([sys.executable, f'{CAMPAIGN}/code/render_cuag_results.py'], cwd=tmp,
                             capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stdout[-2000:], run.stderr[-4000:])
            sys.exit('FAIL: render_cuag_results.py stopped')
        stale = [name for name in expected if (tmp / name).stat().st_mtime < started]
        if stale:
            sys.exit(f'FAIL: {len(stale)} figures were not regenerated: ' + ', '.join(stale))
        differing = [name for name, data in expected.items()
                     if pixels(data).shape != pixels((tmp / name).read_bytes()).shape
                     or (pixels(data) != pixels((tmp / name).read_bytes())).any()]
    if not expected:
        sys.exit('FAIL: no committed PNG found')
    if differing:
        sys.exit(f'FAIL: {len(differing)} of {len(expected)} figures differ: ' + ', '.join(differing))
    print(f'PASS replot: {len(expected)} figures identical pixel for pixel')


if __name__ == '__main__':
    main()
