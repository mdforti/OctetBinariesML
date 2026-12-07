"""Pack the per-split record trees of the finalized packages into HDF5 byte archives.

The per-split folders (one file per split, member and level) are not kept in git or as loose files.
Each group of folders below becomes one HDF5 file holding the exact bytes of every file under
/files/<path relative to the dataset folder>, with sha256 and size attributes (the byte store of
h5store.Level, so `Level(path).read_bytes(rel)` and `h5store.py unpack` work on these files).

    D?/archive/krr_level_XX.h5       models/level_XX, results/level_XX, audits/level_XX
    D?/archive/sisso_level_XX.h5     SISSO/level_XX/{inputs,models,results}
    D?/archive/reference.h5          reference_fixed_three_features/{audits,models,results}/published_squared
    confirmation_seed20261106_common33/D?/archive/level_XX.h5   results/level_XX

Usage (from leakage_free_ensemble_models/):
    python -I storage/pack_tree.py pack     # writes the archives and ARCHIVE_MANIFEST.json, verifies
    python -I storage/pack_tree.py verify   # every loose file present on disk equals its archived bytes
    python -I storage/h5store.py unpack D1/archive/krr_level_03.h5 D1   # restores the loose files
"""
import hashlib, json, sys
from pathlib import Path
import h5py, numpy as np

HERE = Path(__file__).resolve().parent.parent
SCHEMA = 'octet-file-archive/1'


def groups():
    for ds in ('D1', 'D2'):
        root = HERE / ds
        for lv in range(9):
            L = f'level_{lv:02d}'
            yield root, f'archive/krr_level_{lv:02d}.h5', [f'models/{L}', f'results/{L}', f'audits/{L}']
            yield root, f'archive/sisso_level_{lv:02d}.h5', [f'SISSO/{L}/{s}' for s in ('inputs', 'models', 'results')]
        yield root, 'archive/reference.h5', [f'reference_fixed_three_features/{s}/published_squared'
                                             for s in ('audits', 'models', 'results')]
        croot = HERE / 'confirmation_seed20261106_common33' / ds
        for lv in range(9):
            yield croot, f'archive/level_{lv:02d}.h5', [f'results/level_{lv:02d}']


def files_of(root, dirs):
    out = []
    for d in dirs:
        out += sorted(p for p in (root / d).rglob('*') if p.is_file())
    return out


def pack():
    manifest = {}
    for root, name, dirs in groups():
        files = files_of(root, dirs)
        if not files:
            sys.exit(f'{root/name}: no files under {dirs}')
        out = root / name
        out.parent.mkdir(exist_ok=True)
        if out.exists():
            sys.exit(f'{out} exists; refusing to overwrite')
        tmp = out.with_suffix('.h5.part')
        with h5py.File(tmp, 'w') as h:
            h.attrs['schema'] = SCHEMA
            h.attrs['dataset_root'] = str(root.relative_to(HERE))
            h.attrs['folders'] = json.dumps(dirs)
            for p in files:
                data = p.read_bytes()
                arr = np.frombuffer(data, dtype=np.uint8)
                kw = dict(compression='gzip', compression_opts=4) if arr.size else {}
                d = h.create_dataset('files/' + str(p.relative_to(root)), data=arr, **kw)
                d.attrs['sha256'] = hashlib.sha256(data).hexdigest()
                d.attrs['size'] = len(data)
        n = check(tmp, root, files)
        tmp.rename(out)
        manifest[str(out.relative_to(HERE))] = dict(folders=dirs, files=n,
                                                    sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        print(out.relative_to(HERE), n, 'files', flush=True)
    (HERE / 'storage' / 'ARCHIVE_MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')


def check(path, root, files):
    """Every listed file is stored with identical bytes, and nothing else is stored."""
    with h5py.File(path, 'r') as h:
        stored = []
        h['files'].visititems(lambda n, o: stored.append(n) if isinstance(o, h5py.Dataset) else None)
        want = {str(p.relative_to(root)) for p in files}
        if set(stored) != want:
            sys.exit(f'{path}: stored set differs from source ({len(stored)} vs {len(want)})')
        for p in files:
            d = h['files/' + str(p.relative_to(root))]
            b = d[()].tobytes()
            if b != p.read_bytes() or hashlib.sha256(b).hexdigest() != d.attrs['sha256']:
                sys.exit(f'{path}: bytes differ for {p}')
    return len(files)


def verify():
    bad = 0
    for root, name, dirs in groups():
        files = files_of(root, dirs)
        if files:
            check(root / name, root, files)
        with h5py.File(root / name, 'r') as h:
            for rel, d in [(r, h['files/' + r]) for r in _names(h)]:
                if hashlib.sha256(d[()].tobytes()).hexdigest() != d.attrs['sha256']:
                    bad += 1
                    print('sha256 mismatch', root / name, rel)
        print(root.relative_to(HERE) / name, 'ok, loose files present:', len(files), flush=True)
    sys.exit(bad and 1)


def _names(h):
    out = []
    h['files'].visititems(lambda n, o: out.append(n) if isinstance(o, h5py.Dataset) else None)
    return out


if __name__ == '__main__':
    {'pack': pack, 'verify': verify}[sys.argv[1]]()
