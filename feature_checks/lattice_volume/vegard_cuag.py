"""Cu/Ag halides in the Vegard geometries G and Gn (scaled A-B cutoff), with the tabulated d onsite level
(fixd_* model files from cuag_check.py). Same construction as vegard_check.py / vegard_gn.py, so that the
G and Gn feature tables can be rebuilt with the corrected Cu/Ag levels (variants GC and GnC).
Usage: python vegard_cuag.py WORK OUT.json   (WORK = cuag_check.py work dir with models/fixd_*.bx)"""
import os, re, sys, json, numpy as np, pandas as pd
work, outp = sys.argv[1:3]
os.chdir(work); sys.path.insert(0, work)
import HelperFunctions as HF
import ase.io.bopfox3 as _bio
_orig_nm = _bio.get_normed_moments
def _safe_nm(*a, **k):
    try: return _orig_nm(*a, **k)
    except ValueError: return [], []   # normed moments overflow the print format at compressed cells; not used
_bio.get_normed_moments = _safe_nm
from ase.lattice.compounds import Rocksalt, Zincblende
from mendeleev import element
BIN = '/home/storage/fortimtb/CuadernoTrabajo/bopfox/src/bopfox_noenergy'
ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
comps = [c for c in ob.index if c.startswith(('Cu', 'Ag'))]
def fixd(c):
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    return next(f'models/fixd_{n}.bx' for n in (za + zb, zb + za) if os.path.exists(f'models/fixd_{n}.bx'))
def run(mf, maker, za, zb, a):
    atoms = HF.make_this_compound(pd.Series({'ZA': za, 'ZB': zb, 'RSlatpar': a}), maker)
    calc = HF.reload_calculator(modelfile=mf, thismodel='JH2021', binary=BIN); calc.set_atoms(atoms); calc.calculate()
    mom = np.array(calc.get_moments(atom_index='all', moment='all'))
    R = np.array(calc.get_anbn(atom_index='all', moment='all')); k = int(mom.shape[1] / 2) + 2
    return np.asarray(R[0][:, :k], float).tolist(), np.asarray(R[1][:, :k], float).tolist()
out = {}
for c in comps:
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    ra, rb = element(za).atomic_radius / 100, element(zb).atomic_radius / 100
    c3 = ra ** 3 + rb ** 3; mf = fixd(c); out[c] = {}
    a = 2 * (2 * np.pi / 3 * c3) ** (1 / 3)                         # G
    out[c]['RS_G'] = run(mf, Rocksalt, za, zb, a); out[c]['ZB_G'] = run(mf, Zincblende, za, zb, a)
    a = 2 * (4 * c3) ** (1 / 3)                                      # Gn, A-B cutoff scaled as in vegard_gn.py
    f = (a / 2) / (ra + rb)
    t = open(mf).read(); i = t.rfind('bond ')
    last = re.sub(r'rcut\s*=\s*([0-9.]+)', lambda m: f'rcut = {float(m.group(1)) * f:.4f}', t[i:])
    mf2 = mf.replace('fixd_', 'gncutfixd_'); open(mf2, 'w').write(t[:i] + last)
    out[c]['RS_Gn'] = run(mf2, Rocksalt, za, zb, a); out[c]['ZB_Gn'] = run(mf2, Zincblende, za, zb, a); out[c]['f'] = f
    print(c, flush=True)
json.dump(out, open(outp, 'w'))
