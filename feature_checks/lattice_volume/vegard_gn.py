"""Gn with scaled A-B cutoff (1.1 x RS nearest-neighbour distance). All 82 compounds, RS and ZB at a common lattice parameter from a Vegard volume per atom:
G : V_atom = (2 pi/3)(rA^3+rB^3)  (sphere volumes of the Slater radii)
Gn: V_atom = 4 (rA^3+rB^3)        (normalised so that rA=rB gives the current (rA+rB)^3)
8-atom cubic cells: a = 2 V_atom^(1/3), same a for RS and ZB (as in the current features)."""
import os, sys, json, numpy as np, pandas as pd
work, outp = sys.argv[1:3]
os.chdir(work); sys.path.insert(0, work)
import HelperFunctions as HF
import ase.io.bopfox3 as _bio
_orig_nm = _bio.get_normed_moments
def _safe_nm(*a, **k):
    try: return _orig_nm(*a, **k)
    except ValueError: return [], []   # normed-moment block overflows the BOPfox print format at compressed cells; not used
_bio.get_normed_moments = _safe_nm
from ase.lattice.compounds import Rocksalt, Zincblende
from mendeleev import element
BIN = '/home/storage/fortimtb/CuadernoTrabajo/bopfox/src/bopfox_noenergy'
ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
def modelfile(c):
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    for n in (za + zb, zb + za):
        if os.path.exists(f'models/fullbond{n}.bx'): return f'models/fullbond{n}.bx'
def run(mf, maker, za, zb, a):
    atoms = HF.make_this_compound(pd.Series({'ZA': za, 'ZB': zb, 'RSlatpar': a}), maker)
    calc = HF.reload_calculator(modelfile=mf, thismodel='JH2021', binary=BIN); calc.set_atoms(atoms); calc.calculate()
    mom = np.array(calc.get_moments(atom_index='all', moment='all'))
    R = np.array(calc.get_anbn(atom_index='all', moment='all')); k = int(mom.shape[1] / 2) + 2
    return np.asarray(R[0][:, :k], float).tolist(), np.asarray(R[1][:, :k], float).tolist()
rad = {}; out = {}
for c in ob.index:
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    for z in (za, zb): rad.setdefault(z, element(z).atomic_radius / 100)
    c3 = rad[za] ** 3 + rad[zb] ** 3; mf = modelfile(c)
    out[c] = {}
    for tag, V in (('Gn', 4 * c3),):
        a = 2 * V ** (1 / 3)
        f = (a / 2) / (rad[za] + rad[zb])
        t = open(mf).read(); i = t.rfind('bond ')
        head, last = t[:i], t[i:]
        import re as _re
        last = _re.sub(r'rcut\s*=\s*([0-9.]+)', lambda m: f'rcut = {float(m.group(1)) * f:.4f}', last)
        mf2 = mf.replace('fullbond', 'gncut_'); open(mf2, 'w').write(head + last)
        mf_use = mf2
        out[c][f'RS_{tag}'] = run(mf_use, Rocksalt, za, zb, a); out[c][f'ZB_{tag}'] = run(mf_use, Zincblende, za, zb, a); out[c]['f'] = f
    print(c, flush=True)
json.dump(out, open(outp, 'w'))
