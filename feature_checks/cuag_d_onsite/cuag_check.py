"""Recompute BOPfox recursion coefficients for the Cu/Ag compounds: original model files
(must reproduce the stored pickles) and with the d onsite level corrected to the table's d value."""
import os, re, sys, json, numpy as np, pandas as pd
work, data = sys.argv[1], sys.argv[2]
os.chdir(work); sys.path.insert(0, work)
import HelperFunctions as HF
from ase.lattice.compounds import Rocksalt, Zincblende
from mendeleev import element
BIN = '/home/storage/fortimtb/CuadernoTrabajo/bopfox/src/bopfox_noenergy'
ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
comps = [c for c in ob.index if c.startswith(('Cu', 'Ag'))]
ref = {s: pd.read_pickle(os.path.join(data, f'{s}ResultsBondSpecific_wOnsites.pkl')) for s in ('Rocksalts', 'Zincblends')}
def modelfile(c):
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    for n in (za + zb, zb + za):
        if os.path.exists(f'models/fullbond{n}.bx'): return f'models/fullbond{n}.bx'
def corrected(path, metal):
    t = open(path).read()
    d = float(HF.onsites.loc[metal, 'd'])
    pat = re.compile(r'(atom\s*=\s*' + metal + r'\b.*?onsiteLevels\s*=\s*)(\S+)\s+(\S+)', re.S)
    t2, n = pat.subn(lambda m: f'{m.group(1)}{m.group(2)} {d:.6f}', t, count=1); assert n == 1
    out = path.replace('fullbond', 'fixd_'); open(out, 'w').write(t2); return out
def run(mf, atoms):
    calc = HF.reload_calculator(modelfile=mf, thismodel='JH2021', binary=BIN)
    calc.set_atoms(atoms); calc.calculate()
    mom = np.array(calc.get_moments(atom_index='all', moment='all'))
    R = np.array(calc.get_anbn(atom_index='all', moment='all')); k = int(mom.shape[1] / 2) + 2
    return np.asarray(R[0][:, :k], float), np.asarray(R[1][:, :k], float)
out = {}
for c in comps:
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    a = 2 * (element(za).atomic_radius + element(zb).atomic_radius) / 100
    row = pd.Series({'ZA': za, 'ZB': zb, 'RSlatpar': a})
    mf = modelfile(c); metal = za if za in ('Cu', 'Ag') else zb; mfix = corrected(mf, metal)
    for s, maker in (('Rocksalts', Rocksalt), ('Zincblends', Zincblende)):
        atoms = HF.make_this_compound(row, maker)
        an0, bn0 = run(mf, atoms); an1, bn1 = run(mfix, atoms)
        rA = np.asarray(ref[s].loc[c, 'an'], float); rB = np.asarray(ref[s].loc[c, 'bn'], float)
        out[f'{c}_{s}'] = dict(reproduce_an=float(np.nanmax(np.abs(an0 - rA))), reproduce_bn=float(np.nanmax(np.abs(bn0 - rB))),
                               an_orig=an0.tolist(), bn_orig=bn0.tolist(), an_fix=an1.tolist(), bn_fix=bn1.tolist())
        print(c, s, 'reproduce max|d an|=%.1e |d bn|=%.1e' % (out[f'{c}_{s}']['reproduce_an'], out[f'{c}_{s}']['reproduce_bn']), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(work), 'cuag_results.json'), 'w'))
