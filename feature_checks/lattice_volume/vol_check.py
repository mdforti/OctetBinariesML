"""All 82 compounds: recursion coefficients for RS/ZB at the original a = 2(rA+rB) (reproduction),
ZB at a_ZB = (4/sqrt3)(rA+rB) (equal nearest-neighbour distance), and RS/ZB at 0.95a and 1.05a."""
import os, sys, json, numpy as np, pandas as pd
work, data, outp = sys.argv[1:4]
os.chdir(work); sys.path.insert(0, work)
import HelperFunctions as HF
from ase.lattice.compounds import Rocksalt, Zincblende
from mendeleev import element
BIN = '/home/storage/fortimtb/CuadernoTrabajo/bopfox/src/bopfox_noenergy'
ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
ref = {s: pd.read_pickle(os.path.join(data, f'{s}ResultsBondSpecific_wOnsites.pkl')) for s in ('Rocksalts', 'Zincblends')}
def modelfile(c):
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    for n in (za + zb, zb + za):
        if os.path.exists(f'models/fullbond{n}.bx'): return f'models/fullbond{n}.bx'
    raise FileNotFoundError(c)
def run(mf, maker, za, zb, a):
    atoms = HF.make_this_compound(pd.Series({'ZA': za, 'ZB': zb, 'RSlatpar': a}), maker)
    calc = HF.reload_calculator(modelfile=mf, thismodel='JH2021', binary=BIN)
    calc.set_atoms(atoms); calc.calculate()
    mom = np.array(calc.get_moments(atom_index='all', moment='all'))
    R = np.array(calc.get_anbn(atom_index='all', moment='all')); k = int(mom.shape[1] / 2) + 2
    return np.asarray(R[0][:, :k], float).tolist(), np.asarray(R[1][:, :k], float).tolist()
rad = {}
out = {}
for c in ob.index:
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    for z in (za, zb):
        if z not in rad: rad[z] = element(z).atomic_radius / 100
    s = rad[za] + rad[zb]; a = 2 * s; mf = modelfile(c)
    cases = {'RS_orig': (Rocksalt, a), 'ZB_orig': (Zincblende, a), 'ZB_eqNN': (Zincblende, 4 / np.sqrt(3) * s),
             'RS_m5': (Rocksalt, .95 * a), 'ZB_m5': (Zincblende, .95 * a), 'RS_p5': (Rocksalt, 1.05 * a), 'ZB_p5': (Zincblende, 1.05 * a)}
    out[c] = {k: run(mf, m, za, zb, x) for k, (m, x) in cases.items()}
    rep = max(np.nanmax(np.abs(np.array(out[c]['RS_orig'][0]) - np.asarray(ref['Rocksalts'].loc[c, 'an'], float))),
              np.nanmax(np.abs(np.array(out[c]['ZB_orig'][0]) - np.asarray(ref['Zincblends'].loc[c, 'an'], float))))
    print(c, 'reproduce max|d an| %.1e' % rep, flush=True)
json.dump(out, open(outp, 'w'))
