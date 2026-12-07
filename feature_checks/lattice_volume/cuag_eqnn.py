"""Cu/Ag halides: ZB at a_ZB=(4/sqrt3)(rA+rB) with the d onsite level corrected (uses fixd_* model files from cuag_check.py)."""
import os, sys, json, numpy as np, pandas as pd
work, outp = sys.argv[1:3]
os.chdir(work); sys.path.insert(0, work)
import HelperFunctions as HF
from ase.lattice.compounds import Zincblende
from mendeleev import element
BIN = '/home/storage/fortimtb/CuadernoTrabajo/bopfox/src/bopfox_noenergy'
ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
out = {}
for c in [c for c in ob.index if c.startswith(('Cu', 'Ag'))]:
    za, zb = ob.loc[c, ['ZA', 'ZB']]
    mf = next(f'models/fixd_{n}.bx' for n in (za + zb, zb + za) if os.path.exists(f'models/fixd_{n}.bx'))
    s = (element(za).atomic_radius + element(zb).atomic_radius) / 100
    atoms = HF.make_this_compound(pd.Series({'ZA': za, 'ZB': zb, 'RSlatpar': 4 / np.sqrt(3) * s}), Zincblende)
    calc = HF.reload_calculator(modelfile=mf, thismodel='JH2021', binary=BIN); calc.set_atoms(atoms); calc.calculate()
    mom = np.array(calc.get_moments(atom_index='all', moment='all'))
    R = np.array(calc.get_anbn(atom_index='all', moment='all')); k = int(mom.shape[1] / 2) + 2
    out[c] = [np.asarray(R[0][:, :k], float).tolist(), np.asarray(R[1][:, :k], float).tolist()]
    print(c, 'done', flush=True)
json.dump(out, open(outp, 'w'))
