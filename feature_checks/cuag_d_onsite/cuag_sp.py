"""Orbital-resolved (s/p/d) recursion coefficients for the eight Cu/Ag halides with the tabulated d onsite level,
for the paired averaged-vs-resolved comparison (SI Sec. VIII).
Same construction as 2025_octetbinaries/OctetBinaries_sp_ResolvedAnbn.py (sp_fullbond models: s and p levels
substituted for every atom), except that for the sd-valent Cu and Ag the second onsite value is the d level.
Writes NEW model files to OUT/models and the per-orbital results to OUT/cuag_sp.json; nothing else is modified.
Run with the BOPfox env: /scratch/AnacondaEnvironments/ml_datasets/bin/python cuag_sp.py OUT"""
import os, re, sys, json
import numpy as np, pandas as pd
GEN = '/home/storage/fortimtb/CuadernoTrabajo/2025_octetbinaries'
OUT = os.path.abspath(sys.argv[1]); os.makedirs(os.path.join(OUT, 'models'), exist_ok=True)
sys.path.insert(0, GEN); os.chdir(GEN)
import OctetBinaries_sp_ResolvedAnbn as G          # reuses run_structure / parse_raw_anbn / reconstruct_avg
from ase.lattice.compounds import Rocksalt, Zincblende
HF = G.HF; Onsites = HF.onsites
SECOND = {'Cu': 'd', 'Ag': 'd'}                    # sd basis: second onsite value is the d level


def make_model(els):
    src = G.find_fullbond(els)
    dst = os.path.join(OUT, 'models', os.path.basename(src).replace('fullbond', 'spd_fullbond'))
    cur, out = None, []
    for ln in open(src):
        m = re.match(r'\s*atom\s*=\s*(\S+)', ln)
        if m:
            cur = m.group(1); out.append(ln); continue
        if cur is not None and re.match(r'\s*onsiteLevels\s*=', ln):
            out.append('onsiteLevels     =  %f %f\n' % (float(Onsites.loc[cur]['s']),
                                                       float(Onsites.loc[cur][SECOND.get(cur, 'p')])))
            cur = None; continue
        out.append(ln)
    open(dst, 'w').writelines(out)
    return dst


ob = pd.read_csv('82OctBin.csv').set_index('Compounds')
comps = [c for c in ob.index if c.startswith(('Cu', 'Ag'))]
Radiuses, _ = HF.get_men_radiuses(np.unique(np.ravel(ob[['ZA', 'ZB']])), 'octets')
keys = ['an', 'bn', 'an_s', 'an_p', 'an_d', 'bn_s', 'bn_p', 'bn_d', 'recon_an', 'recon_bn']
res, gate = {}, []
for name in comps:
    els = [ob.loc[name, 'ZA'], ob.loc[name, 'ZB']]
    a = 2.0 * float(sum(Radiuses[e] for e in els)); model = make_model(els)
    for label, maker in (('Rocksalt', Rocksalt), ('Zincblende', Zincblende)):
        r = G.run_structure(maker(els, latticeconstant=a), model, os.path.join(OUT, 'work', f'{name}_{label}'))
        ok = np.allclose(r['recon_an'], r['an'], atol=1e-4) and np.allclose(r['recon_bn'], r['bn'], atol=1e-4)
        gate.append((name, label, bool(ok)))
        res[f'{name}_{label}'] = {k: np.asarray(r[k], float).tolist() for k in keys}
        res[f'{name}_{label}']['W'] = int(r['W'])
    print(name, flush=True)
json.dump({'results': res, 'gate': gate}, open(os.path.join(OUT, 'cuag_sp.json'), 'w'))
print('recon-average gate:', sum(g[2] for g in gate), '/', len(gate))
