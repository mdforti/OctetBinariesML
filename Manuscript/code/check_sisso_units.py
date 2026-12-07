"""Unit check of every selected SISSO term of the final (common-eV) ensembles (R1.6).
Reads the term-frequency tables and member unit mappings of commit ec64cc8cce (rerun_sisso_ev) and
verifies: add/sub/abs-diff join equal units only; exp/log take dimensionless arguments only.
Usage: python3 Manuscript/code/check_sisso_units.py   (from the repository root)"""
import subprocess,gzip,io,json,ast,csv,collections
R='ec64cc8cce:leakage_free_ensemble_models/rerun_sisso_ev'
def show(p): return subprocess.run(['git','show',f'{R}/{p}'],capture_output=True,check=True).stdout
units={}
for ds in ('D1','D2'):
    for line in gzip.open(io.BytesIO(show(f'{ds}/results/MEMBER_INPUTS.jsonl.gz')),'rt'):
        d=json.loads(line)
        for m in (d.get('mapping') or [x for mm in d.get('members',[]) for x in mm.get('mapping',[])]):
            units.setdefault(m['feature'],set()).add(m['unit'])
U={k:next(iter(s)) for k,s in units.items()}
BASE=sorted(set(U.values())-{'unitless'})
vec=lambda u: tuple(1 if u==b else 0 for b in BASE); Z=vec('unitless')
allops=collections.Counter()
def unit(t,log):
    op=t[0]
    if op=='feature': return vec(U[t[1]])
    allops[op]+=1
    a=[unit(x,log) for x in t[1:]]
    if op in('add','sub','abd','abs_diff'):
        if a[0]!=a[1]: log.append(op+': operands with different units')
        return a[0]
    if op=='mult': return tuple(x+y for x,y in zip(*a))
    if op=='div': return tuple(x-y for x,y in zip(*a))
    if op in('exp','neg_exp','nexp','log'):
        if a[0]!=Z: log.append(op+': argument not dimensionless')
        return Z
    if op=='inv': return tuple(-x for x in a[0])
    if op=='sq': return tuple(2*x for x in a[0])
    if op=='cb': return tuple(3*x for x in a[0])
    if op=='sqrt': return tuple(x/2 for x in a[0])
    if op=='cbrt': return tuple(x/3 for x in a[0])
    if op in('abs','neg'): return a[0]
    raise SystemExit('unknown operator '+op)
def feats(t): return {t[1]} if t[0]=='feature' else set().union(*[feats(x) for x in t[1:]])
def kinds(t):
    f=feats(t); return ('D' if any(x.startswith('Diff') for x in f) else '')+('R' if any(x.startswith('Ratio') for x in f) else '')
def addmix(t):
    if t[0]=='feature': return False
    if t[0] in('add','sub','abd','abs_diff'):
        k=[kinds(x) for x in t[1:]]
        if ('D' in k[0] and 'R' in k[1] and 'D' not in k[1] and 'R' not in k[0]) or ('R' in k[0] and 'D' in k[1] and 'D' not in k[0] and 'R' not in k[1]): return True
    return any(addmix(x) for x in t[1:])
for ds in ('D1','D2'):
    for dim in ('2D','3D'):
        rows=list(csv.DictReader(io.StringIO(show(f'{ds}/results/SISSO_{dim}_TERM_FREQUENCIES.csv').decode())))
        nviol=nmix=nboth=sel=0; why=collections.Counter()
        for r in rows:
            t=ast.literal_eval(r['expression_tree']); log=[]; unit(t,log); sel+=int(r['count'])
            if log: nviol+=1; why.update(log)
            nmix+=addmix(t); nboth+=(kinds(t)=='DR')
        print(f'{ds} {dim}: {len(rows)} distinct terms ({sel} selections) | unit-rule violations: {nviol} {dict(why)} | sum/difference of a Diff-only and a Ratio-only part: {nmix} | terms containing both a Diff and a Ratio: {nboth}')
print('operators seen:',dict(allops))
