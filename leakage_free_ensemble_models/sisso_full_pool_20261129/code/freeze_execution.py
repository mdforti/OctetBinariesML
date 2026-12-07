"""Freeze execution/units without changing the already frozen scientific protocol."""
from pathlib import Path
import hashlib,json,re

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=json.loads((CODE/'PROTOCOL.json').read_text())
    manifest=dict(scientific_protocol_sha256=p['scientific_protocol_sha256'],
        feature_units_sha256=sha(ROOT/'inputs/FEATURE_UNITS.json'),
        code_sha256={v.name:sha(v) for v in sorted(CODE.iterdir()) if v.suffix in ['.py','.sh']},
        pilot_input_sha256={v.name:sha(v) for v in sorted((ROOT/'pilot_inputs').glob('*.json'))},
        only_scientific_change='Full eligible primary pool instead of KRR-SFS-selected pool')
    path=CODE/'EXECUTION_MANIFEST.json';path.write_text(json.dumps(manifest,indent=2)+'\n')
    digest=sha(path)
    for name in ['pc2_production.sbatch','pc2_collect.sbatch']:
        path=CODE/name;text=path.read_text()
        text,count=re.subn(r'export OCTET_EXECUTION_SHA256=[0-9a-f]+','export OCTET_EXECUTION_SHA256='+digest,text)
        assert count==1
        assert not any(v.startswith('#SBATCH --time=') for v in text.splitlines())
        path.write_text(text)
    print(digest)

if __name__=='__main__':main()
