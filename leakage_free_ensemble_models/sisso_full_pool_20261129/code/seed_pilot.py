"""Reuse only fresh full-pool pilot fits whose inputs exactly equal production."""
import argparse,json,os
from pathlib import Path
import full_pool_worker as w

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execution-sha',required=True);args=parser.parse_args()
    assert w.sha(ROOT/'code/EXECUTION_MANIFEST.json')==args.execution_sha
    manifest=json.loads((ROOT/'code/EXECUTION_MANIFEST.json').read_text())
    for name,digest in manifest['code_sha256'].items():assert w.sha(ROOT/'code'/name)==digest,name
    w.P,w.DATA=w.load_protocol();w.UNITS=json.loads((ROOT/'inputs/FEATURE_UNITS.json').read_text())
    assert w.sha(ROOT/'inputs/FEATURE_UNITS.json')==manifest['feature_units_sha256']
    report=json.loads((ROOT/'pilot_results/PILOT_PASSED.json').read_text());assert report['passed']
    assert report['protocol_sha256']==w.P['scientific_protocol_sha256']
    seeded=[]
    for item in report['records']:
        if item['scope']!='full_primary_pool':continue
        path=ROOT/'pilot_results'/(item['name']+'.json');assert w.sha(path)==item['result_sha256']
        value=json.loads(path.read_text());task=(value['dataset'],value['level'],value['split'],value['member'])
        inp=w.make_input(*task);w.validate_result(value,inp)
        old=json.loads((ROOT/'pilot_inputs'/(item['name']+'.json')).read_text());assert inp==old
        lock,checkpoint=w.get_store(*task[:3])
        if str(task[3]) in checkpoint['members']:
            assert w.canonical(checkpoint['members'][str(task[3])])==w.canonical(value)
        else:w.save_member(task,value)
        seeded.append(dict(task=task,source_sha256=item['result_sha256']))
    assert len(seeded)==6
    record=dict(passed=True,native_searches_reused=6,source='Fresh full-primary-pool pilot of the identical frozen protocol',
        restricted_controls_reused=False,seeded=seeded,remaining_fresh_native_searches=53994)
    w.atomic_json(ROOT/'plan/PILOT_CHECKPOINTS_SEEDED.json',record);print(json.dumps(record))

if __name__=='__main__':main()
