"""Integrity guard for checkpoint/collection code, separate from frozen learning code."""
import json,os
import common as c

def verify():
    p=c.verify_execution();path=c.ROOT/'code/INFRASTRUCTURE_MANIFEST.json';value=json.loads(path.read_text())
    assert c.sha(path)==os.environ['OCTET_INFRASTRUCTURE_SHA256']
    assert value['learning_manifest_sha256']==c.sha(c.ROOT/'code/EXECUTION_MANIFEST.json')
    for name,digest in value['code_sha256'].items():assert c.sha(c.ROOT/'code'/name)==digest,name
    return p
