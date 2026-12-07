"""Lossless selection storage; logical hashes retain original checkpoint bytes."""
import gzip
import hashlib
import json
from pathlib import Path


def artifact_bytes(path):
    path=Path(path)
    if path.exists(): return path.read_bytes()
    compressed=path.with_name(path.name+'.gz')
    if compressed.exists(): return gzip.decompress(compressed.read_bytes())
    raise FileNotFoundError(path)


def read_json(path):
    return json.loads(artifact_bytes(path))


def sha256(path):
    return hashlib.sha256(artifact_bytes(path)).hexdigest()


def pack_selection_artifacts(folder):
    """Pack only a new, completed member's selections; verify before unlinking."""
    folder=Path(folder).resolve(); marker=read_json(folder/'fit_complete.json')
    # Never operate on reused model directories outside this campaign.
    if not any(p.name=='d1_nine_fixed_levels_150_20261030' for p in folder.parents):
        raise ValueError('Packing is restricted to the new nine-level campaign')
    records={}
    for name,value in marker['artifact_sha256'].items():
        if not name.endswith('_selection.json'): continue
        source=folder/name; target=folder/(name+'.gz'); data=artifact_bytes(source)
        assert hashlib.sha256(data).hexdigest()==value
        if not target.exists():
            temporary=target.with_name(target.name+'.tmp')
            temporary.write_bytes(gzip.compress(data,compresslevel=6,mtime=0)); temporary.replace(target)
        compressed=target.read_bytes()
        assert gzip.decompress(compressed)==data
        records[name]={'logical_sha256':value,'gzip_sha256':hashlib.sha256(compressed).hexdigest(),
            'original_bytes':len(data),'compressed_bytes':len(compressed)}
        if source.exists(): source.unlink()
    assert len(records)==11
    path=folder/'PACKED_SELECTIONS.json'; temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'lossless':True,'selection_files':records},indent=2)+'\n'); temporary.replace(path)
    return records
