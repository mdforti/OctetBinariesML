"""Download the fitted models from Zenodo, check them and put them where the scripts expect them.

The record, the archives (name, bytes, sha256) and the place of every model file are listed in
MODELS_MANIFEST.json. While the record is a draft, set ZENODO_PREVIEW_LINK to a secret
"Can preview draft" link of the record (never commit it). After publication no link is needed.
Usage: python3 fetch_models.py            (from the repository root)
"""
import hashlib, json, os, shutil, sys, urllib.parse, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / 'downloads'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def url(record, name):
    """File URL of the published record, or of the draft when a preview link is given."""
    base = f'https://zenodo.org/records/{record}/files/{urllib.parse.quote(name)}?download=1'
    link = os.environ.get('ZENODO_PREVIEW_LINK')
    if not link:
        return base
    token = urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get('token')
    if not token:
        sys.exit('ZENODO_PREVIEW_LINK has no token parameter')
    return base + '&preview=1&token=' + urllib.parse.quote(token[0])


def download(record, entry):
    target = DOWNLOADS / entry['name']
    if target.exists() and sha256(target) == entry['sha256']:
        return target
    DOWNLOADS.mkdir(exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    print('downloading', entry['name'], f"({entry['bytes'] / 1e6:.0f} MB)")
    with urllib.request.urlopen(url(record, entry['name'])) as response, open(partial, 'wb') as out:
        shutil.copyfileobj(response, out)
    if sha256(partial) != entry['sha256']:
        sys.exit(f"{entry['name']}: checksum differs from MODELS_MANIFEST.json")
    partial.rename(target)
    return target


def main():
    manifest = json.loads((ROOT / 'MODELS_MANIFEST.json').read_text())
    if not manifest['archives']:
        sys.exit('MODELS_MANIFEST.json lists no archives yet: ' + manifest.get('status', ''))
    for entry in manifest['archives']:
        archive = download(manifest['zenodo_record'], entry)
        with zipfile.ZipFile(archive) as z:
            for member, destination in manifest['targets'].items():
                if member not in z.namelist():
                    continue
                destination = ROOT / destination
                destination.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(destination, 'wb') as out:
                    shutil.copyfileobj(src, out)
    missing = [d for d in manifest['targets'].values() if not (ROOT / d).is_file()]
    if missing:
        sys.exit('not found in the archives: ' + ', '.join(missing))
    print(len(manifest['targets']), 'model files in place')


if __name__ == '__main__':
    main()
