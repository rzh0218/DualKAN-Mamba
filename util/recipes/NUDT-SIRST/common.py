"""Dependency-light suite utilities; importing never starts work."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = {'nudt': ['W20B8C']}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    os.replace(temp, path)

def code_hash():
    h=hashlib.sha256()
    for f in sorted(ROOT.rglob('*')):
        if f.is_file() and (f.suffix in ('.py','.json','.yaml','.txt','.sh')) and not any(x in f.relative_to(ROOT).parts for x in ('__pycache__','outputs')):
            h.update(str(f.relative_to(ROOT)).encode()); h.update(f.read_bytes())
    return h.hexdigest()

def verify_splits():
    manifest=json.loads((ROOT/'splits/manifest.json').read_text())
    for ds, record in manifest.items():
        sets=[]
        for split, spec in record['splits'].items():
            f=ROOT/'splits'/ds/(split+'.txt'); ids=f.read_text().split()
            if digest(f)!=spec['sha256'] or len(ids)!=spec['count'] or len(ids)!=len(set(ids)):
                raise ValueError(f'Invalid locked split: {f}')
            sets.append(set(ids))
        if any(sets[i]&sets[j] for i in range(len(sets)) for j in range(i)): raise ValueError('Split overlap')
    return manifest
