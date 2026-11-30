"""Validated manifest for TorchInductor/AscendC cache artifacts."""
import hashlib
import json
from pathlib import Path


def build(root, *, backend, device, fingerprint):
    root = Path(root).resolve()
    files = []
    for path in sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink()):
        data = path.read_bytes()
        files.append({'path': str(path.relative_to(root)), 'bytes': len(data),
                      'sha256': hashlib.sha256(data).hexdigest()})
    return {'version': 1, 'backend': str(backend), 'device': str(device),
            'fingerprint': str(fingerprint), 'root': str(root), 'files': files}


def validate(manifest, root):
    if manifest.get('version') != 1:
        raise ValueError('unsupported cache manifest version')
    root = Path(root).resolve()
    for row in manifest.get('files', []):
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('unsafe cache manifest path')
        path = root / rel
        if not path.is_file() or path.stat().st_size != row['bytes']:
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            return False
    return True


def dump(manifest, path):
    path = Path(path)
    path.write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')))
    return path


def shared_cache(root, *, backend, device, fingerprint):
    """Describe a shared compiler cache without copying its payload.

    The producer and consumer run on the same host and use the same cache
    root. The queue carries this manifest and the consumer verifies that the
    compiled shared objects still exist before rebuilding its lightweight
    callable.
    """
    manifest = build(root, backend=backend, device=device, fingerprint=fingerprint)
    manifest['shared'] = True
    return manifest

