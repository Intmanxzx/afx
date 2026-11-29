"""Owner-scoped static import assets. Uploaded Python is never executed here."""
import base64
import hashlib
import json

from autofusex.client.artifacts import atomic
from autofusex.workloads.baize.assets import register


def directory(store, principal):
    principal.require_write()
    owner = hashlib.sha256(principal.user_id.encode()).hexdigest()
    return store.dir / 'baize' / owner


def upload(store, principal, body):
    root = directory(store, principal)
    try:
        raw = base64.b64decode(body['data'], validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError('invalid base64 source') from exc
    record = register(root, body['path'], raw)
    key = hashlib.sha256((record['path'] + ':' + record['source_sha256']).encode()).hexdigest()
    record['import_key'] = key
    atomic(root / 'records' / (key + '.json'), record)
    return record


def listing(store, principal, *, after='', limit=100):
    root = directory(store, principal) / 'records'
    paths = sorted(p for p in root.glob('*.json') if p.stem > after)
    selected = paths[:limit]
    return dict(items=[json.loads(p.read_text()) for p in selected],
                next_cursor=selected[-1].stem if len(paths) > limit else None)
