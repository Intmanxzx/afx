"""Fetch authoritative managed configuration at executor startup."""
import copy
import json
from autofusex.client.artifacts import atomic
from autofusex.client.configuration import validate


def current(store):
    path = store.home / 'client.json'
    client = json.loads(path.read_text()) if path.exists() else {}
    if client.get('mode') != 'managed':
        return None
    from autofusex.client.platform_transport import API
    effective = API(client['endpoint'], client['token'], timeout=15).call(
        'GET', '/api/config/me', attempts=1)
    spec = validate(effective['config'])
    atomic(store.home / 'task.json', spec)
    store.put('config_state', dict(revision=effective['revision'], source=effective['source']))
    return spec


def apply(store, spec):
    latest = current(store)
    if latest is None:
        return spec
    result = copy.deepcopy(spec)
    # Task identity, workload, backend and evaluation remain task-owned.
    for key in ('resources', 'devices', 'timeout'):
        result.setdefault('execution', {})[key] = copy.deepcopy(latest['execution'][key])
    return result
