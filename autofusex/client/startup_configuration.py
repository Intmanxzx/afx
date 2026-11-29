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
    # Older platform configurations may omit devices (or return null). Keep
    # the installation's last known device selection in that case so managed
    # retest startup cannot crash before claiming work.
    selected = spec.get('execution', {}).get('devices')
    if selected is None or selected == ['all']:
        previous = json.loads((store.home / 'task.json').read_text()) if (store.home / 'task.json').exists() else {}
        devices = previous.get('execution', {}).get('devices')
        if devices and devices != ['all']:
            spec.setdefault('execution', {})['devices'] = devices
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
