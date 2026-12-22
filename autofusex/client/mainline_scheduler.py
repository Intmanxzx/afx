"""Queue the nightly mainline regression when issue regression is enabled."""
from __future__ import annotations

import json
import socket
import threading
import time


def _due_minutes():
    value = __import__('os').environ.get('AFX_MAINLINE_AT', '23:30')
    try:
        hour, minute = (int(part) for part in value.split(':', 1))
        if 0 <= hour < 24 and 0 <= minute < 60:
            return hour * 60 + minute
    except (TypeError, ValueError):
        pass
    return 23 * 60 + 30


def tick(manager):
    store = manager.store
    path = store.home / 'client.json'
    if not path.exists():
        return
    try:
        client = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if client.get('mode') != 'managed':
        return
    from autofusex.client.workload_control import retest_enabled
    if not retest_enabled(store):
        return
    now = time.localtime()
    if now.tm_hour * 60 + now.tm_min < _due_minutes():
        return
    today = time.strftime('%Y-%m-%d', now)
    if store.get('mainline_scheduled_date') == today or getattr(manager, '_mainline_scheduling', False):
        return
    manager._mainline_scheduling = True

    def schedule():
        try:
            from autofusex.client.platform_transport import API
            api = API(client['endpoint'], client['token'], timeout=15)
            machine_id = store.get('machine_id') or socket.gethostname()
            api.call('POST', '/api/client/mainline/runs', {
                'machine_id': machine_id,
                'label': '主线回归 ' + today,
                'update_packages': True,
            }, attempts=2)
            store.put('mainline_scheduled_date', today)
        except Exception:
            pass
        finally:
            manager._mainline_scheduling = False

    threading.Thread(target=schedule, daemon=True, name='mainline-scheduler').start()
