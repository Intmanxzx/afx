"""Platform operations: client heartbeats, hourly rollups, one-click client update (design 4.7, 6.7).

No per-event detail is kept: heartbeats carry counter deltas that are folded
into one row per client per hour and expired after ROLLUP_DAYS.
"""
from __future__ import annotations
from autofusex.server import db as read_db

import json
import re
import uuid
import urllib.request
import threading

from autofusex.server.auth import Principal
from autofusex.server.issues import IssueError, idempotent
from autofusex.server.store import Store, now_ms

ROLLUP_DAYS = 90
ONLINE_MS = 5 * 60_000
COUNTERS = ("executions", "uploads", "upload_errors", "retests")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
_VERSION = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")
_PYPI_CACHE = {}
_PYPI_LOCK = threading.Lock()
_UPDATE_TIMEOUT_MS = 300_000
PYPI_INDEX_URL = 'https://pypi.tuna.tsinghua.edu.cn/simple'
PYPI_SIMPLE_URL = PYPI_INDEX_URL + '/autofusex/'
_SIMPLE_VERSION = re.compile(r'autofusex-([A-Za-z0-9_.+-]+?)(?=-py\d|\.tar\.gz|\.whl)')


def _version_key(value):
    return tuple((0, int(part)) if part.isdigit() else (1, part.lower())
                 for part in re.findall(r'\d+|[A-Za-z]+', value))


def latest_pypi_version(store, *, refresh=False):
    now = now_ms()
    with _PYPI_LOCK:
        cached = dict(_PYPI_CACHE)
    if not refresh:
        return cached.get('version') if now - cached.get('at', 0) < 300_000 else None
    try:
        # Query the Tsinghua PyPI mirror so the version check and package
        # download use the same source; ts bypasses mirror/CDN caching.
        url = f'{PYPI_SIMPLE_URL}?ts={now}'
        with urllib.request.urlopen(url, timeout=10) as response:
            body = response.read().decode('utf-8', 'replace')
        versions = [value for value in _SIMPLE_VERSION.findall(body) if _VERSION.fullmatch(value)]
        if versions:
            value = max(versions, key=_version_key)
            with _PYPI_LOCK:
                _PYPI_CACHE.update(version=value, at=now)
            return value
    except (OSError, ValueError, KeyError, TypeError, UnicodeError):
        pass
    raise IssueError('unavailable', '查询 PyPI 最新版本失败，请稍后重试', 502)


def _reconcile_update_timeouts(store):
    now = now_ms()
    with store.write() as conn:
        rows = read_db.fetch_all(conn, 'ops._reconcile_update_timeouts.1',
                                 "SELECT client_id, target_afx_version, update_status FROM clients "
                                 "WHERE target_afx_version IS NOT NULL OR update_status IS NOT NULL")
        for row in rows:
            try:
                status = json.loads(row['update_status'] or '{}')
            except (TypeError, ValueError):
                status = {}
            phase = status.get('phase')
            state = status.get('state')
            started = status.get('started_at')
            active = state in {'queued', 'running', 'activating'} or phase in {'stopping', 'upgrading'}
            if not active or not isinstance(started, int) or now - started <= _UPDATE_TIMEOUT_MS:
                continue
            failed_phase = 'stop_timeout' if phase == 'stopping' else 'upgrade_timeout'
            message = '停止超时' if phase == 'stopping' else '升级超时（超过5分钟未完成）'
            version = row['target_afx_version'] or status.get('version') or ''
            conn.execute("UPDATE clients SET update_status=?, target_afx_version=NULL, update_request_id=NULL, target_daemon_state=NULL, daemon_request_id=NULL WHERE client_id=?",
                         (json.dumps({'state': 'failed', 'version': version, 'phase': failed_phase,
                                      'error': message, 'failed_at': now}), row['client_id']))


def retest_activity(client, runtime, now):
    """Separate enabled/leased work from recent execution evidence."""
    if not client['online']:
        return 'offline'
    fresh = [run for run in runtime
             if isinstance(run.get('age'), (int, float))
             and 0 <= run['age'] + max(0, now - (client.get('runtime_at') or 0)) / 1000 <= 180]
    if client.get('busy'):
        if any(run.get('state') == 'running' and run.get('active_cases', 0) > 0 for run in fresh):
            return 'running'
        return 'waiting_receipt' if fresh else 'unknown'
    state = client.get('workload_states', {}).get('retest', {}).get('state')
    return {'running': 'idle', 'stopped': 'stopped', 'stopping': 'stopping',
            'error': 'error'}.get(state, 'unknown')


def is_online(last_heartbeat_at, now):
    return last_heartbeat_at is not None and now - last_heartbeat_at <= ONLINE_MS


def heartbeat(store: Store, principal: Principal, body: dict) -> dict:
    principal.require_write()
    _reconcile_update_timeouts(store)
    machine_id = body.get("machine_id")
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError("invalid", "machine_id is required")
    for key in ("hostname", "npu_arch", "afx_version"):
        value = body.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > 128):
            raise IssueError("invalid", f"{key} must be a short string")
    devices = body.get("devices")
    if devices is not None and (not isinstance(devices, list) or len(devices) > 64 or
            any(not isinstance(d, str) or not re.fullmatch(r"npu:[0-9]+", d) for d in devices) or
            len(set(devices)) != len(devices)):
        raise IssueError("invalid", "devices must be distinct logical npu:index identifiers")
    versions = body.get("backend_versions") or {}
    if not isinstance(versions, dict) or len(versions) > 16 or not all(
            isinstance(k, str) and _NAME.match(k) and (v is None or (isinstance(v, str) and len(v) <= 128))
            for k, v in versions.items()):
        raise IssueError("invalid", "backend_versions must map backend -> version string")
    counters = body.get("counters") or {}
    if not isinstance(counters, dict) or set(counters) - set(COUNTERS) or not all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 10**7 for v in counters.values()):
        raise IssueError("invalid", f"counters must map {', '.join(COUNTERS)} to non-negative integers")
    runtime = body.get("runtime")
    if runtime is not None and (not isinstance(runtime, list) or len(runtime) > 32 or not all(
            isinstance(r, dict) for r in runtime) or len(json.dumps(runtime)) > 128 * 1024):
        raise IssueError("invalid", "runtime must be a list of at most 32 run snapshots (128 KiB)")
    windows = body.get("windows") or []
    if not isinstance(windows, list) or len(windows) > 20 or not all(
            isinstance(w, dict) and isinstance(w.get("window_id"), str) and 1 <= len(w["window_id"]) <= 64
            and isinstance(w.get("rows"), list) for w in windows) or len(json.dumps(windows)) > 512 * 1024:
        raise IssueError("invalid", "windows must list at most 20 {window_id, rows} (512 KiB)")
    pending = body.get("pending_uploads")
    if pending is not None and (isinstance(pending, bool) or not isinstance(pending, int) or pending < 0):
        raise IssueError("invalid", "pending_uploads must be a non-negative integer")
    from autofusex.server.ingest import upsert_client
    now = now_ms()
    with store.write() as conn:
        client_id = upsert_client(conn, principal.user_id, {
            "machine_id": machine_id, "client_home": body.get("client_home"), "hostname": body.get("hostname"), "npu_arch": body.get("npu_arch"),
            "afx_version": body.get("afx_version")})
        if body.get("agent_capability") is not None:
            from autofusex.server.agent_analysis import record_capability
            record_capability(conn, client_id, body["agent_capability"])
        if body.get("gitcode_configured") is not None:
            conn.execute("UPDATE clients SET gitcode_configured=? WHERE client_id=?",
                         (1 if body["gitcode_configured"] else 0, client_id))
        existing_versions_row = read_db.fetch_one(conn, 'ops.heartbeat.versions', 'SELECT backend_versions FROM clients WHERE client_id=?', (client_id,))
        merged_versions = {}
        if existing_versions_row and existing_versions_row['backend_versions']:
            try:
                loaded = json.loads(existing_versions_row['backend_versions'])
                if isinstance(loaded, dict):
                    merged_versions.update(loaded)
            except (TypeError, ValueError):
                pass
        for key, value in versions.items():
            if value is not None:
                merged_versions[key] = value
        conn.execute("UPDATE clients SET backend_versions=COALESCE(?, backend_versions), last_heartbeat_at=?, "
                     "busy=?, pending_uploads=?, deleted_at=NULL WHERE client_id=?",
                     (json.dumps(merged_versions, sort_keys=True) if merged_versions else None, now, int(bool(body.get("busy"))),
                      pending, client_id))
        if "devices" in body:
            conn.execute("UPDATE clients SET devices=? WHERE client_id=?",
                         (json.dumps(devices) if devices is not None else None, client_id))
        if runtime is not None:
            conn.execute("UPDATE clients SET runtime=?, runtime_at=? WHERE client_id=?",
                         (json.dumps(runtime), now, client_id))
        accepted = []
        for window in windows:
            conn.execute("INSERT OR REPLACE INTO efficiency_windows VALUES(?,?,?,?)",
                         (client_id, window["window_id"], now, json.dumps(window["rows"])))
            accepted.append(window["window_id"])
        if accepted:
            # keep the most recent 100 windows per client
            conn.execute("DELETE FROM efficiency_windows WHERE client_id=? AND window_id NOT IN (SELECT window_id "
                         "FROM efficiency_windows WHERE client_id=? ORDER BY received_at DESC LIMIT 100)",
                         (client_id, client_id))
        if any(counters.values()):
            hour = now // 3_600_000
            values = [counters.get(name, 0) for name in COUNTERS]
            conn.execute(
                f"INSERT INTO metric_rollups(client_id, hour, {', '.join(COUNTERS)}) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(client_id, hour) DO UPDATE SET "
                + ", ".join(f"{name}={name}+excluded.{name}" for name in COUNTERS), (client_id, hour, *values))
            if now % 100 == 0:  # occasional cheap expiry
                conn.execute("DELETE FROM metric_rollups WHERE hour<?", (hour - ROLLUP_DAYS * 24,))
        if body.get('update_status') is not None:
            progress = body['update_status']
            if not isinstance(progress, dict) or progress.get('state') not in {'idle','queued','running','activating','succeeded','failed','needs_attention','cancelled'}:
                raise IssueError('invalid', 'invalid update status')
            safe = dict(state=progress['state'], version=str(progress.get('version',''))[:64])
            if progress.get('error'):
                safe['error'] = str(progress['error'])[:500]
            # The server owns stop/upgrade phases and deadlines. Client progress can
            # update the visible state, but must not move an orchestration backwards.
            existing = read_db.fetch_one(conn, 'ops.heartbeat.4', 'SELECT target_afx_version, update_status FROM clients WHERE client_id=?', (client_id,))
            current = json.loads(existing['update_status'] or '{}') if existing and existing['update_status'] else {}
            ignore_progress = False
            if existing and existing['target_afx_version'] and current.get('phase') in {'stopping', 'upgrading'}:
                # Ignore progress left over from the previous operation until the
                # client reports active progress for the requested target version.
                # Otherwise a stale failure (even for the same version) cancels
                # the new upgrade request before the client starts it.
                target_version = str(existing['target_afx_version'])[:64]
                if str(progress.get('version', ''))[:64] != target_version:
                    ignore_progress = True
                elif (progress['state'] in {'failed', 'needs_attention', 'cancelled'}
                      and not current.get('progress_seen')):
                    ignore_progress = True
                else:
                    seen = bool(current.get('progress_seen')) or progress['state'] in {'queued', 'running', 'activating'}
                    safe.update(phase=current.get('phase'), started_at=current.get('started_at'), progress_seen=seen)
                    if progress['state'] in {'failed', 'needs_attention', 'cancelled'}:
                        safe['phase'] = 'failed'
                        conn.execute("UPDATE clients SET target_afx_version=NULL, update_request_id=NULL, target_daemon_state=NULL, daemon_request_id=NULL WHERE client_id=?",
                                     (client_id,))
            else:
                phase = str(progress.get('phase',''))[:32]
                started = progress.get('started_at')
                if phase or started is not None:
                    safe.update(phase=phase, started_at=started)
            if not ignore_progress:
                if safe.get('state') in {'queued', 'running', 'activating'} and not isinstance(safe.get('started_at'), int):
                    safe['started_at'] = now
                conn.execute('UPDATE clients SET update_status=? WHERE client_id=?', (json.dumps(safe), client_id))
        workload_states = body.get('workload_states')
        if workload_states is not None:
            if not isinstance(workload_states, dict) or any(
                    name not in {'fuzz', 'execution', 'retest'} or not isinstance(value, dict)
                    or value.get('state') not in {'running', 'stopped', 'stopping', 'error'}
                    for name, value in workload_states.items()):
                raise IssueError('invalid', 'invalid workload states')
            conn.execute('UPDATE clients SET workload_states=? WHERE client_id=?',
                         (json.dumps(workload_states), client_id))
        controls_row = read_db.fetch_one(conn, 'ops.heartbeat.1', 'SELECT workload_controls FROM clients WHERE client_id=?', (client_id,))
        workload_controls = json.loads(controls_row[0] or '{}')
        for name, value in (workload_states or {}).items():
            pending = workload_controls.get(name)
            if pending and value.get('request_id') == pending['request_id'] and value['state'] == pending['state']:
                del workload_controls[name]
        conn.execute('UPDATE clients SET workload_controls=? WHERE client_id=?', (json.dumps(workload_controls), client_id))
        row = read_db.fetch_one(conn, 'ops.heartbeat.2', "SELECT target_afx_version, afx_version, update_request_id, target_daemon_state, daemon_request_id, daemon_state FROM clients WHERE client_id=?", (client_id,))
        target = row["target_afx_version"]
        progress_row = read_db.fetch_one(conn, 'ops.heartbeat.3', "SELECT update_status FROM clients WHERE client_id=?", (client_id,))
        progress = json.loads(progress_row[0]) if progress_row and progress_row[0] else {}
        if (target is not None and target == row["afx_version"]
                and body.get("update_ack") == row["update_request_id"]):
            conn.execute("UPDATE clients SET target_afx_version=NULL, update_request_id=NULL, update_status=? WHERE client_id=?",
                         (json.dumps({'state': 'idle'}), client_id))
            conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)",
                         (now, principal.user_id, "client.updated", f"client {client_id} -> {target}"))
            target = None
        elif (target is None and row["afx_version"]
              and progress.get('state') in {'failed', 'needs_attention', 'cancelled'}
              and (progress.get('version') == row["afx_version"]
                   or _version_key(row["afx_version"]) > _version_key(progress.get('version') or ''))):
            # The client has reached or moved past the failed target (for example
            # after a manual install); clear the stale failure state.
            conn.execute("UPDATE clients SET update_status=? WHERE client_id=?",
                         (json.dumps({'state': 'idle'}), client_id))
            progress = {'state': 'idle'}
        daemon_target = row["target_daemon_state"]
        daemon_request = row["daemon_request_id"]
        reported_state = body.get("daemon_state")
        if reported_state in {"running", "stopped"}:
            conn.execute("UPDATE clients SET daemon_state=?, daemon_state_at=? WHERE client_id=?",
                         (reported_state, now, client_id))
        if (reported_state in {"running", "stopped"} and ('running' if daemon_target == 'restart' else daemon_target) == reported_state
                and body.get("daemon_request_id") == daemon_request):
            conn.execute("UPDATE clients SET target_daemon_state=NULL, daemon_request_id=NULL WHERE client_id=?", (client_id,))
            conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)",
                         (now, principal.user_id, "client.daemon_state", f"client {client_id} -> {reported_state}"))
            daemon_target = None
            daemon_request = None
    # Release an update only after the daemon has acknowledged a stopped state.
    # The daemon keeps heartbeating while workers drain, so control visibility
    # is retained throughout the transition.
        if target and reported_state == "stopped" and body.get('daemon_request_id') == row['daemon_request_id'] and progress.get('phase') == 'stopping':
            conn.execute("UPDATE clients SET update_status=? WHERE client_id=?",
                         (json.dumps({'state': 'running', 'version': target, 'phase': 'upgrading', 'started_at': now, 'progress_seen': False}), client_id))
            progress = {'state': 'running', 'version': target, 'phase': 'upgrading', 'started_at': now, 'progress_seen': False}
        update_ready = target is not None and progress.get('phase') == 'upgrading'
    with store.connect(readonly=True) as settings_conn:
        scheduling_priorities = {kind: store.settings(settings_conn)['scheduling.priority.' + kind]['value']
                                 for kind in ('verify', 'regress', 'retest', 'fuzz')}
    return {"client_id": client_id, "update_to": target if update_ready else None,
            "update_request_id": row["update_request_id"] if target else None,
            "update_index_url": PYPI_INDEX_URL if update_ready else None,
            "daemon_state": daemon_target,
            "daemon_request_id": daemon_request if daemon_target else None,
            "workload_controls": workload_controls,
            "scheduling_priorities": scheduling_priorities,
            "server_time": now, "windows_accepted": accepted}


def request_update(store: Store, principal: Principal, body: dict):
    principal.require_admin()
    ids, version = body.get("client_ids"), body.get("version")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 200 or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise IssueError("invalid", "client_ids must list 1..200 client ids")
    if "version" in body and version is None:
        def cancel(conn):
            count = 0
            for client_id in ids:
                count += conn.execute("UPDATE clients SET target_afx_version=NULL, update_request_id=NULL, update_status=?, target_daemon_state=NULL, daemon_request_id=NULL WHERE client_id=?",
                                     (json.dumps({'state': 'cancelled'}), client_id)).rowcount
            return {'requested': count, 'cancelled': True}
        return idempotent(store, principal, "client-update", body.pop("request_key", None), body, cancel)
    if version is None:
        version = latest_pypi_version(store)
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise IssueError("unavailable", "最新 autofusex 版本暂不可用", 503)

    def action(conn):
        count = 0
        request_id = str(uuid.uuid4())
        for client_id in ids:
            daemon_request = str(uuid.uuid4())
            count += conn.execute(
                "UPDATE clients SET target_afx_version=?, update_request_id=?, update_status=?, "
                "target_daemon_state='stopped', daemon_request_id=?, workload_controls='{}' WHERE client_id=? AND deleted_at IS NULL",
                (version, request_id, json.dumps({'state': 'queued', 'version': version, 'phase': 'stopping', 'started_at': now_ms(), 'progress_seen': False}), daemon_request, client_id)).rowcount
        conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)",
                     (now_ms(), principal.user_id, "client.update_requested", f"{ids} -> {version}"))
        return {"requested": count, "version": version}
    return idempotent(store, principal, "client-update", body.pop("request_key", None), body, action)


COMPONENT_LABELS = {'af': 'AF', 'torch_npu': 'Torch_npu', 'triton': 'Triton', 'cann_toolkit': 'CANN-Toolkit', 'cann_ops': 'CANN-OPS'}


def request_component_update(store: Store, principal: Principal, client_id: int, body: dict):
    """Record a requested package target (latest/date/pr) for one component on one client."""
    principal.require_admin()
    component = body.get('component')
    mode = body.get('mode', 'date')
    if component not in COMPONENT_LABELS:
        raise IssueError('invalid', 'invalid component')
    if mode not in ('latest', 'date', 'pr'):
        raise IssueError('invalid', 'mode must be latest, date or pr')
    date, pr = body.get('date'), body.get('pr')
    if mode == 'pr' and component != 'af':
        raise IssueError('invalid', 'PR update is only supported for AF')
    if mode == 'date':
        if not isinstance(date, str) or len(date) != 8 or not date.isdigit():
            raise IssueError('invalid', 'date must be YYYYMMDD')
        try:
            import datetime
            datetime.datetime.strptime(date, '%Y%m%d')
        except ValueError:
            raise IssueError('invalid', 'invalid calendar date') from None
        pr = None
    elif mode == 'pr':
        if not isinstance(pr, str) or not (1 <= len(pr.strip()) <= 128):
            raise IssueError('invalid', 'pr is required')
        pr, date = pr.strip(), None
    else:
        date = pr = None
    target = {'request_id': str(uuid.uuid4()), 'component': component, 'mode': mode,
              'date': date, 'pr': pr, 'status': 'pending', 'phase': 'pending', 'progress': None,
              'message': None, 'log_tail': None, 'requested_by': principal.user_id,
              'requested_at': now_ms(), 'started_at': None, 'updated_at': now_ms(), 'finished_at': None}
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'ops.component_update.1',
            'SELECT component_targets FROM clients WHERE client_id=? AND deleted_at IS NULL', (client_id,))
        if row is None:
            raise IssueError('not_found', 'client not found', 404)
        try:
            targets = json.loads(row['component_targets'] or '{}')
        except (TypeError, ValueError):
            targets = {}
        if not isinstance(targets, dict):
            targets = {}
        targets[component] = target
        conn.execute('UPDATE clients SET component_targets=? WHERE client_id=?',
                     (json.dumps(targets, ensure_ascii=False), client_id))
        label = date if mode == 'date' else (f'PR {pr}' if mode == 'pr' else 'latest')
        conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)",
                     (now_ms(), principal.user_id, 'client.component_update_requested',
                      f'client {client_id} {component} -> {label}'))
    return {'client_id': client_id, 'component_targets': targets}



def list_component_updates(store: Store, principal: Principal, *, machine_id: str):
    principal.require_write()
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError('invalid', 'machine_id is required')
    row = read_db.fetch_one(store.reader(), 'ops.component_update.list',
        'SELECT component_targets FROM clients WHERE machine_id=? AND deleted_at IS NULL ORDER BY client_id DESC LIMIT 1',
        (machine_id,))
    if row is None:
        return {'component_targets': {}}
    try:
        targets = json.loads(row['component_targets'] or '{}')
    except (TypeError, ValueError):
        targets = {}
    return {'component_targets': targets if isinstance(targets, dict) else {}}


def update_component_update_status(store: Store, principal: Principal, request_id: str, body: dict):
    principal.require_write()
    machine_id = body.get('machine_id')
    status = body.get('status')
    if not isinstance(machine_id, str) or not 1 <= len(machine_id) <= 128:
        raise IssueError('invalid', 'machine_id is required')
    if status not in {'claimed', 'running', 'verifying', 'success', 'failed', 'cancelled'}:
        raise IssueError('invalid', 'invalid component update status')
    now = now_ms()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'ops.component_update.status.1',
            'SELECT client_id, component_targets FROM clients WHERE machine_id=? AND deleted_at IS NULL ORDER BY client_id DESC LIMIT 1',
            (machine_id,))
        if row is None:
            raise IssueError('not_found', 'client not found', 404)
        try:
            targets = json.loads(row['component_targets'] or '{}')
        except (TypeError, ValueError):
            targets = {}
        if not isinstance(targets, dict):
            targets = {}
        component = next((name for name, target in targets.items()
                          if isinstance(target, dict) and target.get('request_id') == request_id), None)
        if component is None:
            raise IssueError('conflict', 'component update request is no longer current', 409)
        target = dict(targets[component])
        target['status'] = status
        target['updated_at'] = now
        if body.get('phase') is not None:
            target['phase'] = str(body['phase'])[:64]
        elif status != 'claimed':
            target['phase'] = status
        if body.get('message') is not None:
            target['message'] = str(body['message'])[:2000]
        if body.get('log_tail') is not None:
            target['log_tail'] = str(body['log_tail'])[-4000:]
        if body.get('progress') is not None:
            target['progress'] = int(body['progress'])
        if status in {'claimed', 'running', 'verifying'} and not target.get('started_at'):
            target['started_at'] = now
        if status in {'success', 'failed', 'cancelled'}:
            target['finished_at'] = now
        targets[component] = target
        conn.execute('UPDATE clients SET component_targets=? WHERE client_id=?',
                     (json.dumps(targets, ensure_ascii=False), row['client_id']))
        if status in {'success', 'failed', 'cancelled'}:
            label = target.get('date') if target.get('mode') == 'date' else (f"PR {target.get('pr')}" if target.get('mode') == 'pr' else 'latest')
            conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)",
                         (now, principal.user_id, 'client.component_update_' + status,
                          f"client {row['client_id']} {component} -> {label}"))
    return {'client_id': row['client_id'], 'component': component, 'component_target': target}

def request_daemon_state(store: Store, principal: Principal, body: dict):
    """Queue an idempotent daemon lifecycle command for an owned client or any client as admin."""
    client_id, state = body.get("client_id"), body.get("state")
    if not isinstance(client_id, int) or isinstance(client_id, bool) or state not in {"running", "stopped", "restart"}:
        raise IssueError("invalid", "client_id and state are required")
    workload = body.get('workload')
    if workload is not None and (workload not in {'fuzz', 'execution', 'retest'} or state == 'restart'):
        raise IssueError('invalid', 'invalid workload control')
    def action(conn):
        row = read_db.fetch_one(conn, 'ops.action.1', "SELECT user_id, workload_states, workload_controls, target_afx_version FROM clients WHERE client_id=? AND deleted_at IS NULL", (client_id,))
        if row is None: raise IssueError("not_found", "client not found", 404)
        if principal.role != "admin" and row["user_id"] != principal.user_id:
            raise IssueError("forbidden", "client is owned by another user", 403)
        request_id = str(uuid.uuid4())
        if workload:
            if not row['workload_states']:
                raise IssueError('conflict', '客户端需升级后才能独立控制 Fuzz 和复测', 409)
            if row['target_afx_version']:
                raise IssueError('conflict', '客户端正在升级', 409)
            controls = json.loads(row['workload_controls'] or '{}')
            controls[workload] = dict(state=state, request_id=request_id)
            conn.execute('UPDATE clients SET workload_controls=? WHERE client_id=?', (json.dumps(controls), client_id))
            conn.execute('INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)',
                         (now_ms(), principal.user_id, 'client.workload_requested', f'client {client_id} {workload} -> {state}'))
            return dict(client_id=client_id, workload=workload, state=state, request_id=request_id)
        conn.execute("UPDATE clients SET target_daemon_state=?, daemon_request_id=? WHERE client_id=?", (state, request_id, client_id))
        conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)", (now_ms(), principal.user_id, "client.daemon_requested", f"client {client_id} -> {state}"))
        return {"client_id": client_id, "state": state, "request_id": request_id}
    return idempotent(store, principal, "client-daemon", body.pop("request_key", None), body, action)


def delete_client(store: Store, principal: Principal, client_id: int):
    principal.require_admin()
    with store.write() as conn:
        row = read_db.fetch_one(conn, 'ops.delete_client.1', "SELECT client_id, display_name, last_heartbeat_at, npu_arch FROM clients WHERE client_id=? AND deleted_at IS NULL", (client_id,))
        if row is None:
            raise IssueError("not_found", "client not found", 404)
        unknown_chip = not (row[3] or "").strip() or str(row[3]).strip().lower() == "unknown"
        if is_online(row[2], now_ms()) and not unknown_chip:
            raise IssueError("online", "online clients with a known chip cannot be deleted", 409)
        now = now_ms()
        conn.execute("UPDATE clients SET deleted_at=?, runtime=NULL, runtime_at=NULL WHERE client_id=?", (now, client_id))
        conn.execute("INSERT INTO audit_log(at, actor, action, detail) VALUES(?,?,?,?)", (now, principal.user_id, "client.deleted", f"client {client_id} ({row[1]})"))
    return {"client_id": client_id, "deleted": True}


STATS_CACHE_MS = 30_000


def _statistics(store, name, sql, parameters=(), *, one=False, time_window=False, cache_parameters=None):
    """Cache historical aggregates only, never principals or live client state."""
    cache_parameters = tuple(parameters) if cache_parameters is None else cache_parameters
    if time_window:
        cache_parameters = (*cache_parameters[:-1], cache_parameters[-1] // STATS_CACHE_MS)
    key = (name, sql, cache_parameters, one, now_ms() // STATS_CACHE_MS)
    def load():
        fetch = read_db.fetch_one if one else read_db.fetch_all
        return fetch(store.reader(), name, sql, parameters)
    # Callers read SQLite rows without mutating them; response dictionaries are
    # constructed separately on every request.
    return store.ops_stats_cache.get(key, load)


def summary(store: Store, principal: Principal | None = None, scope: str = "all") -> dict:
    """Fleet summary. Throughput is counted from the stored executions (by when they ran, CPU
    baselines excluded) so it matches the overview; heartbeat counters would also count re-uploads
    and backfills in the hour they arrive. Fleet data is public; scope=mine is an
    optional display filter, independent of command permissions."""
    _reconcile_update_timeouts(store)
    conn = store.reader()
    now = now_ms()
    hour = now // 3_600_000
    viewer = principal.user_id if principal is not None and not principal.anonymous else None
    # All viewers may see the fleet; mutation routes still enforce ownership.
    see_all = scope == "all"
    ran = {}
    for row in _statistics(store, 'ops.summary.1', "SELECT client_id, COUNT(*) AS executions, COALESCE(SUM(run_kind<>'fuzz'),0) AS retests FROM executions "
            "WHERE created_at>? AND backend<>'cpu' GROUP BY client_id", (now - 86_400_000,), time_window=True):
        ran[row["client_id"]] = (row["executions"], row["retests"])
    # Uploads are authoritative once an execution row is accepted by the
    # server.  Do not depend on client heartbeat deltas here: managed clients
    # can upload between heartbeats, and older clients did not report them.
    uploaded = {}
    for row in _statistics(store, 'ops.summary.2', "SELECT client_id, COUNT(*) AS uploads FROM executions INDEXED BY executions_ops_received "
            "WHERE received_at>? AND backend<>'cpu' GROUP BY client_id", (now - 86_400_000,), time_window=True):
        uploaded[row["client_id"]] = row["uploads"]
    clients = []
    for row in read_db.fetch_all(conn, 'ops.summary.3', "SELECT client_id, user_id, machine_id, client_home, display_name, hostname, npu_arch, afx_version, backend_versions, "
            "workload_controls, workload_states, target_afx_version, update_status, target_daemon_state, daemon_request_id, daemon_state, daemon_state_at, last_heartbeat_at, last_seen_at, busy, pending_uploads, runtime, runtime_at, devices, component_targets, "
            "execution_environment_key, legacy_environment_key, agent_capability, agent_capability_at, gitcode_configured "
            "FROM clients WHERE deleted_at IS NULL "
            # Keep dashboard rows in registration order as heartbeats and status change.
            "ORDER BY client_id ASC"):
        item = dict(row)
        for key in ('workload_controls', 'workload_states'):
            item[key] = json.loads(item[key] or '{}')
        item["update_status"] = json.loads(item["update_status"]) if item["update_status"] else {"state":"idle"}
        if isinstance(item.get("component_targets"), str):
            try:
                item["component_targets"] = json.loads(item["component_targets"])
            except ValueError:
                item["component_targets"] = {}
        item["component_targets"] = item.get("component_targets") or {}
        item["backend_versions"] = json.loads(item["backend_versions"]) if item["backend_versions"] else {}
        item["agent_capability"] = json.loads(item["agent_capability"]) if item.get("agent_capability") else None
        mine = see_all or (viewer is not None and item["user_id"] == viewer)
        raw_runtime = json.loads(item["runtime"]) if item["runtime"] else []
        item["runtime"] = raw_runtime if mine else []
        item["mine"] = viewer is not None and item["user_id"] == viewer
        item["online"] = is_online(item["last_heartbeat_at"], now)
        from autofusex.server.environment_wait import blocked_count
        item["blocked_tasks"] = blocked_count(conn, item["user_id"], item)
        item.pop("execution_environment_key", None)
        item.pop("legacy_environment_key", None)
        item["retest_activity"] = retest_activity(item, raw_runtime, now)
        totals = _statistics(store, 'ops.summary.8', f"SELECT {', '.join(f'COALESCE(SUM({n}),0) AS {n}' for n in COUNTERS)} FROM metric_rollups "
            "WHERE client_id=? AND hour>?", (item["client_id"], hour - 24), one=True)
        item["last_24h"] = dict(totals)
        item["last_24h"]["executions"], item["last_24h"]["retests"] = ran.get(item["client_id"], (0, 0))
        item["last_24h"]["uploads"] = uploaded.get(item["client_id"], 0)
        raw_devices = item.pop("devices")
        devices = json.loads(raw_devices) if raw_devices is not None else None
        item["devices"] = devices if mine else None
        item["card_count"] = len(devices) if mine and devices is not None else None
        # Runtime snapshots carry the device set selected by the current task.
        # Count the union across running snapshots so a two-card host running a
        # one-card task is shown as 1/2 in the user overview.  `busy` is a
        # worker state, not the task's configured device set, so it must not
        # suppress an otherwise selected card.
        active_devices = set()
        for run in raw_runtime:
            if run.get("state") != "running":
                continue
            for device in run.get("devices") or []:
                if isinstance(run.get("age"), (int, float)) and run["age"] > 180:
                    continue
                if isinstance(device, dict):
                    identity = device.get("uuid") or device.get("logical")
                else:
                    identity = device
                if identity:
                    active_devices.add(str(identity))
        item["npu_used"] = len(active_devices) if mine and devices is not None else None
        item["npu_total"] = len(devices) if mine and devices is not None else None
        clients.append(item)
    users = []
    user_ids = sorted({c["user_id"] for c in clients if see_all or c["user_id"] == viewer})
    for user_id in user_ids:
        owned = [c for c in clients if c["user_id"] == user_id]
        ids = [c["client_id"] for c in owned]
        marks = ",".join("?" for _ in ids)
        recent = _statistics(store, 'ops.summary.9', f"SELECT COUNT(DISTINCT case_id) FROM executions WHERE client_id IN ({marks}) AND created_at>=? AND backend<>'cpu'", [*ids, now - 600_000], one=True, time_window=True)[0] if ids else 0
        latest = _statistics(store, 'ops.summary.10', f"SELECT MAX(created_at) FROM executions WHERE client_id IN ({marks}) AND backend<>'cpu'", ids, one=True)[0] if ids else None
        users.append({"user_id": user_id, "clients": len(owned),
                      "online_clients": sum(c["online"] for c in owned),
                      "card_count": sum(c["card_count"] for c in owned) if all(c["card_count"] is not None for c in owned) else None,
                      "npu_used": sum(c["npu_used"] for c in owned) if all(c["npu_used"] is not None for c in owned) else None,
                      "npu_total": sum(c["npu_total"] for c in owned) if all(c["npu_total"] is not None for c in owned) else None,
                      "executions_24h": sum(c["last_24h"]["executions"] for c in owned),
                      "uploads_24h": sum(c["last_24h"]["uploads"] for c in owned),
                      "executions_10m": recent, "cases_per_minute": round(recent / 10, 2),
                      "last_execution_at": latest})
    buckets = {}
    # Test-dev completions belong to the hour the task actually finished. Their
    # executions rows are keyed by task_id and can retain the timestamp of an
    # earlier retry, so use the task table as the source of truth for them and
    # exclude their execution copies to avoid double counting.
    hourly_sql = (
        "SELECT hour, COUNT(DISTINCT case_key) AS cases, COUNT(*) AS executions, "
        "COALESCE(SUM(retest),0) AS retests FROM ("
        "SELECT finished_at/3600000 AS hour, 'testdev:'||case_id AS case_key, 1 AS retest "
        "FROM testdev_tasks WHERE status='done' AND finished_at>=? "
        "UNION ALL "
        "SELECT created_at/3600000 AS hour, 'case:'||case_id AS case_key, "
        "CASE WHEN run_kind<>'fuzz' THEN 1 ELSE 0 END AS retest "
        "FROM executions WHERE created_at>=? AND backend<>'cpu' AND exec_uuid NOT LIKE 'testdev-%'"
        ") GROUP BY hour"
    )
    for r in _statistics(store, 'ops.summary.4', hourly_sql,
                         ((hour - 47) * 3_600_000, (hour - 47) * 3_600_000)):
        buckets[r["hour"]] = {"hour": r["hour"], "cases": r["cases"], "executions": r["executions"], "retests": r["retests"],
                              "uploads": 0, "upload_errors": 0}
    for r in _statistics(store, 'ops.summary.5', "SELECT hour, SUM(uploads) AS uploads, SUM(upload_errors) AS upload_errors FROM metric_rollups "
                          "WHERE hour>? GROUP BY hour", (hour - 48,)):
        entry = buckets.setdefault(r["hour"], {"hour": r["hour"], "executions": 0, "retests": 0, "uploads": 0, "upload_errors": 0})
        entry["uploads"], entry["upload_errors"] = r["uploads"], r["upload_errors"]
    series = [buckets[h] for h in sorted(buckets)]
    versions = [r[0] for r in read_db.fetch_all(conn, 'ops.summary.6', "SELECT afx_version FROM clients WHERE afx_version IS NOT NULL GROUP BY afx_version")]
    latest = max(versions, key=_version_key) if versions else None
    sizes = {p.name: p.stat().st_size for p in store.dir.glob("*.db") if p.is_file()}
    queue = {r[0]: r[1] for r in read_db.fetch_all(conn, 'ops.summary.7', "SELECT status, COUNT(*) FROM retest_tasks WHERE status IN ('pending','leased') GROUP BY status")}
    return {
        "online_clients": sum(c["online"] for c in clients),
        "executions_24h": sum(c["last_24h"]["executions"] for c in clients),
        "pending_uploads": sum(c["pending_uploads"] or 0 for c in clients if c["online"]),
        "retest_queue": queue, "db_bytes": sizes, "latest_afx_version": latest_pypi_version(store),
        "clients": clients, "users": users, "hourly": series,
    }


def efficiency(store: Store, client_id=None, limit: int = 100) -> dict:
    """24-hour shape totals from execution detail; windows are diagnostic only."""
    conn = store.reader()
    now = now_ms()
    since = now - 86_400_000
    sql = ("SELECT w.client_id, c.user_id, c.display_name, w.window_id, w.received_at, w.payload FROM efficiency_windows w "
           "JOIN clients c ON c.client_id=w.client_id WHERE c.deleted_at IS NULL AND w.received_at>=?")
    args = [since]
    if client_id is not None:
        sql += " AND w.client_id=?"
        args.append(client_id)
    windows = []
    for row in read_db.fetch_all(conn, 'ops.efficiency.1', sql + " ORDER BY w.received_at DESC LIMIT ?", args + [min(limit, 200)]):
        windows.append({"client_id": row["client_id"], "user_id": row["user_id"], "client_name": row["display_name"],
                        "window_id": row["window_id"], "received_at": row["received_at"],
                        "rows": json.loads(row["payload"])})
    where = "c.deleted_at IS NULL AND e.created_at>=? AND e.backend<>'cpu'"
    args = [since]
    if client_id is not None:
        where += " AND e.client_id=?"; args.append(client_id)
    # Aggregate each execution first so dynamic shapes do not multiply execution
    # counts. Runs that fail before producing any shapes remain Case errors.
    rows = _statistics(store, 'ops.efficiency.users', "WITH per_execution AS ("
        "SELECT e.exec_id, e.user_id, e.client_id, e.case_id, e.created_at, e.function_status, "
        "COUNT(s.exec_id) AS completed, "
        "SUM(CASE WHEN s.function_status='pass' AND COALESCE(s.accuracy_status,'skipped')<>'fail' "
        "THEN 1 ELSE 0 END) AS success "
        "FROM executions e JOIN clients c ON c.client_id=e.client_id "
        "LEFT JOIN execution_shapes s ON s.exec_id=e.exec_id "
        f"WHERE {where} GROUP BY e.exec_id) "
        ", per_case AS ("
        "SELECT user_id, case_id, SUM(completed) AS completed, SUM(success) AS success, "
        "MAX(function_status<>'pass') AS has_failure, MIN(created_at) AS first_at, MAX(created_at) AS last_at "
        "FROM per_execution GROUP BY user_id, case_id), user_clients AS ("
        "SELECT user_id, COUNT(DISTINCT client_id) AS clients, COUNT(*) AS executions_24h "
        "FROM per_execution GROUP BY user_id) "
        "SELECT p.user_id, c.executions_24h, c.clients, "
        "SUM(p.completed) AS completed, SUM(p.success) AS success, SUM(p.completed-p.success) AS failed, "
        "SUM(p.completed=0 AND p.has_failure=1) AS case_errors, "
        "MIN(p.first_at) AS first_at, MAX(p.last_at) AS last_at "
        "FROM per_case p JOIN user_clients c USING(user_id) GROUP BY p.user_id", args, cache_parameters=(client_id,))
    users = []
    for row in rows:
        user = dict(row)
        user['seconds'] = max(60.0, (now - row['first_at']) / 1000)
        user['success_per_minute'] = round(row['success'] * 60 / user['seconds'], 2)
        users.append(user)
    return {"windows": windows, "users": users}


def _version_key(version: str):
    return tuple(int(p) if p.isdigit() else -1 for p in re.split(r"[.+-]", version))
