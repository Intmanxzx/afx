"""User task overrides, inheriting the administrator's default when absent."""
from autofusex.server import db as read_db
import json
from autofusex.contracts.configuration import fingerprint
from autofusex.workloads.fuzz.configuration import validate
from autofusex.server.store import now_ms


def default():
    return validate(dict(schema_version=1,kind='fuzz_task',environment='local',workload=dict(mode='generate')))


def profiles():
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import PROFILES
    result = []
    for profile in PROFILES.values():
        category_counts = {}
        candidates = profile.candidates()
        for operator in candidates:
            category_counts[operator.category] = category_counts.get(operator.category, 0) + 1
        item = profile.to_dict()
        item['target_count'] = len(candidates)
        item['category_counts'] = category_counts
        result.append(item)
    return result


def selected_profile(store, principal, *, administrator=False):
    """Return the immutable profile selected for new generated tasks.

    The selection is stored separately from the legacy task document so old
    task settings remain readable for migration/replay, while the UI cannot
    edit generation parameters or profile contents.
    """
    principal.require_write()
    if administrator:
        principal.require_admin()
    return _administrator_profile(store)


def put_profile(store, principal, code):
    principal.require_write()
    principal.require_admin()
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    get_profile(code)
    current = get(store, principal, administrator=True)['config']
    import copy
    spec = copy.deepcopy(current)
    spec.setdefault('workload', {}).setdefault('generation', {})['profile_code'] = code
    return put(store, principal, {'config': spec}, administrator=True)


def _administrator_profile(store, conn=None):
    if conn is not None:
        db = conn
    else:
        db = store.reader()
    if conn is None:
        # Existing installations may not have the task profile table yet.
        with store.write() as writer:
            writer.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
        db = store.reader()
    else:
        db.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
    row = read_db.fetch_one(db, 'task_config.profile.1', "SELECT spec FROM task_profiles WHERE owner='*'")
    if row is None:
        return '001'
    spec = validate(json.loads(row[0]))
    return spec.get('workload', {}).get('generation', {}).get('profile_code', '001')


def _apply_administrator_profile(store, spec, conn=None):
    if spec.get('workload', {}).get('mode') != 'generate':
        return spec
    import copy
    result = copy.deepcopy(spec)
    result.setdefault('workload', {}).setdefault('generation', {})['profile_code'] = _administrator_profile(store, conn)
    return validate(result)


def get(store, principal, *, administrator=False):
    principal.require_write()
    if administrator: principal.require_admin()
    owner='*' if administrator else principal.user_id
    with store.write() as db:
        db.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
        row=read_db.fetch_one(db, 'task_config.get.1', 'SELECT spec FROM task_profiles WHERE owner=?', (owner,))
        source='personal'
        if row is None:
            row=read_db.fetch_one(db, 'task_config.get.2', "SELECT spec FROM task_profiles WHERE owner='*'")
            source='administrator_default'
        spec=validate(json.loads(row[0])) if row else default()
        if not administrator:
            spec = _apply_administrator_profile(store, spec, db)
    return dict(config=spec,revision=fingerprint(spec),source=source)


def put(store, principal, body, *, administrator=False):
    principal.require_write()
    if administrator: principal.require_admin()
    owner='*' if administrator else principal.user_id
    raw=body.get('config')
    if raw is not None and 'cleanup' not in raw:
        raw=dict(raw, cleanup=get(store,principal,administrator=administrator)['config']['cleanup'])
    if raw is not None and 'dump' not in raw.get('execution',{}):
        raw=dict(raw, execution=dict(raw.get('execution',{}), dump=get(store,principal,administrator=administrator)['config']['execution'].get('dump',False)))
    spec=validate(raw) if raw is not None else None
    if spec and (spec['kind']!='fuzz_task' or spec['workload']['mode']!='generate'):
        raise ValueError('task profile must describe generation')
    if spec and not administrator:
        spec = _apply_administrator_profile(store, spec)
    with store.write() as db:
        db.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
        if spec is None:
            db.execute('DELETE FROM task_profiles WHERE owner=?',(owner,))
        else:
            db.execute('INSERT OR REPLACE INTO task_profiles VALUES (?,?,?)',(owner,json.dumps(spec),now_ms()))
    return get(store,principal,administrator=administrator)


def for_client(result, capabilities):
    """Old clients reject unknown task fields; negotiate optional controls."""
    supported = {item.strip() for item in capabilities.split(',')}
    result = dict(result, config=dict(result['config']))
    if 'cleanup-v1' not in supported:
        result['config'].pop('cleanup', None)
    if 'dump-v1' not in supported:
        result['config']['execution'] = dict(result['config']['execution'])
        result['config']['execution'].pop('dump', None)
    result['revision'] = fingerprint(result['config'])
    return result
