"""User task overrides, inheriting the administrator's default when absent."""
from autofusex.server import db as read_db
import json
from functools import lru_cache
from autofusex.contracts.configuration import fingerprint
from autofusex.workloads.fuzz.configuration import validate
from autofusex.server.store import now_ms
from autofusex.contracts.profile import DEFAULT_PRODUCTION_PROFILE_CODE


class ProfileCompatibilityError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.details = details


def default():
    return validate(dict(schema_version=1,kind='fuzz_task',environment='local',workload=dict(mode='generate')))


def profiles():
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import PROFILES
    return [profile_metadata(code) for code in PROFILES]


def profile_metadata(code):
    return _profile_metadata(code)


@lru_cache(maxsize=None)
def _profile_metadata(code):
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    profile = get_profile(code)
    candidates = profile.candidates()
    from importlib.resources import files
    from autofusex.contracts.profile import LEGACY_PROFILE_CODE
    by_category = {}
    for operator in candidates:
        by_category.setdefault(operator.category, {}).setdefault(operator.display_name, []).append(operator.target)
    category_counts = {category: sum(map(len, names.values())) for category, names in by_category.items()}
    item = profile.to_dict()
    item['target_count'] = len(candidates)
    item['category_counts'] = category_counts
    item['configuration'] = json.loads(files('autofusex.workloads.fuzz.nnsmith.v3')
                                       .joinpath('profiles', code + '.json').read_text(encoding='utf-8'))
    # The legacy production profile drives E/F, not this weighted A/B sampler.
    if code != LEGACY_PROFILE_CODE:
        total = sum(profile.category_weights[category] for category in by_category)
        item['category_sampling'] = {
            'total_weight': total,
            'categories': [
                {'category': category, 'weight': weight,
                 'probability': weight / total if names else 0,
                 'display_name_count': len(names), 'target_count': category_counts.get(category, 0),
                 'operators': [{'display_name': name, 'targets': sorted(targets)}
                               for name, targets in sorted(names.items())]}
                for category, weight in sorted(profile.category_weights.items(), key=lambda pair: (-pair[1], pair[0]))
                for names in [by_category.get(category, {})]
            ],
        }
    return item


def selected_profile(store, principal):
    """Return the immutable profile selected for new generated tasks.

    The selection is stored separately from the legacy task document so old
    task settings remain readable for migration/replay, while the UI cannot
    edit generation parameters or profile contents.
    """
    principal.require_write()
    return _administrator_profile(store)


def put_profile(store, principal, code):
    principal.require_write()
    principal.require_admin()
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    profile = get_profile(code)
    if not profile.production_enabled:
        raise ProfileCompatibilityError(
            'profile_not_enabled',
            f'profile {code} is registered but not enabled for production fuzz generation',
            profile_code=code)
    current = get(store, principal, administrator=True)['config']
    import copy
    spec = copy.deepcopy(current)
    spec.setdefault('workload', {}).setdefault('generation', {})['profile_code'] = code
    return put(store, principal, {'config': spec}, administrator=True)


def _administrator_profile(store, conn=None):
    if conn is None:
        # Existing installations may not have the task profile table yet.
        with store.write() as writer:
            writer.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
        db = store.reader()
    else:
        db = conn
        db.execute('CREATE TABLE IF NOT EXISTS task_profiles(owner TEXT PRIMARY KEY,spec TEXT NOT NULL,updated INTEGER NOT NULL)')
    row = read_db.fetch_one(db, 'task_config.profile.1', "SELECT spec FROM task_profiles WHERE owner='*'")
    if row is None:
        return DEFAULT_PRODUCTION_PROFILE_CODE
    spec = validate(json.loads(row[0]))
    code = spec.get('workload', {}).get('generation', {}).get('profile_code', DEFAULT_PRODUCTION_PROFILE_CODE)
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    if not get_profile(code).production_enabled:
        return DEFAULT_PRODUCTION_PROFILE_CODE
    return code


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
    if spec and administrator:
        from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
        code = spec['workload'].get('generation', {}).get('profile_code', DEFAULT_PRODUCTION_PROFILE_CODE)
        profile = get_profile(code)
        if not profile.production_enabled:
            raise ProfileCompatibilityError(
                'profile_not_enabled',
                f'profile {code} is registered but not enabled for production fuzz generation',
                profile_code=code)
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
    supported = {item.strip() for item in capabilities.split(',') if item.strip()}
    client_version = next((item.split('=', 1)[1] for item in supported
                           if item.startswith('client-version=') and '=' in item), None)
    from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
    profile_code = result['config'].get('workload', {}).get('generation', {}).get(
        'profile_code', DEFAULT_PRODUCTION_PROFILE_CODE)
    profile = get_profile(profile_code)
    if profile_code != DEFAULT_PRODUCTION_PROFILE_CODE:
        from autofusex.contracts.profile import AB_STAGED_CAPABILITY
        if 'profile-v1' not in supported or AB_STAGED_CAPABILITY not in supported:
            raise ProfileCompatibilityError(
                'unsupported_profile',
                'client does not support the selected fuzz profile',
                profile_code=profile_code, required_capability=AB_STAGED_CAPABILITY)
        from autofusex.server.seed_compat import meets_minimum_client_version
        if not meets_minimum_client_version(client_version, profile.min_client_version):
            raise ProfileCompatibilityError(
                'client_version_too_old',
                'client version is too old for the selected fuzz profile',
                profile_code=profile_code, required_version=profile.min_client_version)
        if f'profile-{profile_code}={profile.digest}' not in supported:
            raise ProfileCompatibilityError(
                'seed_profile_mismatch', 'client profile digest does not match the selected fuzz profile',
                profile_code=profile_code)
    result = dict(result, config=dict(result['config']))
    if 'profile-v1' not in supported:
        workload = result['config'].get('workload', {})
        generation = workload.get('generation', {})
        if 'profile_code' in generation:
            result['config']['workload'] = dict(workload, generation={
                key: value for key, value in generation.items() if key != 'profile_code'
            })
    if 'cleanup-v1' not in supported:
        result['config'].pop('cleanup', None)
    if 'dump-v1' not in supported:
        result['config']['execution'] = dict(result['config']['execution'])
        result['config']['execution'].pop('dump', None)
    result['revision'] = fingerprint(result['config'])
    return result
