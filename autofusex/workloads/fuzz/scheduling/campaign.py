"""Bounded campaign feeder; no preallocation of an infinite task queue."""
import json
import secrets
import uuid
from datetime import datetime, timezone
from dataclasses import asdict
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.contracts.serialization import canonical_json


from autofusex.contracts.profile import DEFAULT_PRODUCTION_PROFILE_CODE


def initialize(ledger, configs, evaluation, count, devices=None, exclude_ops=None, sampling=None, ops=None, budget=None, shape_mode='mixed', profile_code=DEFAULT_PRODUCTION_PROFILE_CODE):
    """Persist the fully resolved launch config, not just what the operator typed:
    everything `--continue` (and `fuzz status`) need to reconstruct or show this
    exact campaign later, including flags that silently fell back to a default."""
    if shape_mode not in ('static','dynamic','mixed'):
        raise ValueError('invalid shape mode')
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError('campaign count must be nonnegative or unlimited')
    is_ab = profile_code != DEFAULT_PRODUCTION_PROFILE_CODE
    if is_ab and any(c.scheduling != 'staged' for c in configs):
        raise ValueError('A/B production generation requires staged scheduling')
    if is_ab and (ops or exclude_ops):
        raise ValueError('A/B operator scope is defined by the selected profile')
    with ledger._connection() as conn:
        if not configs or len(configs) > conn.execute('SELECT max_active FROM queue_config').fetchone()[0]:
            raise ValueError('campaign backend matrix exceeds task capacity')
        conn.execute('CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY, payload TEXT NOT NULL, remaining INTEGER, stopped INTEGER NOT NULL)')
        from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
        profile = get_profile(profile_code)
        if not profile.production_enabled:
            raise ValueError(f'profile {profile_code} is not enabled for production fuzz generation')
        payload = dict(configs=[asdict(c) for c in configs], evaluation=asdict(evaluation),
                       devices=devices or [], next_device=0, exclude_ops=exclude_ops or [], ops=ops or [],
                       sampling=asdict(SamplingConfig()) if is_ab or sampling is None else sampling,
                       shape_mode=shape_mode, profile_code=profile_code, budget=budget,
                       generation_protocol='aten/ab-staged/1' if is_ab else 'aten/2',
                       started_at=datetime.now(timezone.utc).isoformat())
        if is_ab:
            payload['profile_digest'] = profile.digest
        conn.execute('INSERT OR REPLACE INTO campaign VALUES (1,?,?,0)', (canonical_json(payload), count))


def read(ledger):
    """The saved campaign (resolved configs/devices/sampling/budget), or None if this
    ledger has never run a random continuous campaign. Used by both `fuzz status`
    (so an operator can see what is actually running) and `fuzz run --continue`."""
    with ledger._connection() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='campaign'").fetchone():
            return None
        row = conn.execute('SELECT payload,remaining,stopped FROM campaign WHERE id=1').fetchone()
        if not row:
            return None
        payload = json.loads(row[0])
        payload['remaining'] = row[1]
        payload['stopped'] = bool(row[2])
        return payload


def stop(ledger):
    with ledger._connection() as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='campaign'").fetchone():
            conn.execute('UPDATE campaign SET stopped=1')
        conn.execute("UPDATE tasks SET state=CASE WHEN state='running' THEN 'stop_requested' ELSE 'cancelled' END,reason='user_stop',revision=revision+1 WHERE state IN ('pending','running','interrupted')")


def refill(ledger, target_pending=1):
    with ledger._connection() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='campaign'").fetchone():return False
        row=conn.execute('SELECT payload,remaining,stopped FROM campaign WHERE id=1').fetchone()
        if not row or row[2] or row[1]==0:return False
        if target_pending==1 and conn.execute("SELECT 1 FROM tasks WHERE state IN ('pending','running','stop_requested')").fetchone():return False
        config=json.loads(row[0])
        from autofusex.workloads.fuzz.nnsmith.v3.profiles import get_profile
        profile = get_profile(config.get('profile_code', DEFAULT_PRODUCTION_PROFILE_CODE))
        if not profile.production_enabled:
            conn.execute('UPDATE campaign SET stopped=1 WHERE id=1')
            raise ValueError(f'profile {profile.code} is not enabled for production fuzz generation')
        is_ab = profile.code != DEFAULT_PRODUCTION_PROFILE_CODE
        if config.get('generation_protocol') != ('aten/ab-staged/1' if is_ab else 'aten/2'):
            conn.execute('UPDATE campaign SET stopped=1 WHERE id=1')
            return False
        if is_ab and config.get('profile_digest') != profile.digest:
            raise ValueError('saved A/B campaign profile digest mismatch')
        pending=[json.loads(r[0]) for r in conn.execute("SELECT execution FROM tasks WHERE state='pending'")]
        # Resource-aware refill, still bounded independently of total history.
        # A backlog for one resource must not starve the other class.
        required={c['device']=='cpu' for c in config['configs']}
        covered=all(sum((p['device']=='cpu')==cpu for p in pending)>=target_pending for cpu in required)
        prefetch_limit=target_pending * max(1,len(config['configs'])) * max(1,len(config.get('devices',[])))
        if covered or len(pending)>=prefetch_limit:return False
        entropy=secrets.randbelow(36**9)
        dynamic=not all(c.get('static_only') for c in config['configs']) and bool(entropy & 1)
        if config.get('shape_mode') in ('static','dynamic'):
            dynamic = config['shape_mode']=='dynamic'
        if is_ab:
            from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
            # Compact seeds select the frozen A/B sampling defaults, not E/F knobs.
            seed = str(ABSeed.create(entropy, dynamic=dynamic, profile_code=profile.code))
        else:
            seed = str(SamplingConfig(**config['sampling']).seed(entropy % 2**32, dynamic))
        active = conn.execute("SELECT count(*) FROM tasks WHERE state NOT IN ('completed','cancelled')").fetchone()[0]
        capacity = conn.execute('SELECT max_active FROM queue_config').fetchone()[0]
        if active + len(config['configs']) > capacity:
            return False
        from autofusex.execution.scheduling.placement import initialize as initialize_placement
        initialize_placement(conn)
        identities = []
        for template in config['configs']:
            execution=dict(template,static_only=not dynamic)
            if execution['device']!='cpu' and config.get('devices'):
                execution['device']=config['devices'][config.get('next_device',0)%len(config['devices'])]
            identity = str(uuid.uuid4())
            identities.append(identity)
            if execution['device'] != 'cpu' and config.get('devices'):
                conn.execute('INSERT INTO task_devices VALUES (?,?)', (identity, canonical_json(config['devices'])))
            conn.execute('INSERT INTO tasks(id,seed,execution,evaluation,state,revision,reason) VALUES (?,?,?,?,?,0,?)',
                         (identity,seed,canonical_json(execution),canonical_json(config['evaluation']),'pending',''))
        from autofusex.execution.scheduling.placement import admit
        admit(conn, identities)
        config['next_device']=config.get('next_device',0)+1
        conn.execute('UPDATE campaign SET payload=? WHERE id=1',(canonical_json(config),))
        if row[1] is not None:conn.execute('UPDATE campaign SET remaining=remaining-1 WHERE id=1')
        return True
