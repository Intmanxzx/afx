"""Shared execution policy for fuzz and explicit retests."""
from autofusex.contracts.configuration import quantity
from autofusex.execution.scheduling.budgets import Budget
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig


def resolve_resources(home, spec):
    requested = spec['execution'].setdefault('resources', {'policy': 'auto'})
    requested.setdefault('worker_max_tasks', 100)
    if requested.get('policy', 'auto') == 'auto':
        from autofusex.execution.resources import npu_resource_plan
        memory = requested.get('memory_budget')
        count = len(spec['execution']['devices']) if any(b != 'cpu' for b in spec['execution']['backends']) else 0
        requested_memory = int(quantity(memory)) if memory else None
        try:
            planning_budget = Budget(memory_budget_bytes=requested_memory)
        except ValueError as exc:
            # Non-Linux control hosts cannot sample memory, but resource
            # planning remains useful for preparing a task for Linux NPU hosts.
            if 'managed memory sampling requires Linux' not in str(exc):
                raise
            planning_budget = Budget()
            object.__setattr__(planning_budget, 'memory_budget_bytes', requested_memory)
        plan = npu_resource_plan(home, count, planning_budget)
        if plan['budget_limits'].get('memory_budget_bytes'):
            requested['memory_budget'] = str(plan['budget_limits']['memory_budget_bytes']) + 'B'
        requested.update(workers=plan['selected']['cpu_workers'], compile_threads=plan['selected']['compile_threads'])
    else:
        requested.setdefault('workers', 1)
        requested.setdefault('compile_threads', 1)


def budget_for(spec):
    r = spec['execution']['resources']
    return Budget(cpu_workers=r['workers'], compile_threads=r['compile_threads'],
                  worker_max_tasks=r['worker_max_tasks'],
                  memory_budget_bytes=int(quantity(r['memory_budget'])) if r.get('memory_budget') else None)


def evaluation_for(spec):
    p = spec['evaluation']['performance']
    return EvaluationConfig(performance=p['enabled'], warmup_steps=p['warmup_steps'], measured_steps=p['measured_steps'])


def execution_for(spec, backend, budget, batch_id, *, seed=None):
    ex = spec['execution']
    return ExecutionConfig(backend, 'cpu' if backend == 'cpu' else ex['devices'][0], budget.compile_threads,
                           scheduling='staged', static_only=ex['static_only'] or (seed is not None and not seed.dynamic),
                           batch_id=batch_id, save_results=spec.get('results', {}).get('save', True), dump=ex.get('dump', False))


def run_queue(ledger, database, tasks, *, devices, timeout, budget=None, campaign=None, preserve_campaign=False):
    """One execution entry point; workload controls own their separate queues."""
    from autofusex.workloads.fuzz.scheduling.hosting import launch
    return launch(ledger, database, tasks, foreground=True, budget=budget, devices=devices,
                  timeout=quantity(timeout), campaign=campaign, preserve_campaign=preserve_campaign)


def refresh_queue_runtime(ledger, budget, devices, *, persist=True):
    """Caller owns queue and admission locks. Preserve task identity and progress."""
    import json
    from autofusex.execution.scheduling.budgets import write_policy
    from autofusex.execution.scheduling.placement import initialize
    budget.admit(ledger.path.parent)
    def update(ex):
        ex['compile_threads'] = budget.compile_threads
        if ex['device'] != 'cpu':
            if not devices:
                raise ValueError('no available NPU devices')
            if ex['device'] not in devices:
                ex['device'] = devices[0]
        return ex
    with ledger._connection() as db:
        initialize(db)
        for row in db.execute("SELECT id,execution FROM tasks WHERE state='pending'").fetchall():
            ex = update(json.loads(row['execution']))
            db.execute('UPDATE tasks SET execution=? WHERE id=?', (json.dumps(ex), row['id']))
            if ex['device'] != 'cpu':
                db.execute('INSERT OR REPLACE INTO task_devices VALUES (?,?)', (row['id'], json.dumps(devices)))
        if persist and db.execute("SELECT 1 FROM sqlite_master WHERE name='campaign'").fetchone():
            row = db.execute('SELECT payload FROM campaign WHERE id=1').fetchone()
            if row:
                payload = json.loads(row[0])
                payload['configs'] = [update(ex) for ex in payload['configs']]
                payload['devices'] = devices
                db.execute('UPDATE campaign SET payload=? WHERE id=1', (json.dumps(payload),))
    if persist:
        write_policy(ledger, budget)
