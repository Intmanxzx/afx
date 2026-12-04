"""Bounded common Case -> Stage DAG coordinator. No Torch in supervisor.

Single generated Case fans out to CPU reference and backend sessions. All
shapes of a session stay in one worker. Compare and record are CPU stages after
safe host output publication. Failed stages do not synthesize Shape results.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
import shutil
from pathlib import Path
import tempfile
import time
import uuid

from autofusex.workloads.fuzz.scheduling.stages import Case, StageTask, BackendSession, Kind, Requirements
from autofusex.workloads.fuzz.scheduling.pool import Pool, discover
from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
from autofusex.contracts.serialization import fingerprint
from autofusex.execution.storage.lifecycle import stamp


def drain(ledger, database, *, timeout=120, _owned_fd=None, _ready=None, keep_alive=None, admission_lock=None, runtime=None, home=None):
    from autofusex.workloads.fuzz.scheduling.supervisor import _bind_results, _reconcile, _tasks, _validate_task
    from autofusex.execution.scheduling.ownership import own_queue
    from autofusex.execution.scheduling.budgets import read_policy, Budget, group_rss, scratch_size
    from autofusex.execution.scheduling.placement import candidates
    from autofusex.workloads.fuzz.scheduling.campaign import refill
    database = Path(database).resolve()
    home = Path(home or os.environ.get('AFX_TASK_HOME') or ledger.path.parent.parent)
    budget = read_policy(ledger) or Budget()
    ownership = own_queue(ledger) if _owned_fd is None else nullcontext(_owned_fd)
    with ownership as fd, tempfile.TemporaryDirectory(prefix='.stage-window-',dir=ledger.path.parent) as scratch:
        if runtime is not None:
            from autofusex.execution.task_policy import refresh_queue_runtime
            from autofusex.contracts.configuration import quantity
            with admission_lock if admission_lock is not None else nullcontext():
                budget = runtime['budget']
                refresh_queue_runtime(ledger, budget, runtime['devices'])
            timeout = quantity(runtime['timeout'])
        _bind_results(ledger,database)
        summary = dict(completed=0,failed=0,cancelled=0,record_failed=0,skipped=0)
        names = set(runtime['devices']) if runtime is not None else set()
        exclude_ops = []
        ops = []
        for task in _tasks(ledger):
            if task['state']=='pending':
                _validate_task(task)
                names.update(d for d in candidates(ledger,task) if d!='cpu')
        with ledger._connection() as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='campaign'").fetchone():
                row=conn.execute('SELECT payload FROM campaign WHERE id=1').fetchone()
                if row:
                    policy=json.loads(row[0]);names.update(policy.get('devices',[]))
                    exclude_ops=[] if policy.get('ops') else policy.get('exclude_ops',[])
                    ops=policy.get('ops',[])
        if os.environ.get('AFX_TASK_HOME'):
            from autofusex.workloads.fuzz.scheduling.shared_pool import connect
            pool = connect(os.environ['AFX_TASK_HOME'], budget, sorted(names), fd)
            budget = pool.budget
        else:
            pool = Pool(budget,scratch,fd,discover(sorted(names)), debug_home=home)
        summary.update(_reconcile(ledger,database))
        if budget.device_budget_bytes:
            for device in pool.devices: device.capacity=min(device.capacity,budget.device_budget_bytes)
        cases, sessions, stages = {}, {}, {}
        window_id = str(uuid.uuid4())
        window_start = stamp()
        completed_attempts = []
        window_summary = dict(summary)
        from autofusex.execution.runtime import Reporter
        reporter=Reporter(home,pool.devices)
        finalizer = ThreadPoolExecutor(max_workers=1,thread_name_prefix="stage-facts")
        finalized = {}
        if _ready: _ready()

        def task_priorities():
            values = ledger.priorities()
            if os.environ.get('AFX_TASK_HOME'):
                from autofusex.contracts.priorities import configured
                configured_values = configured(os.environ['AFX_TASK_HOME'])
                classes = ledger.classes()
                return {identity: configured_values[classes.get(identity, 'retest' if value else 'fuzz')]
                        for identity, value in values.items()}
            return values

        def stage(kind,case,dependencies=(),session=None):
            devices = tuple(candidates(ledger,session.task)) if session and kind==Kind.COMBINED and json.loads(session.task['execution'])['device']!='cpu' else ()
            req=Requirements(cpu_tokens=budget.compile_threads if kind in {Kind.COMBINED,Kind.REFERENCE} else 1,
                memory_bytes=min(pool.memory_capacity//budget.cpu_workers,512*1024**2),
                cache_bytes=min(pool.cache_capacity//budget.cpu_workers,128*1024**2),devices=devices,
                device_bytes=256*1024**2 if devices else 0)
            value=StageTask(kind,case.identity,tuple(d.identity for d in dependencies),session.identity if session else None,
                            session.task['attempt_id'] if session else None,req)
            stages[value.identity]=value;case.stages[value.identity]=value
            return value

        def failure(task, kind, error, bundle=None):
            from autofusex.execution.failure_details import excerpt
            execution=json.loads(task['execution'])
            execution['diagnostics']=json.dumps({'version':1,'error':excerpt(RuntimeError(str(error))),'shapes':{}})
            if bundle: execution['case_spec']=bundle['spec']
            return {'seed':task['seed'],'workload_id':bundle['workload_id'] if bundle else fingerprint({'generation_failed':task['seed']}),
                'oracle_id':'torch-eager-cpu/1' if bundle else 'generation-failed/1','backend':execution['backend'],
                'execution':execution,'evaluation':json.loads(task['evaluation']),'status':'error',
                'error_stage':kind if bundle else 'generation','error_summary':str(error)[-500:],'shape_results':[]}

        def make_record(case,session,result,dependencies):
            result['execution']['round_id'] = case.identity
            result['execution']['expected_backends'] = json.dumps(sorted({json.loads(t['execution'])['backend'] for t in case.tasks}))
            from autofusex.workloads.fuzz.scheduling.debug import case_root, backend_root
            debug = case_root(home, case.tasks, case.seed)
            if debug is not None and json.loads(session.task['execution']).get('dump'):
                result['execution']['dump_path'] = str(backend_root(debug, session.task))
                atomic_path = backend_root(debug, session.task) / 'result.json'
                atomic_path.parent.mkdir(parents=True, exist_ok=True)
                from autofusex.client.artifacts import atomic
                atomic(atomic_path, dict(task_id=session.task['id'], attempt_id=session.task['attempt_id'], result=result))
            s=stage(Kind.RECORD,case,dependencies,session)
            s.output={'result':result}
            s.facts['retry_index']=max(0,int(session.task.get('try_count',1))-1)
            return s

        def has_record(case, session_id):
            return any(x.kind == Kind.RECORD and x.session_id == session_id
                       for x in case.stages.values())

        def skip_case(case, reason):
            """Drop an un-evaluable case without creating an attempt row."""
            if case.skip_reason is None:
                case.skip_reason = str(reason)[:500]
            for other in list(case.stages.values()):
                other.facts.setdefault('skip_reason', case.skip_reason)
                if other.state in {'ready', 'waiting_dependencies'}:
                    other.state = 'cancelled'

        def interrupt_case(case, reason):
            # A broken worker/environment is not evidence of an invalid input.
            skip_case(case, reason)
            for task in case.tasks:
                if not task.get('done'):
                    ledger.interrupt(task['id'], task['claim'], reason)
                    task['done'] = True
                    summary['interrupted'] += 1
            case.skip_finalized = True

        def finalize_case_skip(case):
            if case.skip_reason is None or case.skip_finalized:
                return
            if any(x.state == 'running' for x in case.stages.values()):
                return
            for task in case.tasks:
                if task.get('done'):
                    continue
                ledger._finish_claim(task['id'], task['claim'], 'cancelled', case.skip_reason)
                task['done'] = True
                summary['skipped'] += 1
            case.skip_finalized = True

        def baseline_device_group(session):
            # A window uses one software environment. Share host outputs across
            # cards of the same model; unknown models remain device-local.
            model = next((d.model for d in pool.devices if d.uuid == session.uuid), None)
            return ('model', model) if model and model.lower() != 'unknown' else ('device', session.uuid)

        def flush_deferred_targets(case):
            """Publish outcomes only after the CPU oracle and AF verdict."""
            if case.skip_reason is not None or case.reference is None:
                return
            combined = [x for x in case.stages.values() if x.kind == Kind.COMBINED]
            compares = [x for x in case.stages.values() if x.kind == Kind.COMPARE]
            # A target with a non-empty result still needs its independent
            # compare stage.  Do not publish the CPU peer while that decision
            # could still turn into a no-coverage skip.
            if any(x.state not in {'succeeded', 'failed', 'cancelled'}
                   for x in (*combined, *compares)):
                return
            for other in combined:
                ss = sessions[other.session_id]
                cfg = json.loads(ss.task['execution'])
                cmp = next((x for x in compares if x.session_id == ss.identity), None)
                if cfg['backend'] not in {'af-mlir', 'af-legacy', 'triton-npu'} or cmp is None or not cmp.output:
                    continue
                if cmp.output['result']['status'] != 'fail' or cmp.facts.get('rechecked'):
                    continue
                eager = next((x for x in combined
                    if json.loads(sessions[x.session_id].task['execution'])['backend'] == 'eager-npu'
                    and baseline_device_group(sessions[x.session_id]) == baseline_device_group(ss)), None)
                if eager is None:
                    cfg.update(backend='eager-npu', device=ss.device)
                    task = dict(ss.task, execution=json.dumps(cfg), attempt_id=str(uuid.uuid4()),
                                _auxiliary=True, _baseline_for=ss.uuid)
                    aux = BackendSession(str(uuid.uuid4()), task)
                    sessions[aux.identity] = aux
                    eager = stage(Kind.COMBINED, case, (), aux)
                    eager.requirements = Requirements(cpu_tokens=budget.compile_threads,
                        memory_bytes=other.requirements.memory_bytes, cache_bytes=other.requirements.cache_bytes,
                        devices=(ss.device,), device_bytes=other.requirements.device_bytes)
                    ref_stage = next(x for x in case.stages.values() if x.kind == Kind.REFERENCE)
                    stage(Kind.COMPARE, case, (eager, ref_stage), aux)
                    return
                cmp.facts['rechecked'] = True
                if eager.state == 'succeeded' and eager.output['result']['status'] == 'ok':
                    again = stage(Kind.COMPARE, case, (other, eager), ss)
                    again.facts.update(reference_stage=eager.identity, initial_compare=cmp.identity)
                    return
                diag = json.loads(cmp.output['result']['execution']['diagnostics'])
                diag['baseline_status'] = 'unavailable'
                diag['baseline_exec_uuid'] = sessions[eager.session_id].task['attempt_id']
                cmp.output['result']['execution']['diagnostics'] = json.dumps(diag)
            for other in combined:
                if has_record(case, other.session_id):
                    continue
                session = sessions[other.session_id]
                compare = next((x for x in compares if x.session_id == other.session_id), None)
                if other.state == 'failed':
                    result = failure(session.task, 'worker',
                                     other.facts.get('error', 'target execution failed'), case.bundle)
                elif compare is not None and compare.output is not None:
                    result = compare.output['result']
                elif other.state == 'succeeded' and other.output and not other.output['result']['shape_results']:
                    result = other.output['result']
                else:
                    continue
                make_record(case, session, result, ())
            # The CPU reference is shared by all target sessions and is
            # recorded exactly once, after the target verdict is durable in the
            # stage DAG (the record workers may run in parallel afterwards).
            if any(json.loads(t['execution'])['backend'] in {'cpu'}
                   for t in case.tasks):
                cpu_task = next(t for t in case.tasks
                                if json.loads(t['execution'])['backend'] in {'cpu'})
                cpu_session = next(x for x in sessions.values() if x.task['id'] == cpu_task['id'])
                if not has_record(case, cpu_session.identity):
                    result = json.loads(json.dumps(case.reference['result']))
                    result['execution'].update(json.loads(cpu_task['execution']))
                    result['backend'] = json.loads(cpu_task['execution'])['backend']
                    make_record(case, cpu_session, result, ())

        def jobs(s,lease):
            case=cases[s.case_id];session=sessions.get(s.session_id)
            config=json.loads(session.task['execution']) if session else asdict(ExecutionConfig('cpu','cpu',budget.compile_threads,scheduling='staged'))
            config['compile_threads'] = budget.compile_threads
            ev=json.loads(session.task['evaluation']) if session else json.loads(case.tasks[0]['evaluation'])
            from autofusex.workloads.fuzz.scheduling.debug import case_root, backend_root
            debug = case_root(home, case.tasks, case.seed)
            job={'kind':s.kind.value,'directory':case.directory,'bundle':case.bundle,'config':config,'evaluation':ev}
            from autofusex.workloads.fuzz.contracts import Seed
            job['log_path'] = str(home / 'cases' / Seed.parse(case.seed).short / case.identity /
                                  (s.kind.value + '-' + config['backend'] + '-' + s.identity + '.log'))
            if debug is not None:
                target = backend_root(debug, session.task) if session else debug / 'cpu' / ('reference-' + case.identity)
                target.mkdir(parents=True, exist_ok=True)
                if s.kind == Kind.COMBINED and config.get('dump'):
                    job['debug_directory'] = str(target)
                job['log_path'] = str(target / (s.kind.value + '-' + s.identity + '.log'))
            if s.kind==Kind.GENERATE:
                is_replay = any(ledger.classes().get(t['id'], 'retest' if ledger.priorities().get(t['id'], 0) else 'fuzz') != 'fuzz' for t in case.tasks)
                job.update(seed=case.seed,exclude_ops=[] if is_replay else exclude_ops,ops=[] if is_replay else ops)
            elif s.kind==Kind.REFERENCE:
                job['output_file']='reference.npz'
                job['config']['static_only']=all(json.loads(t['execution'])['static_only'] for t in case.tasks)
            elif s.kind==Kind.COMBINED:
                session.device=lease['device'];session.uuid=lease['device_uuid']
                config['device']=session.device
                # This task is already claimed; update its actual placement only
                # under the claim fence, before any result is produced.
                session.task['execution']=json.dumps(config,sort_keys=True,separators=(',',':'))
                with ledger._connection() as conn:
                    changed=1 if session.task.get("_auxiliary") else conn.execute("UPDATE tasks SET execution=? WHERE id=? AND claim=? AND state='running'",(session.task['execution'],session.task['id'],session.task['claim'])).rowcount
                    if not changed:raise ValueError('task cancelled before dispatch')
                job['output_file']=session.identity+'.npz'
                job['device_budget_bytes']=next((d.capacity for d in pool.devices if d.uuid==session.uuid),None)
            elif s.kind==Kind.COMPARE:
                combined=stages[s.dependencies[0]].output
                job.update(json.loads(json.dumps(combined)))
                if s.facts.get('reference_stage'):
                    baseline = stages[s.facts['reference_stage']]
                    job['reference'] = baseline.output['outputs']
                    job['reference_backend'] = 'eager-npu'
                    job['reference_exec_uuid'] = sessions[baseline.session_id].task['attempt_id']
                    job['result'] = json.loads(json.dumps(stages[s.facts['initial_compare']].output['result']))
                else:
                    job['reference']=case.reference['outputs']
            elif s.kind==Kind.RECORD:
                # Only publish observed transitions. A generation failure has no
                # backend start; missing events must not be fabricated at admission.
                events = {'admitted': case.admitted}
                own = [x for x in case.stages.values()
                       if (x.session_id == s.session_id or x.session_id is None)
                       and x.kind != Kind.RECORD]
                for name in ('ready', 'dispatched', 'started', 'finished'):
                    observed = [x.facts[name] for x in own if name in x.facts]
                    if observed:
                        mono = (max if name == 'finished' else min)(observed)
                        from datetime import datetime, timedelta
                        wall = datetime.fromisoformat(case.admitted['wall_time'])
                        wall += timedelta(microseconds=(mono-case.admitted['monotonic_ns'])/1000)
                        events[name] = dict(case.admitted, monotonic_ns=mono, wall_time=wall.isoformat())
                job['provenance']={'device_uuid':session.uuid,'device_model':next((d.model for d in pool.devices if d.uuid==session.uuid),None)}
                job.update(result=s.output['result'],save=json.loads(session.task['execution'])['save_results'],
                           database=str(database),attempt_id=session.task['attempt_id'],task=session.task,events=events,home=str(home))
            return job

        def finish(s,response):
            case=cases[s.case_id];session=sessions.get(s.session_id)
            s.state='succeeded' if response['ok'] else 'failed'
            s.facts.update({k:v for k,v in response.items() if k not in {'value','error','ok'}})
            s.facts['finished']=response.get('finished',time.monotonic_ns())
            if s.kind==Kind.GENERATE:
                if not response['ok']:
                    s.facts['error'] = response.get('error', '')
                    interrupt_case(case, 'generation_worker_failed')
                    return
                if response['value'].get('skipped'):
                    s.facts['error'] = response['value'].get('error', '')
                    skip_case(case, response['value'].get('reason', 'generation_failed'))
                    return
                if response['value'].get('excluded'):
                    for t in case.tasks:
                        ledger._finish_claim(t['id'],t['claim'],'cancelled','excluded_op')
                        t['done']=True;summary['skipped']+=1
                    return
                case.bundle=response['value'];s.output=case.bundle
                ref=stage(Kind.REFERENCE,case,(s,))
                for t in case.tasks:
                    ss=next(x for x in sessions.values() if x.task['id']==t['id'])
                    # CPU is the once-per-Case reference, not a second target
                    # self-comparison. CPU correctness remains not_checked;
                    # target sessions compare against this shared artifact.
                    if json.loads(t['execution'])['backend'] in {'cpu'}:continue
                    combined=stage(Kind.COMBINED,case,(s,),ss)
                    stage(Kind.COMPARE,case,(combined,ref),ss)
            elif s.kind==Kind.REFERENCE:
                if not response['ok']:
                    s.facts['error'] = response.get('error', '')
                    interrupt_case(case, 'reference_worker_failed')
                    return
                if response['ok'] and response['value']['result']['status']!='ok':
                    s.facts['error'] = response['value']['result'].get('error_summary', '') or json.dumps(response['value']['result'].get('shape_results', []))[-1600:]
                    response={'ok':False,'error':response['value']['result'].get('error_summary','CPU reference failed')}
                    s.state='failed'
                if response['ok']:
                    case.reference=response['value'];s.output=response['value']
                    # Hold the CPU row until every target has crossed the
                    # coverage/compare decision.  This prevents a later
                    # no-Autofuse-coverage skip from leaving an orphan CPU
                    # attempt in the effective denominator.
                    flush_deferred_targets(case)
                else:
                    # CPU is the oracle. Its failure makes this input
                    # un-evaluable, not an Autofuse failure.
                    skip_case(case, 'cpu_reference_failed')
            elif s.kind==Kind.COMBINED:
                if response['ok']:
                    s.output=response['value']
                    if response['value'].get('case_skipped'):
                        skip_case(case, response['value'].get('skip_reason') or 'target_un-evaluable')
                        return
                    # Empty results cannot be compared, even when the target
                    # finishes before the shared reference. The publish barrier
                    # below still waits for every other target's AF verdict.
                    if not s.output['result']['shape_results']:
                        for other in case.stages.values():
                            if other.kind == Kind.COMPARE and s.identity in other.dependencies:
                                other.state = 'cancelled'
                else:
                    s.facts['error'] = response['error']
                    for other in case.stages.values():
                        if other.kind == Kind.COMPARE and s.identity in other.dependencies:
                            other.state = 'cancelled'
            elif s.kind==Kind.COMPARE:
                s.output=response.get('value')
                if response['ok']:
                    result=s.output['result']
                else:
                    source = stages[s.facts.get('initial_compare', s.dependencies[0])].output['result']
                    result=json.loads(json.dumps(source))
                    result['status']='error'
                    for row in result['shape_results']:
                        if not row.get('error_stage'):row.update(correctness='error',error_stage='compare',error_summary=str(response['error'])[-500:])
                s.output = {'result': result}
                if s.facts.get('initial_compare'):
                    stages[s.facts['initial_compare']].output = s.output
            elif s.kind==Kind.RECORD:
                if response['ok']:
                    if not session.task.get('_auxiliary'):
                        session.task['_record_pending_ack'] = True
                    completed_attempts.append(session.task['attempt_id'])
                    reporter.record(s.output['result'],json.loads(session.task['execution'])['backend'])
                    if response['value'].get('status')!='ok':summary['failed']+=1
                else:
                    if not session.task.get('_auxiliary'):
                        ledger.interrupt(session.task['id'],session.task['claim'],'record_failed');summary['interrupted']+=1
                    summary['record_failed']+=1
                    from autofusex.execution.runtime import atomic
                    atomic(ledger.path.parent/'last-record-error.json',{'error':str(response.get('error','unknown'))[-2000:]})
                session.task['done']=True

        try:
            while True:
                if getattr(pool, 'shared', False):
                    pool.poll([s.identity for s in stages.values() if s.state == 'ready'])
                control_path = ledger.path.parent / 'control.json'
                control = json.loads(control_path.read_text()).get('action', 'run') if control_path.exists() else 'run'
                # Upgrade drains all backends of admitted Cases but preserves
                # the unclaimed queue and campaign for the next release.
                if control == 'upgrade' and not cases:
                    break
                if control == 'force-stop':
                    from autofusex.workloads.fuzz.scheduling.campaign import stop
                    stop(ledger)
                if control in {'pause', 'stop', 'force-stop'} and not cases:
                    if control == 'pause':
                        from autofusex.execution.runtime import atomic
                        atomic(ledger.path.parent / 'state.json', {'state': 'paused'})
                        time.sleep(.2)
                        continue
                    from autofusex.workloads.fuzz.scheduling.campaign import stop
                    stop(ledger)
                    break
                if control == 'run' and control_path.exists() and (ledger.path.parent / 'state.json').exists() and json.loads((ledger.path.parent / 'state.json').read_text()).get('state') == 'paused':
                    from autofusex.execution.runtime import atomic
                    atomic(ledger.path.parent / 'state.json', {'state': 'running'})
                # Bounded Case window; no infinite queue or unbounded outputs.
                with admission_lock if admission_lock is not None else nullcontext():
                    while control in {'run', 'reconfigure'} and len(cases)<budget.cpu_workers and len(completed_attempts)<100:
                        if control_path.exists() and json.loads(control_path.read_text()).get('action') == 'upgrade':
                            break
                        budget.admit(ledger.path.parent)
                        budget.admit(database.parent)
                        if control == 'run':
                            refill(ledger,target_pending=budget.cpu_workers)
                        if runtime is not None:
                            refresh_queue_runtime(ledger, budget, runtime['devices'], persist=False)
                        pending=[t for t in _tasks(ledger) if t['state']=='pending']
                        if not pending:break
                        # Keep a pinned-card backlog from filling the entire Case
                        # window while another compatible device has no work.
                        pressure = {}
                        for active in cases.values():
                            for task in active.tasks:
                                if not task.get('done'):
                                    for device in candidates(ledger, task):
                                        pressure[device] = pressure.get(device, 0) + 1
                        priorities = task_priorities()
                        first = min(pending, key=lambda t: (-priorities.get(t["id"], 0), min(
                            (pressure.get(d, 0) for d in candidates(ledger, t)), default=0)))
                        ex=json.loads(first['execution'])
                        peers=[t for t in pending if t['seed']==first['seed'] and json.loads(t['execution']).get('batch_id')==ex.get('batch_id') and t['evaluation']==first['evaluation'] and json.loads(t['execution']).get('dump_group') == ex.get('dump_group')]
                        # Repeated same-backend seed executions are distinct Cases.
                        selected=[];seen=set()
                        for t in peers:
                            backend=json.loads(t['execution'])['backend']
                            if backend not in seen:selected.append(t);seen.add(backend)
                        claimed=[ledger.claim(t['id']) for t in selected];claimed=[t for t in claimed if t]
                        if not claimed:continue
                        with ledger._connection() as conn:
                            from autofusex.workloads.fuzz.scheduling.debug import bind
                            case_batch = str(uuid.uuid4())
                            for t in claimed:
                                config = json.loads(t['execution'])
                                if config.get('dump') and not config.get('batch_id'):
                                    config['batch_id'] = case_batch
                                config = bind(conn, config)
                                t['execution'] = json.dumps(config)
                                conn.execute('UPDATE tasks SET execution=? WHERE id=?', (t['execution'], t['id']))
                            for t in claimed:t['try_count']=conn.execute('SELECT count FROM task_tries_v1 WHERE task_id=?',(t['id'],)).fetchone()[0]
                        identity=str(uuid.uuid4());directory=Path(scratch)/identity;directory.mkdir(mode=0o700)
                        admitted=stamp()
                        if not cases and not completed_attempts:window_start=admitted
                        from autofusex.workloads.fuzz.scheduling.debug import register_case, case_root
                        debug_lease = register_case(home, claimed, first['seed'], identity)
                        if debug_lease is not None:
                            directory.rmdir()
                            directory = case_root(home, claimed, first['seed']) / 'inputs' / identity
                            directory.mkdir(parents=True, exist_ok=True)
                        case=Case(identity,first['seed'],admitted,claimed,str(directory));cases[identity]=case
                        case.debug_lease = debug_lease
                        for t in claimed:
                            ss=BackendSession(str(uuid.uuid4()),t);sessions[ss.identity]=ss
                        stage(Kind.GENERATE,case)
                for case in list(cases.values()):
                    stopped=any(ledger.get(t['id'])['state']=='stop_requested' for t in case.tasks if not t.get('done'))
                    if stopped:
                        for s in case.stages.values():
                            if s.state=='running':pool.cancel(s.identity)
                            elif s.state in {'ready','waiting_dependencies'}:
                                if getattr(pool, 'shared', False): pool.cancel(s.identity)
                                s.state='cancelled'
                        if not any(s.state=='running' for s in case.stages.values()):
                            for t in case.tasks:
                                if not t.get('done'):
                                    ledger.interrupt(t['id'],t['claim'],'user_stop');summary['interrupted']+=1;summary['cancelled']+=1;t['done']=True
                    for s in list(case.stages.values()):
                        if s.state=='running' and s.future.done():
                            lease=pool.release(s.identity);s.facts['lease']=lease
                            try:response=s.future.result()
                            except Exception as exc:response={'ok':False,'error':type(exc).__name__+': '+str(exc)}
                            if stopped or case.skip_reason is not None:
                                s.state='cancelled'
                            else:finish(s,response)
                    if not stopped:
                        flush_deferred_targets(case)
                    finalize_case_skip(case)
                    if all(t.get('done') for t in case.tasks) and all(s.state in {'succeeded','failed','cancelled'} for s in case.stages.values()):
                        from autofusex.execution.storage.stage_facts import save_case
                        if case.identity not in finalized:
                            for unused in case.stages.values():
                                if unused.state in {'ready','waiting_dependencies'}:unused.state='cancelled'
                            finalized[case.identity]=finalizer.submit(save_case,database,case,dict(sessions),window_id,window_start,pool)
                        if not finalized[case.identity].done():continue
                        finalized.pop(case.identity).result()
                        # completed is visible to the upload coordinator. Only
                        # publish it after every record and save_case committed.
                        record_failed = any(s.kind == Kind.RECORD and s.state != 'succeeded'
                                            for s in case.stages.values())
                        for task in case.tasks:
                            if not task.get('_record_pending_ack'):
                                continue
                            try:
                                if record_failed:
                                    ledger.interrupt(task['id'], task['claim'], 'record_failed')
                                    summary['interrupted'] += 1
                                else:
                                    ledger.complete(task['id'], task['claim'])
                                    summary['completed'] += 1
                            except ValueError:
                                current = ledger.get(task['id'])
                                if current['state'] not in {'interrupted', 'cancelled', 'completed'}:
                                    raise
                                summary['interrupted'] += current['state'] != 'completed'
                            task.pop('_record_pending_ack')
                        from autofusex.workloads.fuzz.scheduling.debug import case_root, backend_root
                        debug = case_root(home, case.tasks, case.seed)
                        if debug is not None:
                            for ss in sessions.values():
                                if ss.task in case.tasks and ss.task.get('attempt_id'):
                                    output = Path(case.directory) / ('reference.npz' if json.loads(ss.task['execution'])['backend'] == 'cpu' else ss.identity + '.npz')
                                    if output.exists():
                                        target = backend_root(debug, ss.task)
                                        target.mkdir(parents=True, exist_ok=True)
                                        shutil.copy2(output, target / 'outputs.npz')
                        if debug is None:
                            shutil.rmtree(case.directory)
                        if getattr(case, 'debug_lease', None):
                            case.debug_lease.close()
                        for sid in list(case.stages):stages.pop(sid,None)
                        for sid,ss in list(sessions.items()):
                            if ss.task in case.tasks or ss.identity in {x.session_id for x in case.stages.values()}:sessions.pop(sid)
                        del cases[case.identity]
                now=time.monotonic_ns()
                ready=[s for s in stages.values() if s.ready(stages,now)]
                priorities = task_priorities()
                ready.sort(key=lambda s:(-max((priorities.get(t["id"],0) for t in cases[s.case_id].tasks),default=0), 0 if s.kind==Kind.COMBINED else 1 if s.kind in {Kind.COMPARE,Kind.RECORD} else 2,s.ready_ns))
                for s in ready:
                    s.priority = max((priorities.get(t['id'], 0) for t in cases[s.case_id].tasks), default=0)
                    classes = ledger.classes()
                    first_task = max(cases[s.case_id].tasks, key=lambda t: priorities.get(t['id'], 0))
                    s.task_class = classes.get(first_task['id'], 'retest' if ledger.priorities().get(first_task['id'], 0) else 'fuzz')
                    try:lease=pool.reserve(s)
                    except ValueError as exc:
                        finish(s,{'ok':False,'error':str(exc)})
                        continue
                    if lease is None:continue
                    s.facts.update(ready=s.ready_ns,dispatched=time.monotonic_ns())
                    try:
                        job=jobs(s,lease)
                        s.future=pool.submit(s,job,timeout);s.state='running'
                    except Exception as exc:
                        s.facts['lease']=pool.release(s.identity)
                        finish(s,{'ok':False,'error':str(exc)})
                if reporter.enabled and time.monotonic()-reporter.last>=5:
                    with ledger._connection() as conn:queued=conn.execute("SELECT count(*) FROM tasks WHERE state='pending'").fetchone()[0]
                    reporter.publish(cases,stages,pool,queued,summary)
                # Count idle RSS too. Kill active groups on measured overflow;
                # response failure becomes an explicit result, never a retry.
                rss=sum(group_rss(w['child'].pid) for w in list(pool.workers))
                if not getattr(pool, 'shared', False) and (rss>pool.memory_capacity or scratch_size(scratch)>pool.cache_capacity):
                    for identity in list(pool.leases):pool.cancel(identity)
                if not cases and control == 'reconfigure':
                    if not any(t['state'] == 'pending' for t in _tasks(ledger)):
                        break
                if not cases and control == 'run':
                    if len(completed_attempts)>=100:
                        from autofusex.execution.storage.stage_facts import finish_window
                        finish_window(database,window_id,window_start,pool,{k:v-window_summary.get(k,0) for k,v in summary.items()})
                        completed_attempts.clear();window_id=str(uuid.uuid4());window_start=stamp();window_summary=dict(summary)
                    if not refill(ledger,target_pending=budget.cpu_workers) and not any(t["state"] == "pending" for t in _tasks(ledger)):
                        if keep_alive is None or not keep_alive():
                            break
                        time.sleep(.2)
                time.sleep(.02)
            from autofusex.execution.storage.stage_facts import finish_window
            finish_window(database,window_id,window_start,pool,{k:v-window_summary.get(k,0) for k,v in summary.items()})
            return summary
        finally:
            reporter.publish({}, {}, pool, 0, summary, state='idle' if not cases else 'error',force=True)
            pool.close()
            finalizer.shutdown(wait=True)
            for case in cases.values():
                if getattr(case, 'debug_lease', None):
                    case.debug_lease.close()
                for t in case.tasks:
                    if not t.get('done') or t.get('_record_pending_ack'):
                        try:ledger.interrupt(t['id'],t['claim'],'stage_supervisor_interrupted')
                        except ValueError:pass


def replay(args):
    """Replay through the managed queue when one is running, else run standalone.

    A managed campaign has one supervisor and one device admission domain;
    replay tasks enter that ledger at priority 100.  Standalone replay keeps
    the historical ephemeral queue for hosts with no running campaign.
    """
    from autofusex.client.paths import data_home, load_config, results_database
    from autofusex.execution.resources import adaptive_defaults
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
    from autofusex.execution.scheduling.budgets import Budget, write_policy
    from autofusex.workloads.fuzz.contracts import Seed
    home=data_home();home.mkdir(parents=True,exist_ok=True)
    # The daemon resolves its active run; do not guess its ledger path here.
    if not args.database:
        from autofusex.contracts.ipc import request
        try:
            queued = request(home, {'action': 'fuzz_replay', 'options': {
                key: getattr(args, key) for key in ('seed', 'backend', 'device',
                    'compile_threads', 'static_only', 'performance', 'warmup_steps', 'measured_steps', 'dump')}})
        except (FileNotFoundError, ConnectionRefusedError):
            queued = None
        if queued is not None:
            return _wait_replay(TaskLedger(Path(queued['queue'])), queued['task_ids'])
    budget=Budget.configured(load_config(home) or adaptive_defaults(home),args.compile_threads)
    from autofusex.execution.scheduling.devices import select_replay_device
    replay_device = select_replay_device(args.device) if args.backend != 'cpu' else None
    # A running managed campaign owns the real queue.  Replay joins that queue
    # at priority 100 so the supervisor can dispatch it before normal fuzz work.
    # This keeps device admission and the result database shared with campaign,
    # while avoiding a second supervisor competing for the same cards.
    managed_ledger = home / 'tasks' / 'tasks.sqlite'
    managed_status = managed_ledger.with_name(managed_ledger.name + '.supervisor.json')
    if managed_ledger.exists() and managed_status.exists() and not args.database:
        try:
            status = json.loads(managed_status.read_text()).get('state')
        except (OSError, ValueError):
            status = None
        if status in {'starting', 'running'}:
            from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
            ledger = TaskLedger(managed_ledger)
            batch = str(uuid.uuid4()); seed = Seed.parse(args.seed)
            backends = [args.backend] if args.backend else ['cpu', 'af-mlir']
            evaluation = EvaluationConfig(performance=args.performance,
                warmup_steps=args.warmup_steps, measured_steps=args.measured_steps)
            tasks = [(seed, ExecutionConfig(backend,
                        'cpu' if backend == 'cpu' else replay_device,
                        budget.compile_threads, scheduling='staged',
                        static_only=args.static_only or not seed.dynamic,
                        batch_id=batch, save_results=True, dump=getattr(args,'dump',False)), evaluation, None)
                     for backend in backends]
            ids = ledger.enqueue_many(tasks, priority=100)
            return _wait_replay(ledger, ids)
    with tempfile.TemporaryDirectory(prefix='.replay-stages-',dir=home) as directory:
        ledger=TaskLedger(Path(directory)/'tasks.sqlite')
        database=results_database(home, args.database) if args.database or args.save else Path(directory)/'results.sqlite'
        write_policy(ledger,budget)
        batch=str(uuid.uuid4());seed=Seed.parse(args.seed)
        for backend in ([args.backend] if args.backend else ['cpu','af-mlir']):
            config=ExecutionConfig(backend,'cpu' if backend=='cpu' else replay_device,budget.compile_threads,
                scheduling='staged',static_only=args.static_only or not seed.dynamic,batch_id=batch,save_results=args.save,dump=getattr(args,'dump',False))
            ledger.enqueue(seed,config,EvaluationConfig(performance=args.performance,warmup_steps=args.warmup_steps,measured_steps=args.measured_steps))
        result=drain(ledger,database,timeout=120,home=home)
        from autofusex.workloads.fuzz.scheduling.debug import describe
        result.update(describe(ledger, [t['id'] for t in ledger.page()['items']], home))
        print(json.dumps(result))
        if args.save:
            from autofusex.execution.storage.queries import ResultQueries
            query=ResultQueries(database)
            results=[query.detail(t['attempt_id']) for t in ledger.page()['items'] if t['state']=='completed']
            print(json.dumps({'attempts':[{'attempt_id':r['id'],'status':r['status'],'shape_count':len(r['shape_results'])} for r in results]}))
            return 0 if results and all(r['status']=='ok' for r in results) else 1
        return 0 if not result['interrupted'] and not result.get('failed',0) else 1


def _wait_replay(ledger, ids):
    """Wait on durable tasks without starting a second supervisor."""
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        rows = [ledger.get(identity) for identity in ids]
        if all(row['state'] in {'completed', 'cancelled', 'interrupted'} for row in rows):
            result = {'queued': len(ids), 'priority': 100, 'task_ids': ids,
                      'states': [row['state'] for row in rows],
                      'queue': str(ledger.path)}
            from autofusex.workloads.fuzz.scheduling.debug import describe
            from autofusex.client.paths import data_home
            result.update(describe(ledger, ids, data_home()))
            result['attempt_ids'] = [row['attempt_id'] for row in rows]
            print(json.dumps(result))
            return 0 if all(row['state'] == 'completed' for row in rows) else 1
        time.sleep(0.25)
    print(json.dumps({'queued': len(ids), 'priority': 100, 'task_ids': ids,
                      'state': 'running', 'queue': str(ledger.path)}))
    return 1
