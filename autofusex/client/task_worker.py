"""Execution-only entry point. Never imported by the bootstrap daemon."""
import json
from pathlib import Path
import sys
import traceback
from autofusex.contracts.profile import DEFAULT_PRODUCTION_PROFILE_CODE, installed_client_version


def main(path):
    from autofusex.client.artifacts import atomic
    prepared = json.loads(Path(path).read_text())
    spec, directory = prepared['spec'], Path(prepared['directory'])
    state = directory/'state.json'
    atomic(directory/'worker-version.json', dict(python=sys.executable, version=installed_client_version()))
    if spec.get('kind', 'fuzz_task') != 'fuzz_task':
        if prepared.get('resume_queue') and (directory/'result.json').exists():
            result=json.loads((directory/'result.json').read_text())
            atomic(state,dict(state='completed',result=result))
            return 0 if result['status'] in {'passed','accuracy_failed'} else 1
        from autofusex.execution.source_task import run
        return run(path, prepared, int(sys.argv[2]) if len(sys.argv)>2 else None)
    from dataclasses import replace
    from autofusex.contracts.configuration import quantity
    from autofusex.workloads.fuzz.seed_dispatch import managed_seed
    from autofusex.workloads.fuzz.generation.runtime import source_evidence
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.scheduling.ledger import TaskLedger
    try:
        if not {'execution', 'evaluation', 'workload'} <= spec.keys() or 'policy' not in prepared:
            raise KeyError('incomplete task spec')
        # Fail before scheduling work if the installation identity was lost.
        from autofusex.execution.environment import collect
        collect()
        workload = spec['workload']
        generation = workload.get('generation', {})
        profile_code = generation.get('profile_code', DEFAULT_PRODUCTION_PROFILE_CODE)
        if profile_code != DEFAULT_PRODUCTION_PROFILE_CODE or any(
                token.startswith(('A', 'B')) for token in workload.get('seeds', ())):
            source_evidence(ab=True)
        else:
            source_evidence()
        ex=spec['execution']
        from autofusex.execution.task_policy import budget_for, evaluation_for, execution_for
        budget = budget_for(spec)
        ledger=TaskLedger(directory/'tasks.sqlite');database=directory/'results.sqlite'
        evaluation = evaluation_for(spec)
        configs = [execution_for(spec, backend, budget, prepared['run_id']+':'+str(prepared.get('epoch',0)))
                   for backend in ex['backends']]
        campaign=None;tasks=[]
        if prepared.get('debug_group'):
            configs = [replace(config, dump_group=prepared['debug_group']) for config in configs]
        if workload['mode']=='replay':
            tasks=[(str(seed),replace(config,static_only=ex['static_only'] or (seed.version in {3,5} if hasattr(seed, 'version') else not seed.dynamic)),evaluation,None)
                   for seed in map(managed_seed, workload['seeds']) for config in configs]
        else:
            from dataclasses import asdict
            # Legacy sampling controls apply only to E/F generation.
            sampling = None
            if profile_code == DEFAULT_PRODUCTION_PROFILE_CODE:
                sampling = asdict(SamplingConfig.profile(
                    generation.get('tensor_scale', 'default'),
                    **{k: generation[k] for k in ('dim_min', 'dim_max', 'dim_dist_mode', 'value_dist_mode',
                                                   'dtype_mode', 'dynamic_variants', 'method') if k in generation},
                    max_nodes=generation.get('max_nodes'), max_elem_per_tensor=generation.get('max_elements_per_tensor'),
                    timeout_seconds=int(quantity(generation['timeout'])) if generation.get('timeout') else None))
            campaign = (configs, evaluation, spec['termination'].get('max_cases'),
                        ex['devices'] if any(c.backend != 'cpu' for c in configs) else [],
                        generation.get('exclude_ops', []), sampling, generation.get('ops', []), None,
                        generation.get('shape_mode', 'mixed'), profile_code)
        if prepared.get('resume_queue'):
            tasks=[]; campaign=None
        atomic(state,dict(state='running'))
        from autofusex.execution.task_policy import run_queue
        result=run_queue(ledger,database,tasks,budget=budget,devices=ex['devices'] if any(c.backend!='cpu' for c in configs) else [],campaign=campaign,preserve_campaign=bool(prepared.get('resume_queue')),timeout=ex['timeout'])
        if json.loads((directory/'control.json').read_text()).get('action')=='reconfigure':
            return 75
        atomic(state,dict(state='completed',result=result))
        return 0
    except Exception as exc:
        # The parent persists the terminal state, while execution.log contains
        # the complete traceback because the worker's stderr is redirected
        # there by tasks.start().
        atomic(state,dict(state='failed',error=type(exc).__name__,message=str(exc)[:1000]))
        traceback.print_exc()
        return 1


if __name__=='__main__':
    from autofusex.client.artifacts import atomic
    path=Path(sys.argv[1])
    while True:
        code=main(path)
        if code!=75:raise SystemExit(code)
        pending=path.parent/'next-spec.json'
        value=json.loads(pending.read_text())
        history=path.parent/'epochs';history.mkdir(exist_ok=True)
        old=json.loads(path.read_text());atomic(history/(str(old.get('epoch',0))+'.json'),old)
        atomic(path,value);pending.unlink()
        atomic(path.parent/'control.json',dict(action='run'))
