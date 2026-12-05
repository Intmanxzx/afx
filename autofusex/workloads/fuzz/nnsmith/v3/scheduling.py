"""Admission adapter for seed-only A/B jobs in the existing local stage pool.

No legacy CaseBundle coercion, persistence, network submission or NPU claim.
The caller owns reservation/release, cancellation and result storage.
"""
from .case_spec import ABCaseSpec, encode
from .seed import ABSeed


def replay_stage(token, *, compiler='none', capture_dynamic_outputs=False,
                 cpu_tokens=1, memory_bytes=512 * 1024**2, cache_bytes=256 * 1024**2):
    from autofusex.workloads.fuzz.scheduling.stages import Kind, Requirements, StageTask
    if compiler not in {'none', 'eager', 'inductor'}:
        raise ValueError('unsupported A/B compiler')
    if type(capture_dynamic_outputs) is not bool:
        raise ValueError('capture_dynamic_outputs must be boolean')
    for name, value in [('cpu_tokens', cpu_tokens), ('memory_bytes', memory_bytes),
                        ('cache_bytes', cache_bytes)]:
        if type(value) is not int or value < 1:
            raise ValueError(name + ' must be a positive integer')
    spec = ABCaseSpec(ABSeed.parse(token))
    stage = StageTask(Kind.AB_REPLAY, spec.case_id,
                      requirements=Requirements(cpu_tokens=cpu_tokens,
                          memory_bytes=memory_bytes, cache_bytes=cache_bytes))
    job = dict(kind='ab_replay', case=encode(spec), compiler=compiler,
               capture_dynamic_outputs=capture_dynamic_outputs)
    return stage, job


def campaign(pool, seeds, *, timeout=60, compiler='none', capture_dynamic_outputs=False,
             memory_bytes=512 * 1024**2, cache_bytes=256 * 1024**2):
    """Bounded streaming campaign over an existing local pool.

    Yields completion-order records with stable submission index and seed.
    Closing the iterator cancels and drains its own stages, not other clients'.
    Invalid seeds/admission options abort explicitly; worker failures are rows.
    The caller must close this generator when stopping before exhaustion.
    """
    import math
    from concurrent.futures import wait, FIRST_COMPLETED
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    iterator = enumerate(seeds)
    pending, owned = {}, {}
    queued, exhausted = None, False
    try:
        while pending or queued is not None or not exhausted:
            while len(pending) < pool.budget.cpu_workers and not exhausted:
                if queued is None:
                    try:
                        index, token = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    stage, job = replay_stage(token, compiler=compiler,
                        capture_dynamic_outputs=capture_dynamic_outputs,
                        cpu_tokens=pool.budget.compile_threads,
                        memory_bytes=memory_bytes, cache_bytes=cache_bytes)
                    queued = (index, stage, job)
                index, stage, job = queued
                if pool.reserve(stage) is None:
                    break
                owned[stage.identity] = stage
                future = pool.submit(stage, job, timeout)
                pending[future] = queued
                queued = None
            if not pending:
                if queued is not None:
                    raise RuntimeError('A/B campaign admission unavailable; no owned stage can release capacity')
                continue
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda f: pending[f][0]):
                index, stage, job = pending.pop(future)
                row = dict(index=index, case_id=stage.case_id, seed=decode_seed(job), uploaded=False)
                try:
                    response = future.result()
                    row['worker'] = response
                    row['status'] = response.get('value', {}).get('status', 'failed') if response.get('ok') else 'failed'
                except Exception as exc:
                    row.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                finally:
                    row['reservation'] = pool.release(stage.identity)
                    owned.pop(stage.identity)
                yield row
    finally:
        cleanup_errors = []
        for identity in owned:
            try:
                pool.cancel(identity)
            except Exception as exc:
                cleanup_errors.append(exc)
        if pending:
            wait(pending)
        for identity in owned:
            try:
                pool.release(identity)
            except Exception as exc:
                cleanup_errors.append(exc)
        if cleanup_errors:
            raise RuntimeError('A/B campaign cleanup failed: ' +
                               '; '.join(str(e) for e in cleanup_errors)) from cleanup_errors[0]


def decode_seed(job):
    from .case_spec import decode
    return str(decode(job['case']).seed)
