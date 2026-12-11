"""Isolated reusable stage worker, JSON over a private inherited socket.

Backend sessions never cross workers. All dynamic shapes run in one invocation
of the shared execute loop. Only CPU output artifacts survive the invocation.
"""
import gc
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time

LIMIT = 2 * 1024 * 1024


def receive(sock):
    def exact(n):
        data = bytearray()
        while len(data) < n:
            chunk = sock.recv(n-len(data))
            if not chunk:
                raise EOFError()
            data.extend(chunk)
        return bytes(data)
    size = struct.unpack('!I', exact(4))[0]
    if size > LIMIT:
        raise ValueError('stage message exceeds bound')
    return json.loads(exact(size))


def send(sock, value):
    raw = json.dumps(value, allow_nan=False).encode()
    if len(raw) > LIMIT:
        raise ValueError('stage response exceeds bound')
    sock.sendall(struct.pack('!I', len(raw))+raw)


def preload_torch():
    """Load Torch before NNSmith/CANN imports can exhaust static TLS surplus.

    Torch resolves libgomp through the configured toolchain path.  Loading it
    only after generation imports can fail on some hosts with
    ``cannot allocate memory in static TLS block`` even when the process has
    ample RSS and heap headroom.  Keep the first import in the worker process
    itself so every stage starts from a deterministic library order.
    """
    import torch
    return torch


def perform(job, device_transition=None):
    if job.get('kind') == 'ab_replay':
        # Separate seed-only stage; no legacy bundle coercion or persistence.
        allowed = {'kind', 'case', 'compiler', 'capture_dynamic_outputs'}
        if set(job) - allowed:
            raise ValueError('unknown A/B replay job fields')
        from autofusex.workloads.fuzz.nnsmith.v3.case_spec import decode
        from autofusex.workloads.fuzz.nnsmith.v3.runner import replay
        spec = decode(job['case'])
        return replay(spec.seed, compiler=job.get('compiler', 'none'),
                      capture_dynamic_outputs=job.get('capture_dynamic_outputs', False))

    from autofusex.workloads.fuzz.scheduling.artifacts import bundle_from, write_arrays, read_arrays, write_bundle
    from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
    from autofusex.execution.backends import create_backend
    from autofusex.workloads.fuzz.execution import execute
    kind = job['kind']
    if kind in {'compile', 'npu_execute'}:
        # Explicit split-stage protocol. Backends own serialization; the
        # worker never pickles a live callable or silently falls back.
        from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
        from autofusex.execution.backends import create_backend
        config = ExecutionConfig(**job['config'])
        import torch
        torch.set_num_threads(config.compile_threads)
        evaluation = EvaluationConfig(**job['evaluation'])
        adapter = create_backend(config)
        adapter.device_lease_wait = job.get('device_lease_wait', 30)
        adapter.validated_shared_case = True
        bundle = bundle_from(job['bundle'], job['directory'])
        if not getattr(adapter.capabilities, 'transferable_compilation', False):
            raise ValueError('backend does not support transferable compilation')
        if kind == 'compile':
            adapter.check(bundle, evaluation)
            prepared = adapter.prepare(bundle)
            artifact = adapter.export_compiled(prepared, job['artifact_directory'])
            return {'artifact': artifact, 'directory': job['artifact_directory'],
                    'backend': adapter.name, 'transferable': True}
        artifact = job['artifact']
        expected_kind = getattr(adapter, 'compiled_artifact_kind', lambda: None)()
        if expected_kind is None or artifact.get('kind') != expected_kind:
            raise ValueError('compiled artifact kind is incompatible with backend loader')
        adapter._split_bundle = bundle
        prepared = adapter.load_compiled(artifact, job['artifact_directory'], bundle=bundle)
        outputs, starts = [], {}
        from autofusex.execution.core_logs import capture_tail
        from autofusex.workloads.fuzz.execution import execute
        with capture_tail(forward=True):
            result = execute(bundle, adapter, evaluation, deferred=True,
                             outputs=outputs, shape_starts=starts, prepared=prepared)
        output = write_arrays(Path(job['directory']) / job['output_file'], outputs)
        return {'result': result, 'outputs': output, 'shape_starts': starts,
                'device_memory_bytes': None, 'persistent_runtime': False}
    if kind == 'generate':
        from autofusex.workloads.fuzz.generation import materialize, workload_id
        from autofusex.workloads.fuzz.generation.runtime import source_evidence
        # Broken/mismatched runtime is not a property of the generated case.
        # Fail the stage instead of silently skipping the whole campaign.
        if str(job['seed']).startswith(('A', 'B')):
            source_evidence(ab=True)
        else:
            source_evidence()
        try:
            bundle = materialize(job['seed'])
        except (ImportError, MemoryError):
            raise
        except Exception as exc:
            # A full-dialect seed can legitimately be unsatisfiable for a
            # particular NNSmith operator/shape combination.  Return a normal
            # worker response so the reusable pool is not recycled; the
            # coordinator cancels the case without creating an attempt row.
            return {'skipped': True, 'reason': 'generation_failed',
                    'error': f'{type(exc).__name__}: {exc}'[-500:]}
        if job.get('expected_workload_id') and workload_id(bundle)!=job['expected_workload_id']:
            raise ValueError('retest reproduction fingerprint mismatch')
        graph_ops = {n['op'] for n in json.loads(bundle.spec.graph_json)['nodes']}
        allowed_ops = set(job.get('ops', []))
        from autofusex.workloads.fuzz.generation.operator_catalog import matches_ops
        excluded = set(job.get('exclude_ops', []))
        if (allowed_ops and any(not matches_ops(op, allowed_ops) for op in graph_ops)) or any(matches_ops(op, excluded) for op in graph_ops):
            return {'excluded': True}
        return write_bundle(job['directory'],bundle)
    if kind == 'record':
        from autofusex.execution.storage import ResultRepository
        from autofusex.execution.storage.lifecycle import append
        from autofusex.execution.environment import collect
        result = job['result']
        if job['save']:
            ResultRepository(job['database']).save(result, environment=dict(collect(Path(job['home'])),**job.get('provenance',{})), attempt_id=job['attempt_id'])
            for name, observed in job['events'].items():
                append(job['database'], job['attempt_id'], name, observed)
        return {'saved': job['save'], 'status': result['status']}
    config = ExecutionConfig(**job['config'])
    import torch
    torch.set_num_threads(config.compile_threads)
    evaluation = EvaluationConfig(**job['evaluation'])
    is_ab = job.get('bundle') is not None and 'storage_file' not in job['bundle']
    if is_ab:
        from autofusex.workloads.fuzz.nnsmith.v3.staged_backend import StagedABAdapter
        from autofusex.workloads.fuzz.scheduling.artifacts import read_observations, write_observations
        adapter = StagedABAdapter(config)
    else:
        adapter = create_backend(config)
    adapter.device_lease_wait=job.get('device_lease_wait',30)
    adapter.validated_shared_case = True
    if job.get('compile_overlap'):
        adapter.device_transition = device_transition
    if kind == 'compare':
        import torch
        adapter.torch = torch
        read = read_observations if is_ab else read_arrays
        actual = read(job['directory'], job['outputs'])
        expected = read(job['directory'], job['reference'])
        result = job['result']
        reference_backend = job.get('reference_backend', 'cpu')
        comparison = {'reference': reference_backend, 'reference_exec_uuid': job.get('reference_exec_uuid'), 'shapes': []}
        telemetry = json.loads(result['execution']['telemetry'])
        diagnostic = json.loads(result['execution']['diagnostics'])
        for row in result['shape_results']:
            index = row['shape_index']
            if row.get('error_stage'):
                continue
            if index >= len(actual) or index >= len(expected):
                raise ValueError('missing shape output in comparison artifacts')
            start = time.monotonic_ns()
            if evaluation.correctness:
                passed = adapter.compare(actual[index], expected[index])
                row['correctness'] = 'pass' if passed else 'fail'
                values = adapter.diagnose_accuracy(actual[index], expected[index])
                comparison['shapes'].append(dict(shape_index=index, passed=passed, metrics=values))
                if not passed or reference_backend != 'cpu':
                    diagnostic['shapes'][str(index)] = dict(values,
                        cpu_pass=passed if reference_backend == 'cpu' else diagnostic['shapes'].get(str(index), {}).get('cpu_pass', True),
                        secondary_used=reference_backend != 'cpu', basis=reference_backend,
                        **({'secondary_pass': passed} if reference_backend != 'cpu' else {}))
            metrics = telemetry['shapes'][str(index)]
            metrics['correctness'] = time.monotonic_ns()-start
            metrics['shape_processing'] = time.monotonic_ns()-job['shape_starts'][str(index)]
        if result['shape_results']:
            result['status'] = 'error' if any(r.get('error_stage') for r in result['shape_results']) else ('fail' if any(r['correctness']=='fail' for r in result['shape_results']) else 'ok')
        comparison['passed'] = bool(comparison['shapes']) and all(x['passed'] for x in comparison['shapes'])
        evidence = diagnostic.setdefault('accuracy_evidence', {'version': 1, 'policy': 'strict-v1', 'comparisons': []})
        evidence['comparisons'].append(comparison)
        evidence['final_basis'] = reference_backend
        result['execution']['telemetry'] = json.dumps(telemetry)
        result['execution']['diagnostics'] = json.dumps(diagnostic)
        return {'result': result}
    bundle = bundle_from(job['bundle'],job['directory'])
    outputs, starts = [], {}
    persistent_runtime = adapter.capabilities.persistent_runtime
    from autofusex.execution.core_logs import capture_tail
    # The reference is evaluated exactly once. Its CPU row is not_checked:
    # executing the same eager graph twice is not independent validation.
    # Target backends consume this artifact in the compare stage.
    coverage = None
    if kind == 'first_call_combined' and config.backend in {'af-mlir', 'af-legacy'}:
        from autofusex.execution.backends.autofuse_coverage import observe_autofuse
        coverage_context = observe_autofuse()
    else:
        from contextlib import nullcontext
        coverage_context = nullcontext(None)
    with coverage_context as coverage:
        with capture_tail(forward=True) as log:
            result = execute(bundle, adapter, evaluation, deferred=True, outputs=outputs, shape_starts=starts)
    if coverage and coverage.ascir_sources:
        result['execution']['ascir_sources'] = json.dumps(coverage.ascir_sources)
    if result['status'] in {'error','unsupported'} and log():
        diag = json.loads(result['execution']['diagnostics']); diag['error'] = log()
        result['execution']['diagnostics'] = json.dumps(diag)
    write = write_observations if is_ab else write_arrays
    artifact = write(Path(job['directory'])/job['output_file'], outputs)
    # execute finally closes the physical lease only after all .cpu() transfers.
    # Drop callable/tensors and compiler state before publishing availability.
    compile_observations = getattr(adapter, 'compile_observations', [])
    del outputs, adapter, bundle
    import torch
    if hasattr(torch, '_dynamo'):
        torch._dynamo.reset()
    gc.collect()
    device_memory = None
    if config.device != 'cpu' and torch.npu.is_initialized():
        torch.npu.synchronize(config.device)
        # execute() restores the caller's device; clear the leased card's cache.
        with torch.npu.device(config.device):
            torch.npu.empty_cache()
        device_memory = int(torch.npu.memory_allocated(config.device))
        peak=int(torch.npu.max_memory_allocated(config.device))
        if job.get('device_budget_bytes') and peak>job['device_budget_bytes']:
            raise ValueError('device memory budget exceeded')
    no_coverage = bool(coverage and coverage.no_coverage)
    if coverage:
        diagnostic = json.loads(result['execution']['diagnostics'])
        diagnostic['autofuse_coverage'] = {'installed': coverage.installed,
                                           'no_coverage': coverage.no_coverage,
                                           'candidates': coverage.candidates,
                                           'scheduler_codegen_entered': coverage.scheduler_codegen_entered,
                                           'scheduler_codegen_succeeded': coverage.scheduler_codegen_succeeded,
                                           'codegen_succeeded': coverage.codegen_succeeded,
                                           'events': coverage.events}
        result['execution']['diagnostics'] = json.dumps(diagnostic)
        if no_coverage:
            from autofusex.execution.environment import collect
            result['coverage_evidence'] = {'backend': config.backend, 'environment': collect(),
                'autofuse_coverage': diagnostic['autofuse_coverage'], 'error': log()}
    return {'result': result, 'outputs': artifact, 'shape_starts': starts, 'device_memory_bytes': device_memory,
            'compile_observations': compile_observations,
            'persistent_runtime': persistent_runtime,
            'case_skipped': (kind == 'reference' and result['status'] in {'error', 'unsupported'}) or no_coverage,
            'skip_reason': 'no_autofuse_coverage' if no_coverage else None}


def main(fd):
    import faulthandler
    # Keep this before NNSmith and backend imports. The reusable worker may run
    # generation/reference first, and Torch must already own its static TLS.
    preload_torch()
    # capture_tail redirects fd 2 during native execution. Keep a dedicated
    # descriptor to the parent so a crash stack survives helper termination.
    crash_log = os.fdopen(os.dup(2), 'w')
    faulthandler.enable(file=crash_log, all_threads=True)
    sock = socket.socket(fileno=int(fd))
    count = 0
    while True:
        try:
            job = receive(sock)
        except EOFError:
            return
        started = time.monotonic_ns()
        try:
            def transition(event):
                send(sock, {'event': event})
                if receive(sock) != {'granted': event}:
                    raise RuntimeError('invalid device transition acknowledgement')
            with job_log(job.get('log_path'), crash_log):
                result = perform(job, transition)
            response = {'ok': True, 'value': result}
        except Exception as exc:
            from autofusex.execution.failure_details import excerpt
            response = {'ok': False, 'error': excerpt(exc)}
        response.update(started=started, finished=time.monotonic_ns(), worker_pid=os.getpid(), temperature='cold' if count==0 else 'warm')
        count += 1
        send(sock, response)


@contextmanager
def job_log(path, crash_log):
    """Write native output and fatal stacks directly to a durable case file."""
    if not path:
        yield
        return
    import faulthandler
    from autofusex.client.cleanup import case_log_lease
    directory = Path(path).parent
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(case_log_lease(directory))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        output = stack.enter_context(os.fdopen(fd, 'a'))
        sys.stdout.flush(); sys.stderr.flush()
        saved = [os.dup(n) for n in (1, 2)]
        try:
            for n in (1, 2):
                os.dup2(output.fileno(), n)
            faulthandler.enable(file=output, all_threads=True)
            yield
        except BaseException:
            import traceback
            traceback.print_exc(file=output)
            raise
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            faulthandler.enable(file=crash_log, all_threads=True)
            for n, original in zip((1, 2), saved):
                os.dup2(original, n)
                os.close(original)


if __name__ == '__main__':
    main(sys.argv[1])
