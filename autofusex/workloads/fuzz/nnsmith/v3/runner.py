"""Callable local A/B execution interface for CLI and worker integration."""
import json
from .seed import ABSeed


def replay(token, *, compiler='none', capture_dynamic_outputs=False):
    if compiler not in {'none', 'eager', 'inductor'}:
        raise ValueError('unsupported A/B compiler')
    if type(capture_dynamic_outputs) is not bool:
        raise ValueError('capture_dynamic_outputs must be boolean')
    seed = ABSeed.parse(token)
    import torch
    from .graph_gen import generate
    from .execution import run, observe
    from .compiler import compile_graph
    from .local_audit import finite, classify_generation_failure
    from .evidence import runtime_evidence
    try:
        original = generate(seed)
    except (RuntimeError, TypeError) as exc:
        reason = classify_generation_failure(exc, 'generation')
        if not reason:
            raise
        return {'seed': str(seed), 'status': 'unavailable', 'phase': 'generation',
                'device': 'cpu', 'torch': torch.__version__, 'compiler': compiler,
                'capture_dynamic_outputs': capture_dynamic_outputs, 'uploaded': False,
                'unavailable_reason': reason, 'error_type': type(exc).__name__,
                'shape_results': [], 'runtime': runtime_evidence()}
    # A failure rebuilding an already generated graph is a replay failure,
    # even if its message resembles a missing kernel.
    rebuilt = generate(str(seed))
    from .alias_signature import signature, check_compiled_aliases
    if signature(original.shape_samples) != signature(rebuilt.shape_samples):
        raise ValueError('input alias topology reconstruction mismatch')
    if original.graph.to_dict() != rebuilt.graph.to_dict() or original.outputs != rebuilt.outputs:
        raise ValueError('graph reconstruction mismatch')
    torch.testing.assert_close(original.shape_samples, rebuilt.shape_samples, rtol=0, atol=0, equal_nan=True)
    reference, actual = original.materialize(), rebuilt.materialize()
    compiled = compile_graph(actual, backend=compiler, dynamic=seed.dynamic, capture_dynamic_outputs=capture_dynamic_outputs) if compiler != 'none' else None
    from .validation import budgeted_interpreter, preflight_budget, check_value_budget
    budget = json.loads(seed.payload)['sampling']['max_elem_per_tensor']
    checked_reference = budgeted_interpreter(reference, budget)
    checked_actual = budgeted_interpreter(actual, budget)
    if not original.shape_samples or len(original.shape_samples) != len(rebuilt.shape_samples):
        raise ValueError('invalid replay shape sample count')
    results = []
    for index, (sample, replay_sample) in enumerate(zip(original.shape_samples, rebuilt.shape_samples)):
        preflight = preflight_budget(reference, sample, budget)
        check_value_budget(replay_sample, budget)
        reference_state, replay_state = {}, {}
        expected = run(seed, observe(checked_reference, reference_state), sample)
        observed = run(seed, observe(checked_actual, replay_state), replay_sample)
        check_value_budget(observed, budget)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0, equal_nan=True)
        if signature(expected) != signature(observed):
            raise ValueError('output alias topology replay mismatch')
        if reference_state['topology'] != replay_state['topology']:
            raise ValueError('input-output alias topology replay mismatch')
        torch.testing.assert_close(reference_state['inputs_after'], replay_state['inputs_after'],
                                   rtol=0, atol=0, equal_nan=True)
        is_finite = (finite(sample) and finite(expected) and finite(observed)
                     and finite(reference_state['inputs_after']) and finite(replay_state['inputs_after']))
        compiled_verified = False
        if compiled is not None:
            compiled_state = {}
            compiled_result = run(seed, observe(compiled, compiled_state), replay_sample)
            check_value_budget(compiled_result, budget)
            torch.testing.assert_close(compiled_result, expected, equal_nan=True)
            torch.testing.assert_close(compiled_state['inputs_after'], reference_state['inputs_after'], equal_nan=True)
            check_compiled_aliases(reference_state['topology'], compiled_state['topology'])
            is_finite &= finite(compiled_result) and finite(compiled_state['inputs_after'])
            compiled_verified = True
        results.append({'sample': index, 'passed': is_finite, 'replay_verified': True,
                        'compiled_verified': compiled_verified, 'compiled_state_verified': compiled_verified, 'finite': is_finite,
                        'state_replay_verified': True, 'alias_replay_verified': True,
                        'budget_preflight': preflight})
    status = 'passed' if all(r['finite'] for r in results) else 'nonfinite'
    from .case_spec import describe
    return {'seed': str(seed), 'status': status, 'device': 'cpu',
            'torch': torch.__version__, 'compiler': compiler,
            'capture_dynamic_outputs': capture_dynamic_outputs,
            'nodes': len(original.graph.nodes), 'reused_inputs': original.reused_inputs,
            'rejected_connections': getattr(original, 'rejected_connections', []),
            'shape_results': results, 'uploaded': False,
            'runtime': runtime_evidence(), 'graph': describe(original)}
