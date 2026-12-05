"""Local-only direct operator audit. No scheduler, server or upload imports."""
import argparse
import copy
import json
from pathlib import Path
import traceback
import math


def finite(value):
    import torch
    if isinstance(value, torch.Tensor):
        if value.is_quantized: value = value.dequantize()
        if value.layout == torch.sparse_coo:
            value = value.coalesce().values()
        elif value.layout in {torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc}:
            value = value.values()
        if str(value.dtype).startswith('torch.float8_'):
            value = value.float()  # CPU lacks isfinite kernels for float8.
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    if isinstance(value, complex):
        return math.isfinite(value.real) and math.isfinite(value.imag)
    return not isinstance(value, float) or math.isfinite(value)


def input_signature(value):
    """Describe actual tested domains without serializing tensor contents."""
    import torch
    if isinstance(value, torch.Tensor):
        result = dict(kind='tensor', dtype=str(value.dtype), shape=list(value.shape),
                      layout=str(value.layout), device=str(value.device))
        if value.layout == torch.strided:
            result.update(stride=list(value.stride()), storage_offset=value.storage_offset())
        return result
    if isinstance(value, (list, tuple)):
        return dict(kind=type(value).__name__, elements=[input_signature(v) for v in value])
    if isinstance(value, dict):
        return {str(k): input_signature(v) for k, v in value.items()}
    return dict(kind=type(value).__name__, value=repr(value))


def classify_generation_failure(exc, phase):
    """Separate proven local backend gaps from generator/replay failures."""
    if phase != 'generation':
        return None
    text = str(exc)
    # PyTorch's dtype-specific CPU stub, distinct from a missing recipe or
    # a compiler/replay failure. Match the actual dispatch diagnostic only.
    import re
    if isinstance(exc, NotImplementedError) and re.fullmatch(
            '"[A-Za-z0-9_]+_cpu" not implemented for \'[A-Za-z0-9_]+\'', text):
        return 'local CPU/Meta dispatch unavailable: ' + text
    markers = ("Could not run 'aten::", "no fake impl or Meta kernel registered",
               "attempted to run this operator with Meta tensors",
               "Unsupported datatype for", "meta_mm() takes",
               "torch.dtype' and 'FakeTensor", "FakeTensor' and 'torch.dtype")
    if any(marker in text for marker in markers):
        return 'local CPU/Meta dispatch unavailable: ' + text[:300]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--dynamic', action='store_true',
                        help='audit one deterministic same-graph dynamic-shape campaign per target')
    parser.add_argument('--targets', nargs='+', help='Audit only these approved ATen overloads')
    parser.add_argument('--sampling', default='{}',
                        help='SamplingConfig JSON overrides, embedded in every replay seed')
    parser.add_argument('--distributions', default='{}', help='JSON generator policies embedded in each seed')
    args = parser.parse_args()
    from .distributions import Distribution
    try:
        raw_policies = json.loads(args.distributions)
        if not isinstance(raw_policies, dict):
            raise ValueError('expected policy object')
        policies = {name: Distribution.from_dict(value) for name, value in raw_policies.items()}
    except (ValueError, TypeError) as exc:
        parser.error('invalid --distributions: ' + str(exc))

    if args.seeds < 1:
        parser.error('--seeds must be positive')
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    try:
        sampling = SamplingConfig(**json.loads(args.sampling))
    except (ValueError, TypeError) as exc:
        parser.error('invalid --sampling: ' + str(exc))
    import torch
    from nnsmith.stateful_torch import materialize_fx
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import OPERATORS
    targets = {op.target for op in OPERATORS} if args.targets is None else set(args.targets)
    unknown = targets.difference(op.target for op in OPERATORS)
    if unknown:
        parser.error('unknown audit targets: ' + ', '.join(sorted(unknown)))
    from .seed import ABSeed
    from .registry import family_for, make_case
    from .graph_gen import generate as generate_graph
    from .execution import run, observe
    from .evidence import runtime_evidence
    evidence = runtime_evidence()
    rows = []
    for op in OPERATORS:
        if op.target not in targets:
            continue
        row = {'target': op.target, 'status': 'missing_family', 'cases': []}
        family = family_for(op.target)
        if family:
            build = make_case
            for number in range(args.seeds):
                seed = ABSeed.create(number, dynamic=args.dynamic, sampling=sampling,
                                     targets=[op.target], distributions=policies)
                case = {'seed': str(seed)}
                phase = 'generation'
                try:
                    if args.dynamic:
                        generated = generate_graph(seed)
                        phase = 'reconstruction'
                        rebuilt = generate_graph(str(seed))
                        from .alias_signature import signature
                        if generated.graph.to_dict() != rebuilt.graph.to_dict():
                            raise AssertionError('dynamic graph reconstruction mismatch')
                        if generated.outputs != rebuilt.outputs or len(generated.shape_samples) != len(rebuilt.shape_samples):
                            raise AssertionError('dynamic output/sample reconstruction mismatch')
                        torch.testing.assert_close(generated.inputs, rebuilt.inputs, rtol=0, atol=0, equal_nan=True)
                        for original_sample, replay_sample in zip(generated.shape_samples, rebuilt.shape_samples):
                            if signature(original_sample) != signature(replay_sample):
                                raise AssertionError('dynamic input alias topology reconstruction mismatch')
                            torch.testing.assert_close(original_sample, replay_sample, rtol=0, atol=0, equal_nan=True)
                        phase = 'materialization'
                        function = materialize_fx(generated.graph, generated.outputs)
                        replay_function = materialize_fx(rebuilt.graph, rebuilt.outputs)
                        all_finite = True
                        sample_results = []
                        for index, (original_sample, replay_sample) in enumerate(
                                zip(generated.shape_samples, rebuilt.shape_samples)):
                            phase = 'execution'
                            reference_state, replay_state = {}, {}
                            result = run(seed, observe(function, reference_state), original_sample)
                            replay = run(seed, observe(replay_function, replay_state), replay_sample)
                            phase = 'replay_comparison'
                            torch.testing.assert_close(result, replay, rtol=0, atol=0, equal_nan=True)
                            if signature(result) != signature(replay):
                                raise AssertionError('dynamic output alias topology replay mismatch')
                            if reference_state['topology'] != replay_state['topology']:
                                raise AssertionError('dynamic input-output alias topology replay mismatch')
                            torch.testing.assert_close(reference_state['inputs_after'], replay_state['inputs_after'],
                                                       rtol=0, atol=0, equal_nan=True)
                            finite_sample = (finite(original_sample) and finite(result) and finite(replay) and
                                             finite(reference_state['inputs_after']) and finite(replay_state['inputs_after']))
                            all_finite &= finite_sample
                            sample_results.append({'index': index, 'finite': finite_sample,
                                                   'input_signature': input_signature(original_sample)})
                        case.update(status='passed' if all_finite else 'nonfinite',
                                    replay_verified=True, dynamic=True,
                                    shape_samples=len(generated.shape_samples),
                                    finite_output=all_finite, samples=sample_results,
                                    nodes=len(generated.graph.nodes),
                                    reused_inputs=generated.reused_inputs)
                        row['cases'].append(case)
                        continue
                    graph, inputs, outputs = build(seed, op.target)
                    case['input_signature'] = input_signature(inputs)
                    case['parameter_bindings'] = [node.attributes.get('bindings', {}) for node in graph.nodes]
                    case['budget_preflight'] = [node.attributes.get('budget_preflight', {'status': 'not_recorded'}) for node in graph.nodes]
                    phase = 'reconstruction'
                    rebuilt, replay_inputs, replay_outputs = build(ABSeed.parse(str(seed)), op.target)
                    from .alias_signature import signature
                    if signature(inputs) != signature(replay_inputs):
                        raise AssertionError('input alias topology reconstruction mismatch')
                    if graph.to_dict() != rebuilt.to_dict() or outputs != replay_outputs:
                        raise AssertionError('seed reconstruction mismatch')
                    torch.testing.assert_close(inputs, replay_inputs, rtol=0, atol=0, equal_nan=True)
                    phase = 'materialization'
                    function = materialize_fx(graph, outputs)
                    phase = 'execution'
                    reference_state, replay_state = {}, {}
                    result = run(seed, observe(function, reference_state), inputs)
                    phase = 'replay_comparison'
                    replay = run(seed, observe(materialize_fx(rebuilt, replay_outputs), replay_state), replay_inputs)
                    torch.testing.assert_close(result, replay, rtol=0, atol=0, equal_nan=True)
                    if signature(result) != signature(replay):
                        raise AssertionError('output alias topology replay mismatch')
                    if reference_state['topology'] != replay_state['topology']:
                        raise AssertionError('input-output alias topology replay mismatch')
                    torch.testing.assert_close(reference_state['inputs_after'], replay_state['inputs_after'],
                                               rtol=0, atol=0, equal_nan=True)
                    phase = 'finite_validation'
                    finite_input = finite(inputs)
                    finite_output = (finite(result) and finite(replay) and
                                     finite(reference_state['inputs_after']) and finite(replay_state['inputs_after']))
                    case.update(status='passed' if finite_input and finite_output else 'nonfinite',
                                replay_verified=True, finite_input=finite_input,
                                state_replay_verified=True, alias_replay_verified=True,
                                finite_output=finite_output, result=repr(result))
                except Exception as exc:
                    failure_trace = traceback.format_exc()
                    unavailable_reason = classify_generation_failure(exc, phase)
                    case.update(status='unavailable' if unavailable_reason else 'failed', phase=phase,
                                 error_type=type(exc).__name__, error=failure_trace)
                    if unavailable_reason:
                        case['unavailable_reason'] = unavailable_reason
                row['cases'].append(case)
            states = {c['status'] for c in row['cases']}
            row['status'] = 'failed' if 'failed' in states else 'nonfinite' if 'nonfinite' in states else 'passed'
            if 'failed' not in states and 'nonfinite' not in states and 'unavailable' in states:
                row['status'] = 'unavailable'
        rows.append(row)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'torch': torch.__version__, 'device': 'cpu', 'runtime': evidence,
                                'scope': ('single-target B graphs: CPU eager shape variants and seed reconstruction' if args.dynamic else
                                          'direct family FX eager and seed reconstruction; not full random graphs'),
                                'rows': rows}, indent=2))
    from collections import Counter
    print(dict(Counter(row['status'] for row in rows)))
    return int(any(row['status'] != 'passed' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
