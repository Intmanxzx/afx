"""Local-only multi-node generation, replay and optional compiler fuzzing."""
import argparse
import copy
import json
from pathlib import Path
import traceback
from autofusex.contracts.profile import DEFAULT_PROFILE_CODE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--cases', type=int, default=100)
    parser.add_argument('--nodes', type=int, default=8)
    parser.add_argument('--targets', nargs='*', default=[])
    parser.add_argument('--compile', choices=['none', 'eager', 'inductor'], default='none')
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--capture-dynamic-outputs', action='store_true')
    parser.add_argument('--sampling', default='{}',
                        help='SamplingConfig JSON overrides, embedded in generated seeds')
    parser.add_argument('--seed', help='Replay one complete A/B seed; generation options are ignored')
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

    if args.cases < 1: parser.error('cases must be positive')
    import torch
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    # Keep the campaign dimensions small, but do not silently narrow the
    # semantic dtype catalog: all approved dtype domains are the A/B default.
    # Callers can request float32/mixed explicitly through --sampling.
    config_values = dict(dim_min=1 if args.dynamic else 2, dim_max=32 if args.dynamic else 4,
                         max_nodes=args.nodes, max_elem_per_tensor=4096)
    if not args.seed:
        try:
            overrides = json.loads(args.sampling)
            if not isinstance(overrides, dict):
                raise ValueError('expected a JSON object')
            config_values.update(overrides)
            config = SamplingConfig(**config_values)
        except (ValueError, TypeError) as exc:
            parser.error('invalid --sampling: ' + str(exc))
    from .seed import ABSeed
    from .graph_gen import generate
    from .local_audit import finite, classify_generation_failure
    from .execution import run, observe
    from .compiler import compile_graph
    from .validation import budgeted_interpreter, preflight_budget, check_value_budget
    from .evidence import runtime_evidence
    evidence = runtime_evidence()
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    counts = {'passed': 0, 'nonfinite': 0, 'failed': 0, 'unavailable': 0, 'connected_graphs': 0}
    with path.open('w') as output:
        for number in range(1 if args.seed else args.cases):
            seed = (ABSeed.parse(args.seed) if args.seed else
                    ABSeed.create(number, dynamic=args.dynamic, sampling=config,
                                  profile_code=DEFAULT_PROFILE_CODE, targets=args.targets,
                                  distributions=policies))
            row = {'seed': str(seed), 'torch': torch.__version__, 'compiler': args.compile, 'runtime': evidence, 'capture_dynamic_outputs': args.capture_dynamic_outputs}
            phase, sample_index = 'generation', None
            try:
                original = generate(seed)
                row.update(targets=[n.target for n in original.graph.nodes],
                           nodes=len(original.graph.nodes), reused_inputs=original.reused_inputs,
                           rejected_connections=getattr(original, 'rejected_connections', []))
                phase = 'reconstruction'
                restored = generate(str(seed))
                from .alias_signature import signature, check_compiled_aliases
                if signature(original.shape_samples) != signature(restored.shape_samples):
                    raise ValueError('input alias topology reconstruction mismatch')
                assert original.graph.to_dict() == restored.graph.to_dict()
                assert original.outputs == restored.outputs
                torch.testing.assert_close(original.inputs, restored.inputs, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(original.shape_samples, restored.shape_samples, rtol=0, atol=0, equal_nan=True)
                phase = 'materialization'
                reference, replay = original.materialize(), restored.materialize()
                checked_reference = budgeted_interpreter(reference, json.loads(seed.payload)['sampling']['max_elem_per_tensor'])
                budget = json.loads(seed.payload)['sampling']['max_elem_per_tensor']
                checked_replay = budgeted_interpreter(replay, budget)
                if not original.shape_samples or len(original.shape_samples) != len(restored.shape_samples):
                    raise ValueError('invalid replay shape sample count')
                phase = 'compile_setup'
                compiled = compile_graph(replay, backend=args.compile, dynamic=seed.dynamic, capture_dynamic_outputs=args.capture_dynamic_outputs) if args.compile != 'none' else None
                all_finite = True
                row['budget_preflight'] = []
                for sample_index, (inputs, replay_inputs) in enumerate(zip(original.shape_samples, restored.shape_samples)):
                    phase = 'budget_preflight'
                    row['budget_preflight'].append(preflight_budget(reference, inputs, json.loads(seed.payload)['sampling']['max_elem_per_tensor']))
                    phase = 'eager_execution'
                    reference_state, replay_state = {}, {}
                    expected = run(seed, observe(checked_reference, reference_state), inputs)
                    phase = 'replay_execution'
                    actual = run(seed, observe(checked_replay, replay_state), replay_inputs)
                    phase = 'replay_comparison'
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                    if signature(expected) != signature(actual):
                        raise ValueError('output alias topology replay mismatch')
                    if reference_state['topology'] != replay_state['topology']:
                        raise ValueError('input-output alias topology replay mismatch')
                    torch.testing.assert_close(reference_state['inputs_after'], replay_state['inputs_after'],
                                               rtol=0, atol=0, equal_nan=True)
                    if compiled is not None:
                        phase = 'compiled_execution'
                        compiled_state = {}
                        compiled_result = run(seed, observe(compiled, compiled_state), replay_inputs)
                        check_value_budget(compiled_result, budget, location='compiled_output')
                        phase = 'compiled_comparison'
                        torch.testing.assert_close(compiled_result, expected, equal_nan=True)
                        torch.testing.assert_close(compiled_state['inputs_after'], reference_state['inputs_after'], equal_nan=True)
                        check_compiled_aliases(reference_state['topology'], compiled_state['topology'])
                        all_finite &= finite(compiled_result) and finite(compiled_state['inputs_after'])
                    all_finite &= finite(inputs) and finite(expected) and finite(actual)
                    all_finite &= finite(reference_state['inputs_after']) and finite(replay_state['inputs_after'])
                status = 'passed' if all_finite else 'nonfinite'
                row.update(status=status, replay_verified=True, finite_output=all_finite, shape_samples=len(original.shape_samples), nodes=len(original.graph.nodes), reused_inputs=original.reused_inputs)
                counts[status] += 1
                counts['connected_graphs'] += int(original.reused_inputs > 0)
            except Exception as exc:
                reason = classify_generation_failure(exc, phase)
                status = 'unavailable' if reason else 'failed'
                row.update(status=status, phase=phase, sample_index=sample_index, error=traceback.format_exc())
                if reason:
                    row['unavailable_reason'] = reason
                counts[status] += 1
            output.write(json.dumps(row) + chr(10)); output.flush()
    print(counts)
    return int(any(counts[key] for key in ('failed', 'nonfinite', 'unavailable')))


if __name__ == '__main__':
    raise SystemExit(main())
