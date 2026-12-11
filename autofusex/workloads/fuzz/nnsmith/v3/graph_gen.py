"""Seed-only deterministic typed graph composition; never skip missing rules."""
import json
import copy
from dataclasses import dataclass, field
from .seed import ABSeed, canonical
from .registry import make_case
from autofusex.contracts.profile import LEGACY_PROFILE_CODE


@dataclass
class GeneratedGraph:
    seed: ABSeed
    graph: object
    inputs: tuple
    outputs: tuple
    reused_inputs: int
    shape_samples: tuple = ()
    rejected_connections: list = field(default_factory=list)

    def materialize(self):
        from nnsmith.stateful_torch import materialize_fx
        return materialize_fx(self.graph, self.outputs)


def generate(token):
    from nnsmith.stateful import StatefulGraph
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators
    from .profiles import get_profile
    seed = ABSeed.parse(token)
    data = json.loads(seed.payload)
    profile = get_profile(seed.profile_code)
    legacy_selection = seed.profile_code == LEGACY_PROFILE_CODE
    if legacy_selection:
        targets = data['targets'] or [op.target for op in operators(data['catalog'])]
    else:
        targets = data['targets'] or list(profile.candidates())
        if data['targets']:
            by_target = {op.target: op for op in operators(data['catalog'])}
            targets = [by_target[target] for target in data['targets']]
    rng = seed.rng('graph/topology')
    maximum = data['sampling']['max_nodes']
    count = seed.policy('node_count').choose(rng, range(1, maximum + 1), boundaries=(1, maximum))
    graph = StatefulGraph()
    input_values, leaves = {}, []
    reused = 0
    rejected = []
    for index in range(count):
        if legacy_selection:
            target = seed.policy('operator').choose(rng, targets,
                                                    boundaries=(targets[0], targets[-1]))
        else:
            target = profile.choose_target(seed, f'node/{index}/operator', targets,
                                           explicit=bool(data['targets']))
        child = dict(data, random_seed=seed.rng(f'node/{index}/seed').getrandbits(64), targets=[target])
        # Earlier scalar-only fragments do not supply a dynamic tensor axis.
        # The first actual tensor split must still reserve a non-section axis.
        need_axis = seed.dynamic and not any(graph.values[n].type.kind == 'tensor' for n in graph.inputs)
        options = dict(dynamic_sizes=True, reserve_dynamic_axis=need_axis) if seed.dynamic else {}
        scalar_types = {graph.values[n].type.dtype for n in leaves if graph.values[n].type.kind == 'scalar'}
        if scalar_types:
            options['scalar_types'] = scalar_types
        fragment, inputs, outputs = make_case(ABSeed(False, canonical(child), profile_code=seed.profile_code), target, **options)
        bindings = {}
        for name in fragment.inputs:
            value = fragment.values[name]
            candidates = [n for n in leaves if graph.values[n].type == value.type
                          and len(graph.values[n].aliases) == len(value.aliases)
                          and (graph.values[n].container_alias is None) == (value.container_alias is None)]
            shared = any(set(value.aliases) & set(fragment.values[other].aliases)
                         for other in fragment.inputs if other != name)
            if candidates and not shared and seed.policy('connect').choose(
                    rng, (False, True), boundaries=(False, True)):
                bindings[name] = rng.choice(candidates)
        if bindings:
            # Type equality does not establish value-domain legality (indices,
            # split sizes, probabilities, etc.). Validate on isolated storage.
            candidate = copy.deepcopy(graph)
            candidate_names = candidate.extend(fragment, f'n{index}_', bindings)
            candidate_inputs = dict(input_values)
            for name, value in zip(fragment.inputs, inputs):
                if name not in bindings:
                    candidate_inputs[candidate_names[name]] = value
            candidate_outputs = [n for n in leaves if n not in set(bindings.values())]
            candidate_outputs.extend(candidate_names[n] for n in outputs)
            try:
                _validate_composition(seed, candidate, candidate_inputs, candidate_outputs)
            except (RuntimeError, ValueError, IndexError) as exc:
                # Prove the unconnected graph succeeds before attributing an
                # error to composition. Do not swallow a broken base recipe.
                baseline = copy.deepcopy(graph)
                baseline_names = baseline.extend(fragment, f'n{index}_')
                baseline_inputs = dict(input_values)
                baseline_inputs.update((baseline_names[n], v) for n, v in zip(fragment.inputs, inputs))
                _validate_composition(seed, baseline, baseline_inputs,
                                      leaves + [baseline_names[n] for n in outputs])
                rejected.append({'node': index, 'target': target,
                                 'bindings': dict(bindings), 'error_type': type(exc).__name__})
                bindings = {}
        names = graph.extend(fragment, f'n{index}_', bindings)
        for name, value in zip(fragment.inputs, inputs):
            if name not in bindings: input_values[names[name]] = value
        reused += len(bindings)
        leaves = [name for name in leaves if name not in set(bindings.values())]
        leaves.extend(names[name] for name in outputs)
    # When a sampled B graph contains only scalar math, the target calls
    # have no extent to vary. Keep their results observable AND connect one
    # to a real dynamic tensor operand. This support node is not an extra
    # random target draw (like the initialization after quantized empty).
    if seed.dynamic and graph.inputs and all(graph.values[n].type.kind == 'scalar' or
                            (graph.values[n].type.kind == 'list' and
                             all(e.kind == 'scalar' for e in graph.values[n].type.elements))
                            for n in graph.inputs):
        scalar_leaves = [n for n in leaves if graph.values[n].type.kind == 'scalar']
        if scalar_leaves:
            source = seed.rng('dynamic/scalar_consumer/source').choice(scalar_leaves)
            kind = graph.values[source].type.dtype
            target = 'aten.mul.Scalar'
            child = dict(data, random_seed=seed.rng('dynamic/scalar_consumer/seed').getrandbits(64), targets=[target])
            fragment, values, outputs = make_case(ABSeed(False, canonical(child), profile_code=seed.profile_code), target,
                                                  scalar_types={kind}, dynamic_sizes=True)
            node, = fragment.nodes
            operand = node.inputs[node.attributes['bindings']['other']['input']]
            names = graph.extend(fragment, 'dynamic_consumer_', {operand:source})
            for name, value in zip(fragment.inputs, values):
                if name != operand:
                    input_values[names[name]] = value
            leaves.extend(names[n] for n in outputs)
            reused += 1
    result = GeneratedGraph(seed, graph, tuple(input_values[n] for n in graph.inputs), tuple(leaves), reused)
    result.rejected_connections = rejected
    if seed.dynamic:
        from .dynamic import variants
        result.shape_samples = variants(result)
    else:
        result.shape_samples = (result.inputs,)
    return result


def _validate_composition(seed, graph, input_values, outputs):
    from nnsmith.stateful_torch import materialize_fx
    from .execution import run
    from .validation import budgeted_interpreter, preflight_budget
    budget = json.loads(seed.payload)['sampling']['max_elem_per_tensor']
    module = materialize_fx(graph, tuple(outputs))
    inputs = tuple(input_values[n] for n in graph.inputs)
    preflight_budget(module, inputs, budget)
    actual = run(seed, budgeted_interpreter(module, budget), inputs)
    from .tensor_family import value_type
    for name, value in zip(outputs, actual):
        declared = graph.values[name].type
        observed = value_type(value)
        # Python lists carry no schema annotation. Keep the declared element
        # annotation while comparing the actual kind, arity and member types.
        if observed.kind == declared.kind == 'list':
            from dataclasses import replace
            observed = replace(observed, element_type=declared.element_type)
        if observed != declared:
            raise ValueError('composition changed declared output type: ' + name)
