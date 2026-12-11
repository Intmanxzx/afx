"""Bounded seed-only exchange; decoding imports no Torch and executes no graph."""
from dataclasses import dataclass
import hashlib
import json
from .seed import ABSeed, canonical, MAX_PAYLOAD_BYTES

MAX_CASE_BYTES = 2 * MAX_PAYLOAD_BYTES + 128


@dataclass(frozen=True)
class ABCaseSpec:
    seed: ABSeed

    def __post_init__(self):
        if not isinstance(self.seed, ABSeed):
            raise TypeError('A/B case requires an ABSeed')

    @property
    def case_id(self):
        # Seed identity, not a cross-runtime numerical equivalence claim.
        return hashlib.sha256(_envelope(self.seed.identity_token).encode()).hexdigest()

    def rebuild(self):
        from .graph_gen import generate
        return generate(self.seed)


def _envelope(token):
    return canonical(dict(dialect='nnsmith-aten/ab', version=1, seed=token))


def encode(spec):
    if not isinstance(spec, ABCaseSpec):
        raise TypeError('expected A/B case specification')
    raw = _envelope(str(spec.seed))
    if len(raw.encode()) > MAX_CASE_BYTES:
        raise ValueError('A/B case specification exceeds limit')
    return raw


def decode(raw):
    if not isinstance(raw, str) or len(raw.encode()) > MAX_CASE_BYTES:
        raise ValueError('A/B case specification exceeds limit')
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('duplicate A/B case field')
            value[key] = item
        return value
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict) or set(value) != {'dialect', 'version', 'seed'}:
        raise ValueError('invalid A/B case fields')
    if value['dialect'] != 'nnsmith-aten/ab' or type(value['version']) is not int or value['version'] != 1:
        raise ValueError('unsupported A/B case dialect or version')
    if not isinstance(value['seed'], str):
        raise ValueError('A/B case seed must be a string')
    return ABCaseSpec(ABSeed.parse(value['seed']))


def describe(generated):
    from autofusex.workloads.fuzz.nnsmith.operator_metadata import operators
    from .profiles import get_profile
    by_target = {op.target: op for op in operators(get_profile(generated.seed.profile_code).catalog_version)}
    nodes = []
    for index, node in enumerate(generated.graph.nodes):
        row = dict(index=index, target=node.target, inputs=list(node.inputs), outputs=list(node.outputs))
        if node.target == 'prim.ListConstruct':
            row['kind'] = 'container'
        else:
            op = by_target[node.target]
            row.update(kind='operator', display_name=op.display_name, category=op.category)
        nodes.append(row)
    return dict(case_id=ABCaseSpec(generated.seed).case_id, seed=str(generated.seed),
                dynamic=generated.seed.dynamic, nodes=nodes,
                shape_samples=len(generated.shape_samples), reused_inputs=generated.reused_inputs)
