"""A/B case adapter for the managed pipeline. No serialized executable graph.

Workers regenerate from the seed and verify graph, inputs and profile identity
before binding any device. Metadata is only used for reporting, never execution.
"""
from dataclasses import dataclass
import hashlib
import json
from math import prod

from autofusex.contracts.serialization import fingerprint
from autofusex.workloads.fuzz.limits import MAX_CASE_BYTES
from .case_spec import describe
from .profiles import get_profile
from .seed import ABSeed

DIALECT = 'nnsmith-aten/ab-staged/1'


@dataclass(frozen=True)
class StagedSpec:
    seed: ABSeed
    profile_digest: str
    metadata_json: str

    @property
    def metadata(self):
        return json.loads(self.metadata_json)

    @property
    def graph_json(self):
        return json.dumps(self.metadata['graph'])


@dataclass(frozen=True)
class StagedBundle:
    spec: StagedSpec
    generated: object
    workload_id: str

    @property
    def shape_count(self):
        return len(self.generated.shape_samples)


def encode(spec):
    raw = json.dumps(dict(dialect=DIALECT, seed=str(spec.seed), profile_digest=spec.profile_digest,
                          metadata=spec.metadata), sort_keys=True, separators=(',', ':'), allow_nan=False)
    if len(raw.encode()) > MAX_CASE_BYTES:
        raise ValueError('A/B staged spec exceeds size limit')
    return raw


def decode(value):
    from autofusex.workloads.fuzz.seed_dispatch import managed_seed
    if not isinstance(value, dict) or set(value) != {'dialect', 'seed', 'profile_digest', 'metadata'} or value['dialect'] != DIALECT:
        raise ValueError('invalid A/B staged specification')
    seed = managed_seed(value['seed'])
    if not isinstance(seed, ABSeed) or str(seed) != value['seed']:
        raise ValueError('invalid A/B staged seed')
    if get_profile(seed.profile_code).digest != value['profile_digest']:
        raise ValueError('A/B staged profile digest mismatch')
    metadata = value['metadata']
    if not isinstance(metadata, dict) or metadata.get('profile_digest') != value['profile_digest']:
        raise ValueError('invalid A/B staged reporting metadata')
    return StagedSpec(seed, value['profile_digest'], json.dumps(value['metadata'], sort_keys=True, allow_nan=False))


def tensor_leaves(value, name):
    import torch
    if isinstance(value, torch.Tensor):
        yield name, value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensor_leaves(item, f'{name}[{index}]')
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensor_leaves(item, f'{name}[{key!r}]')


def _metadata(generated):
    from .execution import run
    from .validation import budgeted_interpreter, check_value_budget

    nodes = [dict(node, op=node['target']) for node in describe(generated)['nodes']]
    budget = json.loads(generated.seed.payload)['sampling']['max_elem_per_tensor']
    forward = budgeted_interpreter(generated.materialize(), budget)
    variants = []
    for sample in generated.shape_samples:
        check_value_budget(sample, budget)
        outputs = run(generated.seed, forward, sample)
        inputs = dict(leaf for name, value in zip(generated.graph.inputs, sample) for leaf in tensor_leaves(value, name))
        tensors = dict(leaf for name, value in zip(generated.outputs, outputs) for leaf in tensor_leaves(value, name))
        variants.append(dict(input_shapes={k: list(t.shape) for k,t in inputs.items()},
                             input_dtypes={k: str(t.dtype).removeprefix('torch.') for k,t in inputs.items()},
                             output_shapes={k: list(t.shape) for k,t in tensors.items()},
                             output_dtypes={k: str(t.dtype).removeprefix('torch.') for k,t in tensors.items()},
                             max_dim=max((max(t.shape, default=0) for t in (*inputs.values(), *tensors.values())), default=0),
                             max_elements=max((prod(t.shape) for t in (*inputs.values(), *tensors.values())), default=0)))
    profile = get_profile(generated.seed.profile_code)
    return dict(profile_code=profile.code, profile_digest=profile.digest, catalog_version=profile.catalog_version,
                graph=dict(dialect=DIALECT, nodes=nodes, inputs=list(generated.graph.inputs),
                           outputs=list(generated.outputs), reduce_axis=None), weights=[],
                op_types=[n['display_name'] for n in nodes if 'display_name' in n], n_nodes=len(nodes),
                shape_variants=variants, weight_broadcast_axes=[],
                **{k: v for k,v in variants[0].items() if k not in {'max_dim', 'max_elements'}})


def materialize(seed, *, spec=None):
    from .graph_gen import generate
    from .staged_values import pack
    from autofusex.workloads.fuzz.generation.runtime import source_evidence
    source_evidence(ab=True)
    generated = generate(seed)
    profile = get_profile(seed.profile_code)
    if spec is None:
        spec = StagedSpec(seed, profile.digest, json.dumps(_metadata(generated), sort_keys=True, allow_nan=False))
        # Reject excessive reporting metadata as a generation skip, not a worker failure.
        encode(spec)
    inputs = []
    for sample in generated.shape_samples:
        header, tensors = pack(sample)
        inputs.append(dict(header=header, blobs=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in tensors]))
    identity = fingerprint(dict(dialect=DIALECT, profile_digest=profile.digest,
                                graph=generated.graph.to_dict(), outputs=generated.outputs, inputs=inputs))
    return StagedBundle(spec, generated, identity)
