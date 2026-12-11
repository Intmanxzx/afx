"""One NNSmith generator with a validated E/F seed contract."""
from autofusex.workloads.fuzz.contracts import Seed
from autofusex.workloads.fuzz.seed_dispatch import managed_seed
from autofusex.workloads.fuzz.generation.fingerprint import content_manifest, workload_id


def plan(seed):
    from autofusex.workloads.fuzz.generation.nnsmith_sampled import plan
    return plan(Seed.parse(seed))


def materialize(seed):
    seed = managed_seed(seed)
    if not isinstance(seed, Seed):
        from autofusex.workloads.fuzz.nnsmith.v3.staged_case import materialize
        return materialize(seed)
    from autofusex.workloads.fuzz.generation.nnsmith_sampled import materialize
    return materialize(seed)


def materialize_spec(spec):
    if not isinstance(spec.seed, Seed):
        from autofusex.workloads.fuzz.nnsmith.v3.staged_case import materialize
        return materialize(spec.seed, spec=spec)
    from autofusex.workloads.fuzz.generation.nnsmith_sampled import materialize_spec
    return materialize_spec(spec)


def oracle_id(bundle):
    return 'nnsmith-aten-cpu/2'


def reference(bundle, sample_index):
    raise ValueError('CPU eager is the sole oracle')
