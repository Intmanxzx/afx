import pytest


def test_list_output_has_container_identity_and_can_connect():
    import torch
    from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.nnsmith.v3.distributions import Distribution
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.tensor_family import graph_from_arguments
    from unittest.mock import patch
    def recipe(seed,target):
        return graph_from_arguments(target,{'self':[torch.ones(2),torch.ones(3)]})
    seed=ABSeed.create(3,targets=['aten._foreach_abs.default'],sampling=SamplingConfig(max_nodes=3),
        distributions={'node_count':Distribution('categorical',weights=(0,0,1)),
                       'connect':Distribution('categorical',weights=(0,1))})
    with patch.object(graph_gen,'make_case',recipe):
        first,second=generate(seed),generate(str(seed))
    assert first.reused_inputs==2
    assert first.graph.to_dict()==second.graph.to_dict()
    for node in first.graph.nodes:
        assert first.graph.values[node.outputs[0]].container_alias is not None
    torch.testing.assert_close(run(seed,first.materialize(),first.inputs),
                               run(seed,second.materialize(),second.inputs),rtol=0,atol=0)
