import pytest

from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed


@pytest.mark.parametrize('target', ['aten.glu_backward.default', 'aten.glu_jvp.default',
                                    'aten.glu_backward_jvp.default'])
def test_dynamic_gate_gradient_keeps_half_extent(target):
    from autofusex.workloads.fuzz.nnsmith.v3.execution import run
    for n in range(8):
        seed = ABSeed.create(n, dynamic=True, targets=[target], sampling=SamplingConfig(
            max_nodes=1, dim_min=1, dim_max=32, max_elem_per_tensor=4096, dtype_mode='float32'))
        g = generate(seed)
        node, = g.graph.nodes
        b = node.attributes['bindings']
        def arg(sample, name):
            return sample[g.graph.inputs.index(node.inputs[b[name]['input']])]
        axis = b['dim']['literal']
        for sample in g.shape_samples:
            x = arg(sample, 'self' if 'self' in b else 'x')
            for name in ('grad_output', 'glu', 'grad_glu', 'dgrad_glu'):
                if name in b:
                    assert x.size(axis) == 2 * arg(sample, name).size(axis)
            run(seed, g.materialize(), sample)


def test_fixed_section_split_after_scalar_fragment_reserves_tensor_axis():
    seed = ABSeed.create(232, dynamic=True, sampling=SamplingConfig(max_nodes=5, dim_min=1,
                         dim_max=32, max_elem_per_tensor=4096))
    g = generate(seed)
    split = next(n for n in g.graph.nodes if n.target == 'aten.split_with_sizes_copy.default')
    index = g.graph.inputs.index(split.inputs[0])
    assert len({tuple(sample[index].shape) for sample in g.shape_samples}) == 3
