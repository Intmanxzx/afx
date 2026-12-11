import pytest


def test_capture_dynamic_output_scoped_and_fullgraph():
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.compiler import compile_graph
    old = torch._dynamo.config.capture_dynamic_output_shape_ops
    def fn(x, mask):
        return torch.masked_select(x, mask)
    compiled = compile_graph(fn, backend='eager', dynamic=False, capture_dynamic_outputs=True)
    assert torch._dynamo.config.capture_dynamic_output_shape_ops == old
    x = torch.arange(8.)
    for mask in (torch.zeros(8, dtype=torch.bool), torch.ones(8, dtype=torch.bool), x > 3):
        torch.testing.assert_close(compiled(x, mask), x[mask], rtol=0, atol=0)
        assert torch._dynamo.config.capture_dynamic_output_shape_ops == old


def test_compiler_patch_restored_on_failure(monkeypatch):
    torch = pytest.importorskip('torch')
    from autofusex.workloads.fuzz.nnsmith.v3.compiler import compile_graph
    old = torch._dynamo.config.capture_dynamic_output_shape_ops
    def fail(*args):
        assert torch._dynamo.config.capture_dynamic_output_shape_ops
        raise RuntimeError('deliberate failure')
    def build(module, **kwargs):
        assert kwargs['fullgraph'] is True
        return fail
    monkeypatch.setattr(torch, 'compile', build)
    compiled = compile_graph(lambda x: x, backend='eager', dynamic=False, capture_dynamic_outputs=True)
    with pytest.raises(RuntimeError, match='deliberate'): compiled(None)
    assert torch._dynamo.config.capture_dynamic_output_shape_ops == old
