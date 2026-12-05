"""Explicit scoped CPU compiler policy; no graph-break fallback."""

def compile_graph(module, *, backend, dynamic, capture_dynamic_outputs=False):
    import torch
    if type(capture_dynamic_outputs) is not bool:
        raise ValueError('capture_dynamic_outputs must be boolean')
    # Compilation is lazy, so the patch must cover invocation as well.
    def invoke(*args):
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=capture_dynamic_outputs):
            return compiled(*args)
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=capture_dynamic_outputs):
        compiled = torch.compile(module, backend=backend, fullgraph=True, dynamic=dynamic)
    return invoke
