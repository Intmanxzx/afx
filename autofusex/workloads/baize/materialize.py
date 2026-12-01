"""Materialize extracted sources on execution clients, never on the web server."""
import hashlib
import importlib.util
import sys
from pathlib import Path

from autofusex.client.artifacts import atomic
from .inputs import materialize


def capture(factory_path, destination, *, seed=0):
    import numpy as np
    import torch
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    module_name = 'baize_' + hashlib.sha256(Path(factory_path).read_bytes()).hexdigest()
    module_spec = importlib.util.spec_from_file_location(module_name, factory_path)
    module = importlib.util.module_from_spec(module_spec)
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    torch_state, numpy_state = torch.random.get_rng_state(), np.random.get_state()
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        module_spec.loader.exec_module(module)
        case = module.create_baize_case()
        config = case['config'] or {}
        if set(config) - {'dynamic'}:
            raise ValueError('compile configuration requires conversion: ' + ', '.join(sorted(config)))
        model = case['model'].cpu().eval()
        samples = materialize(case['parameters'], seed)
        records = []
        for index, inputs in enumerate(samples):
            exported = torch.export.export(model, inputs, strict=True)
            artifact = destination / ('graph-' + str(index) + '.pt2')
            torch.export.save(exported, artifact)
            nodes = [n for n in exported.graph.nodes if n.op == 'call_function']
            ops = sorted({str(n.target) for n in nodes})
            from autofusex.workloads.fuzz.generation.categories import OP_CATEGORY
            categories = sorted({OP_CATEGORY.get(op, 'Other').lower() for op in ops})
            tensors = [{'shape': list(t.shape), 'stride': list(t.stride()),
                        'dtype': str(t.dtype).removeprefix('torch.')} for t in inputs]
            records.append(dict(shape_index=index, artifact=artifact.name,
                                sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                                ops=ops, categories=categories, node_count=len(nodes), inputs=tensors,
                                graph=str(exported.graph)))
        result = dict(source='baize', seed=seed, shape_count=len(samples),
                      dynamic=bool(config.get('dynamic', False) or len(samples) > 1), graphs=records)
        atomic(destination / 'manifest.json', result)
        return result
    finally:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
