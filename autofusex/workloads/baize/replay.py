"""Baize source adapter for the shared correctness execution loop."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from autofusex.workloads.fuzz.torch_backend import TorchAdapter


class BaizeAdapter(TorchAdapter):
    validated_shared_case = True

    def prepare(self, bundle):
        model = copy.deepcopy(bundle.model).to(self.device).eval()
        return self._compile(model, bundle)

    def inputs(self, bundle, index):
        return tuple(t.clone().to(self.device) for t in bundle.samples[index])

    def invoke(self, prepared, inputs):
        from torch.utils._pytree import tree_flatten
        output = super().invoke(prepared, inputs)
        leaves, _ = tree_flatten(output)
        if not leaves or any(not isinstance(t, self.torch.Tensor) for t in leaves):
            raise ValueError('Baize outputs must be tensors')
        return tuple(leaves)


def execute_case(task, directory, device, threads=1):
    """Called only in an isolated client subprocess, including CPU capture."""
    import torch
    from autofusex.contracts.execution import ExecutionConfig, EvaluationConfig
    from autofusex.workloads.fuzz.execution import execute
    from autofusex.workloads.baize.inputs import materialize
    from autofusex.workloads.baize.materialize import capture
    spec = task['spec']
    if spec.get('format') != 'baize-factory/1' or hashlib.sha256(spec['code'].encode()).hexdigest() != spec['sha256']:
        raise ValueError('invalid Baize factory specification')
    directory = Path(directory)
    path = directory/'factory.py'
    path.write_text(spec['code'])
    manifest = capture(path, directory/'graphs')
    name = 'baize_replay_' + spec['sha256']
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    torch.manual_seed(0)
    import numpy as np
    np.random.seed(0)
    try:
        module_spec.loader.exec_module(module)
        case = module.create_baize_case()
        samples = materialize(case['parameters'], 0)
        bundle = SimpleNamespace(model=case['model'].cpu().eval(), samples=samples,
                                 spec=SimpleNamespace(shape_samples=samples))
        results = []
        for backend in task['backends']:
            config = ExecutionConfig(backend, 'cpu' if backend == 'cpu' else device,
                                     compile_threads=threads, static_only=not manifest['dynamic'])
            adapter = BaizeAdapter(config)
            adapter.device_lease_wait = 60
            adapter.case_identity = dict(seed=task['case_key'], workload_id=spec['sha256'], oracle_id='torch-eager-cpu/1')
            results.append(execute(bundle, adapter, EvaluationConfig()))
        return dict(results=results, manifest=manifest)
    finally:
        sys.modules.pop(name, None)


if __name__ == '__main__':
    from autofusex.client.artifacts import atomic
    task_path = Path(sys.argv[1])
    request = json.loads(task_path.read_text())
    try:
        result = execute_case(request['task'], task_path.parent, request['device'], request['threads'])
    except Exception as exc:
        import traceback
        result = dict(error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
    atomic(task_path.parent/'result.json', result)
