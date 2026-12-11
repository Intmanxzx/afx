"""Bind A/B cases to the existing staged Torch backend and coverage hooks."""
import json
from autofusex.execution.backends.base import UnsupportedBackend
from autofusex.workloads.fuzz.torch_backend import TorchAdapter
from .staged_values import assert_close, move, pack


class StagedABAdapter(TorchAdapter):
    def check(self, bundle, evaluation):
        if self.config.scheduling != 'staged':
            raise UnsupportedBackend('A/B managed execution requires staged scheduling')
        super().check(bundle, evaluation)

    def prepare(self, bundle):
        self.seed = bundle.spec.seed
        self.element_budget = json.loads(self.seed.payload)['sampling']['max_elem_per_tensor']
        module = bundle.generated.materialize()
        if self.device.type != 'cpu':
            for node in module.graph.nodes:
                op = node.target
                if isinstance(op, self.torch._ops.OpOverload):
                    if self.torch.Tag.nondeterministic_seeded in op.tags:
                        raise UnsupportedBackend('A/B CPU oracle cannot compare device RNG: ' + str(op))
                    if any(arg.name == 'device' for arg in op._schema.arguments):
                        raise UnsupportedBackend('A/B staged device placement is not modeled for ' + str(op))
        if self.name == 'cpu':
            from .validation import budgeted_interpreter
            return budgeted_interpreter(module, self.element_budget)
        from types import SimpleNamespace
        return self._compile(module, SimpleNamespace(spec=SimpleNamespace(shape_samples=bundle.generated.shape_samples)))

    def inputs(self, bundle, index):
        return move(bundle.generated.shape_samples[index], self.device)

    def invoke(self, prepared, inputs):
        from autofusex.execution.backends.compile_overlap import overlap_compile
        from .alias_signature import signature
        from .validation import check_value_budget
        with self.torch.random.fork_rng(devices=[]), overlap_compile(self), self.torch.no_grad():
            self.torch.random.default_generator.manual_seed(self.seed.rng('execution/cpu').getrandbits(63))
            output = prepared(*inputs)
        check_value_budget((inputs, output), self.element_budget)
        # Include post-call state even when the op has no return value.
        value = inputs, output
        topology = signature(value)
        return value, topology

    def capture_output(self, observed):
        value, topology = observed
        header, tensors = pack(value)
        header['topology'] = topology
        return header, tensors

    def compare(self, actual, expected):
        try:
            assert_close(actual, expected)
        except (AssertionError, ValueError):
            return False
        return True

    def diagnose_accuracy(self, actual, expected):
        try:
            assert_close(actual, expected)
        except (AssertionError, ValueError) as exc:
            return {'error': str(exc)[:1500]}
        return {}
