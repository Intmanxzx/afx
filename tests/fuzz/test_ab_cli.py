import json
import subprocess
import sys
from autofusex.workloads.fuzz.nnsmith.v3.cli import main
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed



def scalar_graph(value):
    """Use real FX allocation for preflight and execution."""
    import torch
    graph = torch.fx.Graph()
    result = graph.call_function(torch.ops.aten.full.default, ([], value),
                                 {'dtype': torch.float32, 'device': torch.device('cpu')})
    graph.output(result)
    return torch.fx.GraphModule({}, graph)

def test_encode_inspect_and_local_replay(capsys):
    assert main(['seed', '--random-seed', '7', '--targets', 'aten.relu.default',
                 '--sampling', '{"max_nodes":2,"dim_max":4,"dtype_mode":"float32"}']) == 0
    seed = capsys.readouterr().out.strip()
    assert seed.startswith('A0-')
    assert main(['inspect', seed]) == 0
    assert json.loads(capsys.readouterr().out)['targets'] == ['aten.relu.default']
    assert main(['replay', seed]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'passed' and not result['uploaded']


def test_seed_creation_does_not_import_torch_or_network():
    code = """
import sys
from autofusex.workloads.fuzz.nnsmith.v3.cli import main
main(['seed','--random-seed','1'])
assert 'torch' not in sys.modules
assert 'requests' not in sys.modules
"""
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_legacy_seed_not_misinterpreted(capsys):
    assert main(['inspect', 'E0F8A5E5JE7A4QBAOWXZCIT10YY']) == 2
    assert 'invalid A/B seed' in capsys.readouterr().err


def test_local_fuzz_sampling_overrides_are_encoded(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    path = tmp_path / 'fuzz.jsonl'
    overrides = dict(dim_min=17, dim_max=19, max_elem_per_tensor=8000,
                     max_nodes=2, dim_dist_mode='log_normal')
    monkeypatch.setattr(sys, 'argv', ['local_fuzz', '--cases', '2', '--output', str(path),
                                     '--targets', 'aten.rand.default',
                                     '--sampling', json.dumps(overrides)])
    assert fuzz() == 0
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        cfg = json.loads(ABSeed.parse(row['seed']).payload)['sampling']
        assert all(cfg[k] == v for k, v in overrides.items())
        assert row['status'] == 'passed'


def test_local_fuzz_default_keeps_all_dtype_catalog(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    path = tmp_path / 'default-dtypes.jsonl'
    monkeypatch.setattr(sys, 'argv', ['local_fuzz', '--cases', '1', '--output', str(path),
                                     '--targets', 'aten.relu.default'])
    assert fuzz() == 0
    row = json.loads(path.read_text())
    assert json.loads(ABSeed.parse(row['seed']).payload)['sampling']['dtype_mode'] == 'all'


def test_local_fuzz_nonfinite_is_not_a_pass(tmp_path, monkeypatch, capsys):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    # Deterministic replay is necessary but not sufficient for numeric validity.
    class Nonfinite(torch.nn.Module):
        def forward(self):
            return (torch.tensor(float('nan')),)
    module = torch.fx.symbolic_trace(Nonfinite())
    fake = SimpleNamespace(seed=ABSeed.create(1), graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
                           inputs=(), outputs=('result',), shape_samples=((),), reused_inputs=0,
                           materialize=lambda: module)
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    path = tmp_path / 'nonfinite.jsonl'
    monkeypatch.setattr(sys, 'argv', ['local_fuzz', '--cases', '1', '--output', str(path)])
    assert fuzz() == 1
    row = json.loads(path.read_text())
    assert row['status'] == 'nonfinite' and row['replay_verified']
    assert row['finite_output'] is False
    assert "'passed': 0" in capsys.readouterr().out


def test_fuzz_reports_generation_failure_phase(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    def fail(seed):
        raise ValueError('deliberate generation failure')
    monkeypatch.setattr(graph_gen,'generate',fail)
    path=tmp_path/'failed.jsonl'
    monkeypatch.setattr(sys,'argv',['local_fuzz','--cases','1','--output',str(path)])
    assert fuzz()==1
    row=json.loads(path.read_text())
    assert row['phase']=='generation' and row['sample_index'] is None
    assert row['seed'].startswith('A0-')


def test_replay_cli_nonfinite_is_not_success(monkeypatch, capsys):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    fake = SimpleNamespace(seed=ABSeed.create(1), graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
                           outputs=(), shape_samples=((),), reused_inputs=0,
                           materialize=lambda: scalar_graph(float('nan')))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    assert main(['replay', str(ABSeed.create(1))]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'nonfinite'
    assert not result['shape_results'][0]['passed']
    assert result['shape_results'][0]['replay_verified']


def test_replay_cli_does_not_tolerate_eager_drift(monkeypatch, capsys):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    modules = iter([scalar_graph(1.), scalar_graph(1. + 1e-6)])
    fake = SimpleNamespace(seed=ABSeed.create(1), graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
                           outputs=(), shape_samples=((),), reused_inputs=0,
                           materialize=lambda: next(modules))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    assert main(['replay', str(ABSeed.create(1))]) == 2
    result = json.loads(capsys.readouterr().err)
    assert result['status'] == 'failed'


def test_compiler_mode_still_checks_exact_eager_replay(monkeypatch, capsys):
    import torch
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    modules = iter([scalar_graph(1.), scalar_graph(1. + 1e-6)])
    fake = SimpleNamespace(seed=ABSeed.create(1), graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
                           outputs=(), shape_samples=((),), reused_inputs=0,
                           materialize=lambda: next(modules))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    # A matching compiler result must not conceal an eager replay mismatch.
    monkeypatch.setattr(torch, 'compile', lambda *a, **kw: lambda: torch.tensor(1.))
    assert main(['replay', str(ABSeed.create(1)), '--compile', 'eager']) == 2
    assert json.loads(capsys.readouterr().err)['status'] == 'failed'


def test_cli_records_separate_compilation_verification(capsys):
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
    seed = ABSeed.create(9, targets=['aten.relu.default'],
        sampling=SamplingConfig(dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32'))
    assert main(['replay', str(seed), '--compile', 'eager']) == 0
    report = json.loads(capsys.readouterr().out)
    assert all(r['replay_verified'] and r['compiled_verified'] for r in report['shape_results'])


def test_fuzz_policies_are_embedded_and_control_graph(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed
    path = tmp_path / 'policies.jsonl'
    policies = {'node_count': {'kind': 'categorical', 'weights': [0, 0, 1]},
                'connect': {'kind': 'categorical', 'weights': [1, 0]}}
    monkeypatch.setattr(sys, 'argv', ['fuzz', '--output', str(path), '--cases', '2',
        '--nodes', '3', '--targets', 'aten.relu.default', '--distributions', json.dumps(policies)])
    assert fuzz() == 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert row['nodes'] == 3 and row['reused_inputs'] == 0
        assert json.loads(ABSeed.parse(row['seed']).payload)['distributions'] == policies


def test_fuzz_empty_shape_samples_cannot_pass(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    from autofusex.workloads.fuzz.nnsmith.v3.local_fuzz import main as fuzz
    fake = SimpleNamespace(seed=ABSeed.create(1), graph=SimpleNamespace(to_dict=lambda: {}, nodes=[]),
        inputs=(), outputs=(), shape_samples=(), reused_inputs=0,
        materialize=lambda: scalar_graph(1.))
    monkeypatch.setattr(graph_gen, 'generate', lambda seed: fake)
    path = tmp_path / 'empty.jsonl'
    monkeypatch.setattr(sys, 'argv', ['fuzz', '--cases', '1', '--output', str(path)])
    assert fuzz() == 1
    row = json.loads(path.read_text())
    assert row['status'] == 'failed'
    assert 'invalid replay shape sample count' in row['error']
