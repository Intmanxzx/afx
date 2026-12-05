"""Fresh-interpreter replay, including hash randomization and dynamic inputs."""
import json
import os
import subprocess
import sys
import pytest
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed

SCRIPT = '''
import hashlib,json,sys,torch
from autofusex.workloads.fuzz.nnsmith.v3.graph_gen import generate
from autofusex.workloads.fuzz.nnsmith.v3.execution import observe,run
from autofusex.workloads.fuzz.nnsmith.v3.alias_signature import signature
torch.rand(113)
g=generate(sys.argv[1])
h=hashlib.sha256(json.dumps(g.graph.to_dict(),sort_keys=True).encode())
def visit(v):
    if isinstance(v,torch.Tensor):
        h.update(json.dumps(signature(v),sort_keys=True).encode())
        if v.is_quantized:
            visit(v.int_repr())
            return
        if v.layout == torch.sparse_coo:
            visit(v._indices());visit(v._values())
            return
        h.update(str((str(v.dtype),tuple(v.shape),tuple(v.stride()))).encode())
        h.update(v.detach().resolve_conj().resolve_neg().reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8).numpy().tobytes())
    elif isinstance(v,(list,tuple)):
        h.update(str(type(v)).encode())
        for x in v: visit(x)
    else: h.update(repr(v).encode())
for sample in g.shape_samples:
    h.update(json.dumps(signature(sample),sort_keys=True).encode())
    visit(sample)
    state = {}
    visit(run(g.seed,observe(g.materialize(), state),sample))
    h.update(json.dumps(state['topology'],sort_keys=True).encode())
    visit(state['inputs_after'])
print(h.hexdigest())
'''


@pytest.mark.parametrize('dynamic', [False, True])
def test_seed_reproduces_in_new_interpreters(dynamic):
    pytest.importorskip('torch')
    cfg = SamplingConfig(dim_min=1, dim_max=32, max_nodes=3, dtype_mode='float32', max_elem_per_tensor=65536)
    seed = ABSeed.create(1, dynamic=dynamic, sampling=cfg, targets=['aten.add.Tensor', 'aten.relu.default'])
    results = []
    for hash_seed in ('1', '54891'):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run([sys.executable, '-c', SCRIPT, str(seed)],
                                env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        results.append(result.stdout.strip())
    assert results[0] == results[1]


@pytest.mark.parametrize('target', [
    'aten.sum.dim_IntList', 'aten.gather.default', 'aten.sort.Tensor',
    'aten._fused_adam.default', 'aten.native_dropout.default',
    'aten.rand.default', 'aten.einsum.sublist',
    'aten.searchsorted.Tensor', 'aten.isin.Tensor_Tensor',
    'aten.fused_moving_avg_obs_fake_quant.default',
    'aten.quantize_per_channel.default', 'aten.quantize_per_tensor.tensors',
    'aten.dequantize.list', 'aten.indices.default',
])
def test_family_state_and_randomness_cross_process(target):
    pytest.importorskip('torch')
    cfg = SamplingConfig(dim_min=2, dim_max=8, max_nodes=3,
                         dtype_mode='float32', value_dist_mode='uniform',
                         max_elem_per_tensor=512)
    seed = ABSeed.create(7, sampling=cfg, targets=[target])
    digests = []
    for hash_seed in ('3', '98761'):
        result = subprocess.run([sys.executable, '-c', SCRIPT, str(seed)],
            env=dict(os.environ, PYTHONHASHSEED=hash_seed),
            capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        digests.append(result.stdout.strip())
    assert digests[0] == digests[1]


def test_replay_from_frozen_v1_tokens():
    import platform
    from pathlib import Path
    torch = pytest.importorskip('torch')
    reference = json.loads((Path(__file__).parent / 'fixtures' / 'ab-v1-replay.json').read_text())
    runtime = dict(torch=torch.__version__, python=platform.python_version(),
                   machine=platform.machine(), system=platform.system())
    if any(reference[key] != value for key, value in runtime.items()):
        pytest.skip(f'no byte-exact A1/B1 fixture for {runtime}')
    for case in reference['cases']:
        result = subprocess.run([sys.executable, '-c', SCRIPT, case['seed']],
            env=dict(os.environ, PYTHONHASHSEED='317'), capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, (case['name'], result.stderr)
        assert result.stdout.strip() == case['sha256'], case['name']
