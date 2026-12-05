import json
import pytest
from autofusex.workloads.fuzz.nnsmith.v3.cli import main
from autofusex.workloads.fuzz.nnsmith.v3.seed import ABSeed, MAX_PAYLOAD_BYTES
from autofusex.workloads.fuzz.generation.sampling import SamplingConfig


def test_batch_cli_executes_seed_file_and_refuses_overwrite(tmp_path, capsys):
    seeds = [ABSeed.create(i, targets=['aten.relu.default'], sampling=SamplingConfig(
        dim_min=2, dim_max=4, max_nodes=2, dtype_mode='float32')) for i in range(3)]
    source, output = tmp_path/'seeds.txt', tmp_path/'results.jsonl'
    source.write_text(chr(10).join(map(str, seeds)))
    args = ['batch', '--seeds', str(source), '--output', str(output), '--compile', 'eager']
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)['counts']['passed'] == 3
    original = output.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert [r['result']['seed'] for r in rows if r['kind']=='case'] == list(map(str, seeds))
    assert main(args) == 2
    assert json.loads(capsys.readouterr().err)['error_type'] == 'FileExistsError'
    assert output.read_bytes() == original


def test_batch_keeps_failure_and_executes_later_seed(monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import runner
    from autofusex.workloads.fuzz.nnsmith.v3.batch import records
    calls = []
    def replay(seed, **kwargs):
        calls.append(seed)
        if len(calls)==1: raise RuntimeError('unavailable kernel')
        return {'status':'passed'}
    monkeypatch.setattr(runner, 'replay', replay)
    rows = list(records([ABSeed.create(1), ABSeed.create(2)]))
    assert [r['status'] for r in rows] == ['failed', 'passed']
    assert rows[0]['error_type']=='RuntimeError'


@pytest.mark.parametrize('content', ['', ' ', 'x'*(MAX_PAYLOAD_BYTES*2)])
def test_seed_reader_rejects_blank_or_oversized_lines(tmp_path, content):
    from autofusex.workloads.fuzz.nnsmith.v3.batch import read_seeds
    source=tmp_path/'seeds.txt'; source.write_text(content+chr(10))
    with pytest.raises(ValueError): list(read_seeds(source))


def test_batch_archives_generation_gap_without_masking_replay_failure(tmp_path, monkeypatch):
    from autofusex.workloads.fuzz.nnsmith.v3 import graph_gen
    original = graph_gen.generate
    calls = 0
    def selective_generate(seed):
        nonlocal calls
        calls += 1
        if calls in (1, 3):
            raise NotImplementedError("Could not run 'aten::example' with arguments from the 'CPU' backend.")
        return original(seed)
    monkeypatch.setattr(graph_gen, 'generate', selective_generate)
    seeds = [ABSeed.create(i, targets=['aten.relu.default'], sampling=SamplingConfig(
        dim_min=2, dim_max=4, max_nodes=1)) for i in range(3)]
    source, output = tmp_path/'seeds', tmp_path/'archive'
    source.write_text(chr(10).join(map(str, seeds)))
    assert main(['batch', '--seeds', str(source), '--output', str(output)]) == 1
    _, unavailable, failed, passed, summary = map(json.loads, output.read_text().splitlines())
    result = unavailable['result']['result']
    assert result['status'] == 'unavailable' and result['phase'] == 'generation'
    assert result['shape_results'] == [] and result['unavailable_reason']
    assert failed['result']['status'] == 'failed' and passed['result']['status'] == 'passed'
    assert summary['counts'] == dict(passed=1, failed=1, unavailable=1, nonfinite=0)
