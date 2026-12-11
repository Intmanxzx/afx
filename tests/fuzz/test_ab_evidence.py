from autofusex.workloads.fuzz.nnsmith.v3.evidence import source_digest, runtime_evidence


def test_source_digest_stable_order_sensitive_content(tmp_path):
    a, b = tmp_path / 'a.py', tmp_path / 'b.py'
    a.write_text('a'); b.write_text('b')
    before = source_digest(tmp_path, [a, b])
    assert source_digest(tmp_path, [b, a]) == before
    b.write_text('changed')
    assert source_digest(tmp_path, [a, b]) != before


def test_evidence_records_loaded_runtime_without_device_claims():
    from pathlib import Path
    data = runtime_evidence()
    assert data['device'] == 'cpu' and data['npu_validated'] is False
    for key in ('generator_sha256', 'catalog_sha256', 'nnsmith_sha256'):
        assert len(data[key]) == 64 and int(data[key], 16) >= 0
    for key in ('generator_path', 'torch_path', 'nnsmith_path'):
        assert Path(data[key]).is_absolute() and Path(data[key]).exists()
    assert data == runtime_evidence()
