from autofusex.workloads.fuzz.scheduling.cache_manifest import build, validate


def test_cache_manifest_roundtrip_and_tamper(tmp_path):
    root = tmp_path / 'cache'; root.mkdir()
    (root / 'wrapper.so').write_bytes(b'compiled')
    manifest = build(root, backend='af-mlir', device='npu:0', fingerprint='case')
    assert validate(manifest, root)
    (root / 'wrapper.so').write_bytes(b'changed')
    assert not validate(manifest, root)


def test_cache_manifest_rejects_traversal(tmp_path):
    root = tmp_path / 'cache'; root.mkdir()
    manifest = {'version': 1, 'files': [{'path': '../escape', 'bytes': 0, 'sha256': ''}]}
    try:
        validate(manifest, root)
    except ValueError:
        pass
    else:
        raise AssertionError('unsafe path accepted')
