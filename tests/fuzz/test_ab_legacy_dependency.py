"""E/F source pin excludes only isolated A/B extensions, not arbitrary edits."""
import hashlib
import sys
from types import SimpleNamespace
import pytest
from autofusex.workloads.fuzz.generation import runtime


def test_frozen_core_gate_rejects_modifications_and_unknown_additions(tmp_path, monkeypatch):
    root = tmp_path / 'nnsmith'
    root.mkdir()
    core = root / '__init__.py'
    core.write_text('# original core')
    digest = hashlib.sha256(b'__init__.py' + bytes([0]) + core.read_bytes()).hexdigest()
    monkeypatch.setattr(runtime, 'SOURCE_SHA256', digest)
    monkeypatch.setitem(sys.modules, 'nnsmith', SimpleNamespace(__file__=str(core)))
    monkeypatch.setitem(sys.modules, 'z3', SimpleNamespace(get_version_string=lambda: runtime.Z3_VERSION))
    for filename in runtime.AB_EXTENSION_FILES:
        (root / filename).write_text('# opt-in extension')
    assert runtime.source_evidence()['source_sha256'] == digest
    core.write_text('# changed core')
    with pytest.raises(ValueError, match='dependency mismatch'):
        runtime.source_evidence()
    core.write_text('# original core')
    (root / 'unknown.py').write_text('# not an approved isolated extension')
    with pytest.raises(ValueError, match='dependency mismatch'):
        runtime.source_evidence()


def test_real_frozen_core_fingerprint_with_ab_extensions():
    pytest.importorskip('nnsmith')
    evidence = runtime.source_evidence()
    assert evidence['source_sha256'] == '053edee84dd8d5af1622620335373c6e272f33843c2568527ec21e1f24672794'
