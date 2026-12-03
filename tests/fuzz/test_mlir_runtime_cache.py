import sys
from types import SimpleNamespace, ModuleType
import pytest
from autofusex.execution.backends import mlir_capability as gate
from autofusex.execution.backends.base import UnsupportedBackend


def setup_gate(monkeypatch, tmp_path, symbol='RunMlirCodegen'):
    library = tmp_path/'libaihac_codegen.so'
    library.write_bytes(b'initial')
    real_read = gate.Path.read_text
    monkeypatch.setattr(gate.Path, 'read_text', lambda p, *a, **k:
        f'000-fff r-xp 0 00:00 1 {library}' if str(p)=='/proc/self/maps' else real_read(p,*a,**k))
    package = ModuleType('autofuse');package.__path__=[]
    monkeypatch.setitem(sys.modules, 'autofuse', package)
    monkeypatch.setitem(sys.modules, 'autofuse.pyautofuse', ModuleType('autofuse.pyautofuse'))
    calls=[]
    monkeypatch.setattr(gate.subprocess, 'run', lambda *a, **k:
        calls.append(a) or SimpleNamespace(stdout=symbol))
    gate._verify_symbols.cache_clear()
    return library, calls


def test_same_loaded_library_skips_repeated_nm_but_file_change_rechecks(monkeypatch,tmp_path):
    library,calls=setup_gate(monkeypatch,tmp_path)
    assert gate.verify_runtime()==str(library)
    assert gate.verify_runtime()==str(library)
    assert len(calls)==1
    library.write_bytes(b'changed-codegen')
    assert gate.verify_runtime()==str(library)
    assert len(calls)==2


def test_fork_identity_and_map_selection_are_rechecked(monkeypatch,tmp_path):
    library,calls=setup_gate(monkeypatch,tmp_path)
    gate.verify_runtime()
    monkeypatch.setattr(gate.os,'getpid',lambda:999999)
    gate.verify_runtime()
    assert len(calls)==2
    monkeypatch.setattr(gate.Path,'read_text',lambda *a,**k:'')
    with pytest.raises(UnsupportedBackend,match='exactly one'):
        gate.verify_runtime()


def test_missing_symbol_failures_are_not_cached(monkeypatch,tmp_path):
    _,calls=setup_gate(monkeypatch,tmp_path,symbol='OtherSymbol')
    for _ in range(2):
        with pytest.raises(UnsupportedBackend,match='without the MLIR bridge'):
            gate.verify_runtime()
    assert len(calls)==2
