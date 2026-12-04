import contextlib
import pickle
import threading
import time
import types
import sys
import pytest
from autofusex.execution.backends import static_topn as adapter

SOURCE = '''
def compile_ascendc(tiling_infos):
    kernel_infos = []
    with scope('BuildKernelWrapperTopn'):
        lib_wrapper = compile_wrapper()
    for tiling_info in tiling_infos:
        kernel_infos.append(device(tiling_info))
    return lib_wrapper, kernel_infos
'''

def build(wrapper, device, source=SOURCE):
    ns = dict(scope=lambda name: contextlib.nullcontext(), compile_wrapper=wrapper,
              device=device, _afx_topn_executor=adapter.ThreadPoolExecutor)
    exec(compile(adapter.transform(source), '<test>', 'exec'), ns)
    return ns['compile_ascendc']

def test_multiple_candidates_overlap():
    entered = threading.Event()
    def wrapper():
        assert entered.wait(2)
        return 'wrapper'
    def device(x):
        entered.set()
        return x * 2
    assert build(wrapper, device)([1, 2, 3]) == ('wrapper', [2, 4, 6])

@pytest.mark.parametrize('branch', ['wrapper', 'device'])
def test_failure_joins_other_branch(branch):
    done = threading.Event()
    def task(name):
        if name == branch:
            raise RuntimeError(name)
        time.sleep(.03)
        done.set()
        return 'ok'
    with pytest.raises(RuntimeError, match=branch):
        build(lambda: task('wrapper'), lambda x: task('device'))([1])
    assert done.is_set()

@pytest.mark.parametrize('source', [
    'def compile_ascendc(x): return x',
    SOURCE.replace('device(tiling_info)', 'device(lib_wrapper)'),
    SOURCE.replace('kernel_infos.append(device(tiling_info))', 'return tiling_info'),
    SOURCE.replace("scope('BuildKernelWrapperTopn')", "scope('OtherStage')"),
])
def test_unknown_layout_rejected(source):
    with pytest.raises(ValueError):
        adapter.transform(source)

def test_unknown_version_falls_back_once(monkeypatch, caplog):
    name = 'afx_fake_compiler'
    calls = []
    module = types.ModuleType(name)
    module.compile_ascendc = lambda x: calls.append(x) or x
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(adapter, '_original', {})
    monkeypatch.setattr(adapter, '_prepared', {})
    monkeypatch.setattr(adapter, 'prepare', lambda fn: (_ for _ in ()).throw(ValueError('layout')))
    entry = pickle.loads(pickle.dumps(adapter.CompilerEntry(name)))
    assert entry(1) == 1
    assert entry(2) == 2
    assert calls == [1, 2]
    assert caplog.text.count('retaining original compiler') == 1

def test_runtime_failure_not_retried(monkeypatch):
    name = 'afx_fake_compiler'
    module = types.ModuleType(name)
    calls = []
    module.compile_ascendc = lambda: calls.append('original')
    def fail():
        calls.append('optimized')
        raise TypeError('real compiler error')
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(adapter, '_original', {})
    monkeypatch.setattr(adapter, '_prepared', {name: fail})
    with pytest.raises(TypeError, match='real compiler error'):
        adapter.CompilerEntry(name)()
    assert calls == ['optimized']

def test_disabled_does_not_import_torch(monkeypatch):
    monkeypatch.setenv('AFX_STATIC_TOPN_OVERLAP', '0')
    assert adapter.install() is False
