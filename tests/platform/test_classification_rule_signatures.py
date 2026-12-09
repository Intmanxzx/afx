import pytest
from test_platform import env
from autofusex.server.classification_rules import merge_builtins, match


@pytest.mark.parametrize('text,backend,expected', [
    ("torch._dynamo.exc.TorchRuntimeError: Dynamo failed to run FX node with fake tensors: call_function aten.view_copy.default: got ValueError('Cannot view a tensor with shape ...')", 'af-legacy', ('gen_fail','nnsmith','nnsmith')),
    ('RuntimeError: RuntimeError: TimeoutError: timed out\nAF_MLIR_STRICT gate=none shortfall=no graph=autofused_minimum', 'af-mlir', ('timeout','timeout','npu_runtime')),
    ("/tmp/autofused_mean_tiling.cpp:8042:204: error: no member named 'get_ks3'\nAF_MLIR_STRICT gate=none shortfall=no graph=autofused_mean", 'af-mlir', ('compile_fail','mlir','autofuse')),
    ("error: failed to legalize operation 'afir.broadcast'", 'af-mlir', ('compile_fail','mlir','autofuse')),
    ("torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:\nTypeError: int_noop() got an unexpected keyword argument 'decimals'", 'triton-npu', ('gen_fail','inductor','torch')),
    ("torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:\nAttributeError: 'SymInt' object has no attribute 'size'", 'af-legacy', ('gen_fail','inductor','torch')),
    ('torch._inductor.exc.InductorError: UnsupportedIndexExpr: Unsupported index_expr (torch.float32): ToFloat(ks1); unknown SymPy node ToFloat', 'af-mlir', ('gen_fail','inductor','torch')),
    ("RuntimeError: Failed to build ascend kernel, trigger bug by following command: 'asc_kernel.py'", 'af-legacy', ('compile_fail','fused_kernel','npu_runtime')),
    ("RuntimeError: Failed to build ascend kernel, trigger bug by following command: 'asc_kernel.py'", 'af-mlir', ('compile_fail','fused_kernel','npu_runtime')),
    ("RuntimeError: Failed to build ascend kernel", 'af-legacy', ('compile_fail','fused_kernel','npu_runtime')),
])
def test_reported_signatures(text, backend, expected):
    assert match(merge_builtins([]), backend, text)[:3] == expected


@pytest.mark.parametrize('text,backend', [
    ('torch._dynamo.exc.TorchRuntimeError: Dynamo failed to run FX node with fake tensors: different failure', 'af-mlir'),
    ("torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:\nRuntimeError: different failure", 'af-mlir'),
    ("/tmp/autofused_mean_tiling.cpp:1:2: error: no member named 'get_ks3'", 'af-mlir'),
    ("error: failed to legalize operation 'afir.broadcast'", 'triton-npu'),
    ('TimeoutError: timed out', 'cpu'),
])
def test_unrelated_errors_do_not_match(text, backend):
    assert match(merge_builtins([]), backend, text) is None


MLIR_MARKER = 'AF_MLIR_STRICT gate=none shortfall=no graph=autofused_mul_mean_clamp_min_clamp_max_e19390bf3f6e3ae4f1b13934fdedaed5'


def test_mlir_runtime_fallback_and_saved_rule_order():
    rules = merge_builtins([])
    rules = rules[-1:] + rules[:-1]
    text = 'RuntimeError: permute(sparse_coo): number of dimensions does not match\n' + MLIR_MARKER
    assert match(rules, 'af-mlir', text, current=('runtime_fail', 'unknown_retest'))[:3] == ('runtime_fail', 'fused_kernel', 'npu_runtime')
    assert match(rules, 'af-legacy', text) is None
    assert match(rules, 'af-mlir', MLIR_MARKER.replace('shortfall=no', 'shortfall=yes')) is None
    assert match(rules, 'af-mlir', MLIR_MARKER + '\nTimeoutError: timed out')[:3] == ('timeout', 'timeout', 'npu_runtime')
    assert match(rules, 'af-mlir', MLIR_MARKER + "\nerror: failed to legalize operation 'afir.broadcast'")[:3] == ('compile_fail', 'mlir', 'autofuse')
    assert match(rules, 'af-mlir', MLIR_MARKER + '\ntorch._inductor.exc.InductorError: UnsupportedIndexExpr: Unsupported index_expr')[:3] == ('gen_fail', 'inductor', 'torch')


@pytest.mark.parametrize('current', [
    ('timeout', 'unknown'), ('runtime_fail', 'environment'),
    ('runtime_fail', 'aclnn'), ('compile_fail', 'unknown_retest'),
    ('gen_fail', 'inductor'), ('pass', None),
])
def test_mlir_fallback_preserves_established_attribution(current):
    assert match(merge_builtins([]), 'af-mlir', MLIR_MARKER, current=current) is None


def test_mlir_fallback_ingest_and_historical_preview(env):
    from test_platform import body, item, upload
    from autofusex.server.classification_rules import plan
    store, ingestor, principal = env
    record = item('mlir-fallback-upload', backend='af-mlir', status='runtime_fail',
                  log_summary=MLIR_MARKER)
    upload(ingestor, principal, body([record]))
    row = store.reader().execute('SELECT exec_id,function_status,fail_stage FROM executions').fetchone()
    assert (row['function_status'], row['fail_stage']) == ('runtime_fail', 'fused_kernel')
    with store.write() as conn:
        conn.execute("UPDATE executions SET fail_stage='unknown_retest' WHERE exec_id=?", (row['exec_id'],))
    changes = plan(store, [])
    assert len(changes) == 1
    assert changes[0]['after'][:3] == ['runtime_fail', 'fused_kernel', 'npu_runtime']

def test_kernel_build_preview_uses_displayed_shape_summary(env):
    from test_platform import body, item, upload
    from autofusex.server.classification_rules import plan
    store, ingestor, principal = env
    wrapper = 'InductorError: SubprocException: An exception occurred in a subprocess:'
    error = "RuntimeError: Failed to build ascend kernel, trigger bug by following command: '/tmp/asc_kernel.py'"
    detail = {'contexts': {'execution': {'diagnostics': {'shapes': {'0': {'error': error}}}}}}
    upload(ingestor, principal, body([item('kernel-shape-preview', backend='af-legacy',
        status='compile_fail', log_summary=wrapper, log=wrapper, detail=detail)]))
    with store.write() as conn:
        conn.execute("UPDATE executions SET function_status='compile_fail',fail_stage='unknown_retest',failure_owner='unknown'")
    rule = {'id': 'ascend-kernel-build', 'pattern': 'Failed to build ascend kernel, trigger bug',
            'backend': None, 'result': {'function_status': 'compile_fail',
            'fail_stage': 'fused_kernel', 'failure_owner': 'npu_runtime'}}
    changes = plan(store, [rule])
    assert len(changes) == 1
    assert changes[0]['rule_id'] == 'ascend-kernel-build'
    assert changes[0]['log_summary'] == error
    assert changes[0]['after'][:3] == ['compile_fail', 'fused_kernel', 'npu_runtime']


def test_configured_kernel_rule_ingest_uses_displayed_shape_summary(env):
    from test_platform import body, item, upload
    from autofusex.server.ingest import update_settings
    store, ingestor, principal = env
    rule = {'id': 'ascend-kernel-build', 'pattern': 'Failed to build ascend kernel, trigger bug',
            'backend': None, 'result': {'function_status': 'compile_fail',
            'fail_stage': 'fused_kernel', 'failure_owner': 'npu_runtime'}}
    update_settings(store, 'root', {'classification.rules': [rule]},
                    {'classification.rules': store.settings()['classification.rules']['revision']})
    detail = {'shape_results': [{'shape_index': 0, 'error_summary':
              'RuntimeError: Failed to build ascend kernel, trigger bug by following command: test'}]}
    upload(ingestor, principal, body([item('kernel-shape-ingest', backend='af-legacy',
        status='compile_fail', log_summary='InductorError: SubprocException: outer wrapper', detail=detail)]))
    row = store.reader().execute('SELECT function_status,fail_stage,failure_owner FROM executions').fetchone()
    assert tuple(row) == ('compile_fail', 'fused_kernel', 'npu_runtime')


def test_preview_reuses_summaries_across_rule_edits_and_checks_new_evidence(env, monkeypatch):
    from test_platform import body, item, upload
    from autofusex.server.classification_rules import plan
    from autofusex.server import store as storage
    import json
    store, ingestor, principal = env
    upload(ingestor, principal, body([item('preview-cache', backend='af-mlir',
        status='compile_fail', detail={'error_summary': 'error: original marker'})]))
    def rule(marker):
        return [{'id': 'cache-probe', 'pattern': marker, 'backend': 'af-mlir',
                 'result': {'function_status': 'compile_fail', 'fail_stage': 'mlir',
                            'failure_owner': 'autofuse'}}]
    first = plan(store, rule('original marker'))
    assert len(first) == 1
    original = storage.get_content
    def forbid(*args):
        raise AssertionError('repeat preview must not decompress evidence again')
    monkeypatch.setattr(storage, 'get_content', forbid)
    assert plan(store, rule('original.*marker')) == first
    assert plan(store, rule('replacement marker')) == []
    monkeypatch.setattr(storage, 'get_content', original)
    with store.write() as conn:
        content_id = storage.put_content(conn, json.dumps({'error_summary': 'error: replacement marker'}).encode())
        conn.execute('UPDATE executions SET detail_content_id=?', (content_id,))
    changed = plan(store, rule('replacement marker'))
    assert len(changed) == 1
    assert changed[0]['log_summary'] == 'error: replacement marker'
