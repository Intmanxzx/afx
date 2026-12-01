"""Mutually exclusive overview buckets; stages never imply a second count."""
def category(status, stage, accuracy):
    if status == 'invalid': return 'invalid'
    if stage == 'unknown_retest' and status not in {'pass', 'unsupported', 'timeout'}:
        return 'unknown_retest'
    if status == 'pass':
        return 'accuracy_fail' if accuracy == 'fail' else 'pass' if accuracy == 'pass' else 'unchecked'
    if status in {'build_fail', 'gen_fail'}:
        return 'nnsmith' if stage == 'nnsmith' else 'gen_fail'
    if status == 'ascgraph_fail': return 'ascgraph_fail'
    if status == 'unsupported': return 'other'
    if status == 'timeout': return 'timeout'
    if stage == 'environment': return 'environment'
    if status == 'compile_fail':
        return stage if stage in {'schedule','legacy_codegen','mlir','triton_ascend','af_common'} else 'compile_unknown'
    if status == 'runtime_fail':
        return stage if stage in {'aclnn','aicpu','fused_kernel'} else 'runtime_unknown'
    return 'unknown'


RESULT_KEYS = {'invalid', 'nnsmith', 'gen_fail', 'ascgraph_fail', 'schedule', 'legacy_codegen', 'mlir',
               'triton_ascend', 'af_common', 'compile_unknown', 'aclnn', 'aicpu', 'fused_kernel',
               'runtime_unknown', 'pass', 'accuracy_fail', 'unchecked', 'other', 'environment',
               'timeout', 'unknown', 'unknown_retest'}


def category_sql():
    """SQL equivalent of category(), including its precedence and NULL handling."""
    return """CASE
      WHEN e.function_status='invalid' THEN 'invalid'
      WHEN e.fail_stage='unknown_retest' AND e.function_status NOT IN ('pass','unsupported','timeout') THEN 'unknown_retest'
      WHEN e.function_status='pass' THEN CASE e.accuracy_status WHEN 'fail' THEN 'accuracy_fail' WHEN 'pass' THEN 'pass' ELSE 'unchecked' END
      WHEN e.function_status IN ('build_fail','gen_fail') THEN CASE WHEN e.fail_stage='nnsmith' THEN 'nnsmith' ELSE 'gen_fail' END
      WHEN e.function_status='ascgraph_fail' THEN 'ascgraph_fail'
      WHEN e.function_status='unsupported' THEN 'other'
      WHEN e.function_status='timeout' THEN 'timeout'
      WHEN e.fail_stage='environment' THEN 'environment'
      WHEN e.function_status='compile_fail' THEN CASE WHEN e.fail_stage IN ('schedule','legacy_codegen','mlir','triton_ascend','af_common') THEN e.fail_stage ELSE 'compile_unknown' END
      WHEN e.function_status='runtime_fail' THEN CASE WHEN e.fail_stage IN ('aclnn','aicpu','fused_kernel') THEN e.fail_stage ELSE 'runtime_unknown' END
      ELSE 'unknown' END"""


def filter_sql(values):
    """Direct predicates for common UI buckets, preserving category precedence."""
    direct = {
        'pass': "(e.function_status='pass' AND e.accuracy_status='pass')",
        'accuracy_fail': "(e.function_status='pass' AND e.accuracy_status='fail')",
        'ascgraph_fail': "(e.function_status='ascgraph_fail' AND COALESCE(e.fail_stage,'')<>'unknown_retest')",
    }
    for stage in ('schedule', 'legacy_codegen', 'mlir', 'triton_ascend', 'af_common'):
        direct[stage] = f"(e.function_status='compile_fail' AND e.fail_stage='{stage}')"
    direct['fused_kernel'] = "(e.function_status='runtime_fail' AND e.fail_stage='fused_kernel')"
    if values and all(v in direct for v in values):
        return '(' + ' OR '.join(direct[v] for v in values) + ')', []
    return f"({category_sql()}) IN ({','.join('?' for _ in values)})", values


# Shared verbatim with the partial current-head index. SQLite cannot prove a
# parameterized IN predicate implies a partial index's fixed predicate.
DISCOVERY_DEFAULT_PREDICATE = """backend IN ('af-legacy','af-mlir','triton-npu')
 AND lower(npu_arch) LIKE '%910%'
 AND result_category IN ('ascgraph_fail','schedule','legacy_codegen','mlir',
 'triton_ascend','af_common','fused_kernel','pass','accuracy_fail')"""
