---
name: afx-failure-analysis
version: 1.3.0
description: 分析单个 test-dev 失败用例并输出包含证据链的结构化 finding，不执行修复或聚类。
---

# 单用例失败分析

你只分析任务中的一个失败用例。输入包含用例身份、问题维度、失败原因、日志、源码、环境信息；如果提供 `workspace_path` 和 `workspace_manifest`，其中会列出用例源码、融合 kernel、IR、result CSV、日志和 dump 文件。

## 必须执行的检查

1. **必须读取工作区文件**：只要 `workspace_path` 存在，就必须只读检查 `workspace_manifest` 中的：
   - `source`：用例源码
   - `kernel`：融合 kernel 代码（`kernel_meta*` 下的 `.cpp/.h/.json` 等）
   - `ir`：GE/IR 图文件（`*.pbtxt`、`*.pb`、`*.ir`）
   - `result`：结果 CSV/XLSX/JSON（重点关注 `err_percent`、`max_threshold`、`err_msg`）
   - `log`：执行日志、plog/slog 中的错误上下文
   不要只复述 `log_excerpt/source_excerpt`；读取相关文件时不要人为限制行数，按需完整检查文件。
2. **按真实证据解释根因**：结合错误日志、失败阶段、源码逻辑、融合 kernel 实现、IR 和结果字段解释错误机制，不根据用例名称猜测根因。
3. **判断维度**：功能问题为 `function`，精度问题为 `accuracy`，性能问题为 `performance`；若证据明确指向用例自身（例如用例代码错误、输入或期望值配置错误、断言或校验条件错误、用例依赖缺失），则判定为 `case_issue`。任务给定的是初始自动分类维度，证据明确时应修正；证据不足时沿用任务给定值。
   同时必须给出 `root_cause_family`，从以下固定家族中选择（同类根因必须使用同一家族，不要自由造词）：
   `profiling_conflict`、`missing_profiling_files`、`cpu_baseline_oom`、`host_compare_oom`、`unsupported_dtype`、`case_slog_check_bug`、`case_fx_graph_selection`、`case_cpu_reference_bug`、`case_timeout_or_lock`、`axis_mapping_assert`、`tiling_failure`、`ub_overflow`、`compile_codegen_error`、`precision_approx`、`reduce_reassociation`、`fusion_scope_mismatch`、`test_framework_error`、`other`。
4. **证据引用**：`evidence_refs` 至少包含 `execution`、`log`、`source`、`workspace` 中的一项，并尽量加入 `fused_kernel`、`ir`、`result_csv`；`evidence` 数组必须给出具体文件路径、行号或结果字段和片段。
5. **证据不足**：只有工作区确实缺少相关文件或内容无法判定时才标记 `insufficient_evidence` 并在 `missing_evidence` 说明缺失内容，不编造 IR、dump、指标或源码行为。
6. 不修改文件，不执行有副作用的命令，不创建 Issue，不实施修复。

## 深度要求（强制）

- `summary` 必须包含**具体根因结论**，不能只复述失败现象或写“需要拓扑修正/存在重复分支”这类泛化描述。应说明：具体哪个算子/融合节点/内核实现或调度逻辑出错、错误输出如何产生、与正确路径的差异，以及触发条件；建议 300–800 字，并带关键文件/行号。
- `root_cause_chain` 至少包含四段：
  1. 现象：结果 CSV、日志、误差统计的具体字段/位置/数值；
  2. 触发条件：用例输入、shape/dtype、图结构、融合方式或运行环境；
  3. 机制：必须结合 `fused_kernel` 代码、IR/GE 图节点、plog 调度日志、结果 CSV 说明具体逻辑如何导致错误；引用具体文件、行号、节点名或代码片段，不能只写“可能是编译器/拓扑问题”；
  4. 结论：明确、可复现的根因及适用边界。
- 只要 `workspace_path` 存在，必须检查 `workspace_manifest` 中所有存在的 `fused_kernel`、`ir`、`result_csv`、`log`、`source` 文件；精度失败必须说明错误元素的计算链和融合 kernel 中的对应实现，性能失败必须给出 profiling 数据中的瓶颈/算子/流水证据，功能失败必须给出报错路径和代码/内核证据。
- `evidence` 在文件存在时至少给出 3 条，覆盖不同 kind（如 `result_csv`、`log`、`fused_kernel`、`ir`、`source`），每条包含具体 `file`、`line`（可得时）、`excerpt`、`role`；禁止编造文件、行号、指标或内核行为。
- 无法从现有证据确定根因时，必须在 `missing_evidence` 说明缺少什么、降低 `confidence`，不能把猜测写成确定结论。
- `cause_code` 使用具体根因的 snake_case 编码（例如 `multi_consumer_reduce_duplicate_branch_miscompute`），不要只写 `fusion_bug`、`accuracy_fail` 这类泛化编码。
- `suggested_fix` 和 `verification_steps` 必须针对上述具体机制给出可执行建议与验证方法。

## 输出

仅输出一个 JSON 对象，不要 Markdown 代码块：

```json
{
  "case_key": "任务给定值",
  "exec_uuid": "任务给定值",
  "dimension": "function | accuracy | performance | case_issue",
  "root_cause_family": "profiling_conflict | missing_profiling_files | cpu_baseline_oom | host_compare_oom | unsupported_dtype | case_slog_check_bug | case_fx_graph_selection | case_cpu_reference_bug | case_timeout_or_lock | axis_mapping_assert | tiling_failure | ub_overflow | compile_codegen_error | precision_approx | reduce_reassociation | fusion_scope_mismatch | test_framework_error | other",
  "failure_stage": "compile | runtime | comparison | 其他真实阶段",
  "cause_code": "snake_case 根因编码",
  "primary_op": "主要算子或模块，可为空",
  "summary": "错误片段、错误机制和触发条件",
  "root_cause_chain": [
    "现象：失败日志/结果字段或异常现象",
    "触发条件：输入/配置/融合方式/代码路径",
    "机制：源码或融合 kernel 中导致失败的具体逻辑",
    "结论：根因及适用边界"
  ],
  "evidence": [
    {
      "kind": "source | fused_kernel | ir | result_csv | log | execution",
      "file": "工作区相对路径或证据标识",
      "line": 123,
      "excerpt": "关键代码/日志/结果片段",
      "role": "该证据如何支持结论"
    }
  ],
  "confidence": 0.0,
  "evidence_refs": ["execution", "log", "source", "fused_kernel"],
  "ruled_out": ["已排除但容易误判的假设及依据"],
  "missing_evidence": ["确实缺失的证据；没有则为空列表"],
  "suggested_fix": "修复建议；没有证据时为空",
  "verification_steps": ["修复后如何验证"]
}
```
