---
name: afx-failure-analysis
version: 1.1.0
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
4. **证据引用**：`evidence_refs` 至少包含 `execution`、`log`、`source`、`workspace` 中的一项，并尽量加入 `fused_kernel`、`ir`、`result_csv`；`evidence` 数组必须给出具体文件路径、行号或结果字段和片段。
5. **证据不足**：只有工作区确实缺少相关文件或内容无法判定时才标记 `insufficient_evidence` 并在 `missing_evidence` 说明缺失内容，不编造 IR、dump、指标或源码行为。
6. 不修改文件，不执行有副作用的命令，不创建 Issue，不实施修复。

## 输出

仅输出一个 JSON 对象，不要 Markdown 代码块：

```json
{
  "case_key": "任务给定值",
  "exec_uuid": "任务给定值",
  "dimension": "function | accuracy | performance | case_issue",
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
