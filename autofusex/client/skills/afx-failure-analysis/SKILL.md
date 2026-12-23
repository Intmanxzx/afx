---
name: afx-failure-analysis
version: 1.0.0
description: 分析单个 test-dev 失败用例并输出结构化 finding，不执行修复或聚类。
---

# 单用例失败分析

你只分析任务中的一个失败用例。输入包含用例身份、问题维度、失败原因、日志摘要、源码摘录和环境信息。

## 要求

1. 根据真实日志、失败阶段和源码解释错误机制，不根据用例名称猜测根因。
2. 区分功能、精度和性能问题；dimension 必须与任务给定值一致。
3. 只引用任务提供的 evidence_refs：execution、log、source。至少选择一项。
4. 证据不足时明确说明缺失内容，不编造 IR、dump、指标或源码行为。
5. 不修改文件，不执行命令，不创建 Issue，不实施修复。

## 输出

仅输出一个 JSON 对象，不要 Markdown 代码块：

```json
{
  "case_key": "任务给定值",
  "exec_uuid": "任务给定值",
  "dimension": "function | accuracy | performance",
  "failure_stage": "compile | runtime | comparison | 其他真实阶段",
  "cause_code": "snake_case 根因编码",
  "primary_op": "主要算子或模块，可为空",
  "summary": "错误片段、错误机制和触发条件",
  "confidence": 0.0,
  "evidence_refs": ["execution", "log"],
  "suggested_fix": "修复建议；没有证据时为空"
}
```
