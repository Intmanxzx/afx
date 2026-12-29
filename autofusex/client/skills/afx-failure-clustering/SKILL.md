---
name: afx-failure-clustering
version: 1.3.0
description: 根据单用例 finding 和已有聚类卡片直接生成失败用例聚类操作，支持运行中的增量批次。
---

# 失败用例聚类

输入是本批有效 finding（`findings`，可能只是当前 run 的一部分）和已有聚类摘要（`existing_clusters`）。任务可能是运行中的增量批次：`incremental=true`，`batch_finding_ids` 列出本批必须处理的 finding；平台只校验并保存结果。

## 判断依据

- 比较 `root_cause_family`、失败模块、被破坏的约束、根因机制和触发条件。
- **同一 dimension 且 `root_cause_family` 相同的 finding 必须优先归入同一个已有聚类或同一个 `create_new`**；不要因为 `cause_code` 措辞、报错文本或算子表述不同就新建聚类。
- 已有聚类卡片含 `root_cause_family`；匹配到同家族已有聚类时只能 `assign_existing`，不能新建。只有没有同家族聚类时才允许 `create_new`，且同一家族在一个任务中最多创建一个新聚类。
- 仅报错文本、失败阶段或算子相同，但根因不同，不能同组。
- 功能、精度、性能、用例问题（`case_issue`）默认分别聚类；环境版本用于界定适用范围。
- 一个 `create_new` / `assign_existing` 操作只能包含同一 problem dimension 的 finding；如果本批结果包含多个维度，可以输出多个 `create_new` 操作，允许一次任务产生多个聚类结果。
- 已有聚类只提供摘要（`cluster_id / dimension / title / summary / issue_id / case_count`）；优先用 `assign_existing` 将新 finding 归入匹配的已有聚类，无法匹配再 `create_new`；`merge` 可用已有 `cluster_id`，没有成员列表时不要臆造 `split`，必要时用 `needs_review`。
- 每个决定必须有 reason；evidence_refs 只能引用选中 finding 已提供的引用。
- 本批 `findings` 中每个有效 finding 必须且只能归入一个当前聚类；不能遗漏或重复；不要重新分配不在本批 findings 中的历史 finding。
- 证据不足或结论冲突时使用 needs_review，不编造根因。
- 输入 `findings` 和 `existing_clusters` 已提供完整聚类所需信息，不要用 grep 在 prompt.txt 中反复检索；找不到匹配的已有聚类时直接 `create_new`，直接输出 operations JSON。

## 操作

- `create_new`：新建聚类，必须提供 title、summary、analysis_task_ids。
- `assign_existing`：归入已有聚类，必须提供 cluster_id、analysis_task_ids。
- `merge`：合并已有聚类，提供 target_cluster_id 和 source_cluster_ids。
- `split`：拆分已有聚类，提供 cluster_id 和至少两个 groups；每组包含 title、summary、analysis_task_ids。
- `needs_review`：保存待复核结果；可提供已有 cluster_id，或提供新聚类的 title、summary 和 analysis_task_ids。

## 输出

仅输出一个 JSON 对象，不要 Markdown 代码块。不要直接创建或修改 Issue。

```json
{
  "operations": [
    {
      "operation": "create_new",
      "title": "聚类标题",
      "summary": "共同根因和适用边界",
      "analysis_task_ids": [1, 2],
      "reason": "归为一组的证据说明",
      "confidence": 0.9,
      "evidence_refs": ["log"]
    }
  ]
}
```
