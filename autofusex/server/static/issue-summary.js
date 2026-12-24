import {el} from "./core.js";
import {statusChip} from "./widgets.js";
import {TREATMENTS} from "./result-filter.js";

export function issueClassification(issue) {
  if (issue.dimension === "accuracy") return el("span", { class: "chip warn" }, "精度失败");
  if (issue.dimension === "performance") return el("span", { class: "chip bad" }, "性能问题");
  if (issue.dimension === "case_issue") return el("span", { class: "chip gray" }, "用例问题");
  if (issue.classifications === undefined) return el("span", {class:"muted small"}, "分类加载中…");
  const classifications = issue.classifications || [];
  return classifications.length ? el("span", {}, classifications.map(statusChip))
    : el("span", { class: "chip gray" }, issue.current_case_count === 0 ? "无当前关联" : "未知");
}
export function accuracyReason(issue) {
  const raw = issue.category || issue.primary_category || "";
  const parts = raw.split("·").map(value => value.trim());
  if (parts.length < 5) return raw;
  const [primary, anomaly, severity, ratio, pattern] = parts;
  const anomalies = {finite:"有限值", nan:"NaN", inf:"Inf", "nan+inf":"NaN+Inf", unknown:"未知数值"};
  const patterns = {none:"无", all:"全量", contiguous:"连续", periodic:"周期", scattered:"离散"};
  const compact = value => ({nonfinite:"非有限值", unknown:"未知"}[value] || value.replaceAll("<=", "≤").replaceAll("-", "–"));
  return [primary, anomalies[anomaly] || anomaly, `超容差:${compact(severity)}`,
    `错误比例:${compact(ratio)}`, `错误形态:${patterns[pattern] || pattern}`].filter(Boolean).join("/");
}
export function treatmentChip(issue) {
  return el("span", { class: "chip priority-" + issue.treatment }, new Map(TREATMENTS).get(issue.treatment));
}
export function issueSummary(issue, reason = null) {
  reason ??= issue.dimension === "function" ? issue.log_summary || "" : issue.dimension === "accuracy" ? accuracyReason(issue) : issue.dimension === "case_issue" ? issue.log_summary || issue.title || "" : issue.category || "";
  return el("span", {class:"issue-summary"},
    el("span", {class:"issue-number" + (issue.similar_to ? " similar" : "")}, issue.issue_id),
    treatmentChip(issue), issueClassification(issue),
    el("span", {class:"issue-reason", title:reason}, reason.slice(0, 110)));
}
