from pathlib import Path
import shutil
import subprocess

import pytest


def test_case_issue_failure_type_ui():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/page-runs.js").read_text()
    for text in ('case_issue: "用例问题"', '["case_issue", run.case_issue_failed || 0]',
                 'item.case_issue_fail_count', '"精度失败", "用例问题"'):
        assert text in source
    helpers = source[source.index("const FAILURE_TYPE_LABEL"):source.index("function frameworkChip(")]
    harness = r'''
const assert = require('assert');
const el = (tag, attrs, ...children) => ({tag, attrs: attrs || {}, children: children.flat(Infinity)});
const fmt = value => String(value);
const text = value => Array.isArray(value)
  ? value.map(text).join(' ') : value && typeof value === 'object' ? text(value.children) : String(value ?? '');
'''
    assertions = r'''
const chip = failureTypeChip('case_issue');
assert.strictEqual(text(chip), '用例问题');
assert.strictEqual(chip.attrs.class, 'chip gray');
const breakdown = failureBreakdown({case_issue_failed: 2, function_failed: 1});
assert(text(breakdown).includes('用例问题 2'));
assert(text(breakdown).includes('功能失败 1'));
assert.strictEqual(failureBreakdown({}), '—');
'''
    subprocess.run([node, "-e", harness + helpers + assertions],
                   check=True, capture_output=True, text=True)


def test_case_issue_problem_list_ui_labels():
    repair = Path("autofusex/server/static/page-repair.js").read_text()
    summary = Path("autofusex/server/static/issue-summary.js").read_text()
    actions = Path("autofusex/server/static/issue-actions.js").read_text()
    assert 'case_issue: "用例问题"' in repair
    assert '{ value: ["case_issue"], label: "用例问题" }' in repair
    assert 'case_issue:"用例问题"' in repair
    assert 'issue.dimension === "case_issue"' in summary
    assert "['C', '用例问题']" in actions


def test_issue_owner_assignment_and_transfer_ui():
    repair = Path("autofusex/server/static/page-repair.js").read_text()
    for text in ("批量分配", "批量转发", "批量认领", "上一处理人", "/api/issues/assign", "/api/issues/transfer",
                 "openOwnerDialog", "openOwnerDialog([issue.issue_id], \"assign\")",
                 "openOwnerDialog([issue.issue_id], \"transfer\")", "搜索责任人", "owner-picker-option",
                 "openDrawer(", "request_key", "issueRootCauseCell", "复制问题根因", "/api/issues/claim-many",
                 '["当前处理人", "操作"]'):
        assert text in repair


def test_issue_page_uses_total_count_endpoint():
    repair = Path("autofusex/server/static/page-repair.js").read_text()
    assert 'view: "count"' in repair
    assert "countData.total" in repair
