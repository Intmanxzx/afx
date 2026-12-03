"use strict";
import { el, api, rkey, errorBox, time } from './core.js';
import { me } from './auth.js';

// Keep the key after a lost response; a changed payload starts a new operation.
export function retryableMutation() {
  let fingerprint = null, requestKey = null;
  return async (path, method, body) => {
    const next = JSON.stringify([path, method, body]);
    if (next !== fingerprint) { fingerprint = next; requestKey = rkey(); }
    const result = await api(path, {method, body:{...body, request_key:requestKey}});
    fingerprint = null; requestKey = null;
    return result;
  };
}

export function reportPanel(issueId) {
  const panel = el('section', {}, el('h3', {}, '问题分析报告'));
  const body = el('div', {class:'muted'}, '加载中…');
  panel.append(body);
  const load = async () => {
    try {
      const data = await api('/api/issues/' + issueId + '/report?limit=1');
      if (!panel.isConnected) return;
      const report = data.reports[0];
      body.replaceChildren(report ? el('pre', {class:'log'}, report.content) : el('p', {}, '尚无分析报告'));
      if (report) {
        const versions = el('div');
        const history = el('details', {}, el('summary', {}, '报告历史版本'), versions);
        let cursor = report.version, loading = false, loaded = false;
        const more = el('button', {onclick:async () => loadVersions()}, '加载更多');
        const loadVersions = async () => {
          if (loading) return;
          loading = true;
          try {
            const page = await api('/api/issues/' + issueId + '/report?limit=20&before=' + cursor);
            if (!history.isConnected) return;
            more.remove();
            versions.append(...page.reports.map(version => el('details', {},
              el('summary', {}, '版本 ' + version.version + ' · ' + version.actor + ' · ' + time(version.at)),
              el('pre', {class:'log'}, version.content))));
            if (!loaded && !page.reports.length) versions.append(el('p', {}, '暂无更早版本'));
            loaded = true; cursor = page.next_cursor;
            if (cursor) versions.append(more);
          } catch (err) { versions.append(errorBox(err), el('button', {onclick:loadVersions}, '重试')); }
          finally { loading = false; }
        };
        history.addEventListener('toggle', () => { if (history.open && !loaded) loadVersions(); });
        body.append(history);
      }
      if (me) body.append(el('button', {onclick:() => {
        const input = el('textarea', {rows:14, 'aria-label':'问题分析报告'});
        input.value = report?.content || '';
        const error = el('div');
        const mutate = retryableMutation();
        const save = el('button', {onclick:async () => {
          save.disabled = true;
          try {
            await mutate('/api/issues/' + issueId + '/report', 'PUT', {
              content:input.value, expected_report_id:data.current_report_id});
            await load();
          } catch (err) { error.replaceChildren(errorBox(err)); }
          finally { save.disabled = false; }
        }}, '保存新版本');
        body.replaceChildren(input, save, el('button', {onclick:load}, '取消'), error);
      }}, '编辑报告'));
    } catch (err) {
      if (panel.isConnected) body.replaceChildren(errorBox(err), el('button', {onclick:load}, '重试'));
    }
  };
  queueMicrotask(load);
  return panel;
}

export function assignmentEditor(caseId, done) {
  const target = el('input', {placeholder:'目标 issue ID；留空则新建', 'aria-label':'目标 issue ID'});
  const type = el('select', {}, ['HF','HA','HP','F','A','P','MF','MA','MP'].map(value => el('option', {value}, value)));
  const title = el('input', {placeholder:'新 issue 标题', maxlength:300});
  const report = el('textarea', {rows:5, placeholder:'填写问题现象、分析过程和已有结论；疑难问题必填'});
  const reason = el('input', {placeholder:'移动原因', maxlength:500});
  const field = (label, input, hint = null) => el('label', {class:'assignment-field'},
    el('span', {class:'assignment-label'}, label), input,
    hint ? el('span', {class:'muted small'}, hint) : null);
  const newIssue = el('div', {class:'issue-new-fields'},
    el('div', {class:'assignment-heading'}, '新建 issue'),
    el('div', {class:'assignment-new-row'}, field('问题类型', type), field('问题标题', title)),
    field('分析报告', report, '疑难问题需要填写分析报告，其余类型可选。'));
  target.addEventListener('input', () => { newIssue.hidden = !!target.value.trim(); });
  const error = el('div', {class:'assignment-error', 'aria-live':'polite'});
  const mutate = retryableMutation();
  let expected = null, loading = false;
  const loadMembership = async () => {
    if (loading) return;
    loading = true; submit.disabled = true;
    try {
      const data = await api('/api/cases/' + caseId + '/issue-assignment');
      expected = data.issue_ids; error.replaceChildren();
      submit.disabled = false;
    } catch (err) {
      error.replaceChildren(errorBox(err), el('button', {onclick:loadMembership}, '重新加载归属'));
    } finally { loading = false; }
  };
  const submit = el('button', {class:'primary', onclick:async () => {
    submit.disabled = true;
    try {
      if (expected === null) return;
      const body = {reason:reason.value, expected_issue_ids:expected};
      if (target.value.trim()) body.target_issue_id = target.value.trim();
      else Object.assign(body, {issue_type:type.value, title:title.value, report:report.value || null});
      const result = await mutate('/api/cases/' + caseId + '/issue-assignment', 'POST', body);
      await done(result.issue_id);
    } catch (err) {
      error.replaceChildren(errorBox(err), ...(err.status === 409
        ? [el("button", {onclick:loadMembership}, "重新加载归属")] : []));
    }
    finally { submit.disabled = false; }
  }}, '移动 case');
  submit.disabled = true;
  const panel = el('details', {class:'assignment-editor'},
    el('summary', {}, '移动 / 标记疑难问题'),
    el('div', {class:'assignment-body'},
      field('目标 issue ID', target, '填写已有 issue ID；留空时使用下方信息新建 issue。'),
      newIssue,
      el('div', {class:'assignment-footer'}, field('移动原因（可选）', reason), submit), error));
  panel.addEventListener('toggle', () => { if (panel.open && expected === null) loadMembership(); });
  return panel;
}

export function membershipHistory(issueId) {
  const body = el('div');
  let loaded = false, loading = false, before = null;
  const panel = el('details', {}, el('summary', {}, 'case 移动记录'), body);
  const load = async () => {
    if (loading) return;
    loading = true;
    try {
      const data = await api('/api/issues/' + issueId + '/membership-history?limit=20' + (before ? '&before=' + before : ''));
      if (!panel.isConnected) return;
      more.remove();
      body.append(...data.movements.map(m => el('p', {}, time(m.at) + ' · ' + m.actor + ' · case ' + m.case_id +
        ' · ' + (m.from_issue_id || '无') + ' → ' + (m.to_issue_id || '无') + ' · ' + m.source + ' ' + (m.reason || ''))));
      if (!data.movements.length && !loaded) body.append(el('p', {}, '暂无移动记录'));
      loaded = true; before = data.next_cursor;
      if (before) body.append(more);
    } catch (err) { body.append(errorBox(err), el('button', {onclick:load}, '重试')); }
    finally { loading = false; }
  };
  const more = el('button', {onclick:load}, '加载更多');
  panel.addEventListener('toggle', () => { if (panel.open && !loaded) load(); });
  return panel;
}


export function operationHistory(issueId) {
  const body = el('div');
  const panel = el('details', {}, el('summary', {}, 'issue 操作记录'), body);
  let cursor = null, loaded = false, loading = false;
  const more = el('button', {onclick:() => load()}, '加载更多');
  const load = async () => {
    if (loading) return;
    loading = true;
    try {
      const page = await api('/api/issues/' + issueId + '/operations?limit=20' + (cursor ? '&before=' + cursor : ''));
      if (!panel.isConnected) return;
      more.remove();
      body.append(...page.operations.map(op => el('p', {}, time(op.at) + ' · ' + op.actor + ' · ' + op.kind +
        ' · ' + (op.source_issue_id || '') + ' → ' + (op.target_issue_id || '') + ' ' + op.reason)));
      if (!loaded && !page.operations.length) body.append(el('p', {}, '暂无操作记录'));
      loaded = true; cursor = page.next_cursor;
      if (cursor) body.append(more);
    } catch (err) { body.append(errorBox(err), el('button', {onclick:load}, '重试')); }
    finally { loading = false; }
  };
  panel.addEventListener('toggle', () => { if (panel.open && !loaded) load(); });
  return panel;
}


export function eventHistory(issueId) {
  const body = el('div');
  const panel = el('details', {}, el('summary', {}, '事件'), body);
  let loaded = false, loading = false, cursor = null;
  const more = el('button', {onclick:() => load()}, '加载更多');
  const load = async () => {
    if (loading) return;
    loading = true;
    try {
      const page = await api('/api/issues/' + issueId + '/events?limit=20' + (cursor ? '&before=' + cursor : ''));
      if (!panel.isConnected) return;
      more.remove();
      body.append(...page.events.map(event => el('p', {}, time(event.at) + ' · ' + event.actor + ' · ' + event.kind + ' · ' + (event.detail || ''))));
      if (!loaded && !page.events.length) body.append(el('p', {}, '暂无事件'));
      loaded = true; cursor = page.next_cursor;
      if (cursor) body.append(more);
    } catch (err) {
      if (panel.isConnected && err.name !== 'AbortError') body.append(errorBox(err), el('button', {onclick:load}, '重试'));
    } finally { loading = false; }
  };
  panel.addEventListener('toggle', () => { if (panel.open && !loaded) load(); });
  return panel;
}


export function mergeEditor(issueId, done) {
  const target = el('input', {'aria-label':'合并目标 issue ID', placeholder:'同类型目标 issue ID'});
  const error = el('div'), mutate = retryableMutation();
  const submit = el('button', {onclick:async () => {
    if (!target.value.trim()) { error.replaceChildren(el('p', {}, '请输入目标 issue ID')); return; }
    submit.disabled = true;
    try {
      const result = await mutate('/api/issues/' + issueId + '/merge', 'POST', {into:target.value.trim()});
      await done(result.merged_into);
    } catch (err) { error.replaceChildren(errorBox(err)); }
    finally { submit.disabled = false; }
  }}, '确认合并');
  return el('details', {}, el('summary', {}, '合并到…'), target,
    el('p', {class:'muted small'}, '源 issue 的未完成任务会取消，领取会释放；历史和报告保留。目标 issue 的状态不变。'), submit, error);
}
