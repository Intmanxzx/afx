"use strict";
import { el, api, rkey, errorBox, time } from './core.js';
import { me } from './auth.js';
import { assignmentTarget } from './assignment-target.js';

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
  const panel = el('details', {}, el('summary', {}, '问题分析报告'));
  const body = el('div', {class:'muted'}, '加载中…');
  panel.append(body);
  let loaded = false, loading = false;
  const load = async () => {
    if (loading) return;
    loading = true;
    try {
      const data = await api('/api/issues/' + issueId + '/report?limit=1');
      if (!panel.isConnected) return;
      const report = data.reports[0];
      loaded = true;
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
        const input = el('textarea', {rows:24, 'aria-label':'问题分析报告'});
        input.value = report?.content || '';
        const error = el('div');
        const mutate = retryableMutation();
        const save = el('button', {class:'primary', onclick:async () => {
          save.disabled = true;
          try {
            await mutate('/api/issues/' + issueId + '/report', 'PUT', {
              content:input.value, expected_report_id:data.current_report_id});
            await load();
          } catch (err) { error.replaceChildren(errorBox(err)); }
          finally { save.disabled = false; }
        }}, '保存');
        const actions = el('div', {class:'report-editor-actions'},
          save, el('button', {onclick:load}, '取消'));
        body.replaceChildren(el('div', {class:'report-editor'}, input, actions, error));
      }}, '编辑报告'));
    } catch (err) {
      if (panel.isConnected) body.replaceChildren(errorBox(err), el('button', {onclick:load}, '重试'));
    } finally { loading = false; }
  };
  panel.addEventListener('toggle', () => { if (panel.open && !loaded) load(); });
  return panel;
}

export function assignmentEditor(caseId, done, {npu_arch, task_id, issue_id, reassign = false} = {}) {
  const type = el('select', {'aria-label':'问题类型'}, [
    ['HF', '疑难功能问题'], ['HA', '疑难精度问题'], ['HP', '疑难性能问题'],
    ['F', '功能问题'], ['A', '精度问题'], ['P', '性能问题'], ['C', '用例问题'],
    ['MF', '纯AF-MLIR功能问题'], ['MA', '纯AF-MLIR精度问题'], ['MP', '纯AF-MLIR性能问题'],
  ].map(([value, description]) => el('option', {value}, value + ' - ' + description)));
  const title = el('input', {placeholder:'新 issue 标题', maxlength:300});
  const picker = assignmentTarget(type, title), target = picker.input;
  const report = el('textarea', {rows:5, placeholder:'填写问题现象、分析过程和已有结论；疑难问题必填'});
  const reason = el('input', {placeholder:'移动原因', maxlength:500});
  const field = (label, input) => el('label', {class:'assignment-field'},
    el('span', {class:'assignment-label'}, label), input);
  const error = el('div', {class:'assignment-error', 'aria-live':'polite'});
  const mutate = retryableMutation();
  const submitLabel = reassign ? '重新关联 issue' : '标记问题';
  const reasonLabel = task_id ? '标记原因（关闭后转移）' : '移动原因（可选）';
  const reasonField = field(reasonLabel, reason);
  let expected = null, existingIssue = null, loading = false;
  const loadMembership = async () => {
    if (loading) return;
    loading = true; expected = null; submit.disabled = true; type.disabled = true; target.disabled = true;
    try {
      const data = await api('/api/cases/' + caseId + '/issue-assignment' + (npu_arch ? '?npu_arch=' + encodeURIComponent(npu_arch) : ''));
      // A case without a current issue can still be marked when its latest results
      // are not passing (for example a regression target that lost AF coverage).
      if (!task_id && !data.issue_ids.length && !data.assignable) throw new Error(data.reason || '该 case 暂无当前关联问题');
      const current = await Promise.all(data.issue_ids.map(id => api('/api/issues/' + encodeURIComponent(id) + '?view=basic')));
      const dimensions = new Set(current.length ? current.map(issue => issue.issue_type.slice(-1)) : data.dimensions);
      const previousType = type.value;
      for (const option of type.options) { option.hidden = option.disabled = !task_id && !dimensions.has(option.value.slice(-1)); }
      const nextType = [...type.options].find(option => !option.disabled && option.value === previousType)?.value
        || [...type.options].find(option => !option.disabled)?.value;
      const previousIssue = existingIssue;
      existingIssue = task_id && issue_id && !reassign ? current.find(issue => issue.issue_id !== issue_id) : null;
      if (existingIssue) {
        type.value = existingIssue.issue_type;
        picker.pick(existingIssue);
      } else if (previousIssue || nextType !== previousType) {
        type.value = nextType;
        picker.reset();
      }
      const skip = Boolean(existingIssue);
      submit.textContent = skip ? '跳过问题' : submitLabel;
      reasonField.querySelector('.assignment-label').textContent = skip ? '跳过原因（可选）' : reasonLabel;
      type.disabled = target.disabled = report.disabled = skip;
      expected = data.issue_ids;
      error.replaceChildren();
      submit.disabled = false;
    } catch (err) {
      error.replaceChildren(errorBox(err), el('button', {onclick:loadMembership}, '重新加载归属'));
    } finally { loading = false; }
  };
  const submit = el('button', {class:'primary', onclick:async () => {
    submit.disabled = true;
    try {
      if (expected === null) return;
      const body = {reason:reason.value, expected_issue_ids:expected, task_id, npu_arch};
      if (existingIssue) Object.assign(body, {target_issue_id:existingIssue.issue_id, skip_existing:true});
      else if (target.value.trim()) body.target_issue_id = (await picker.resolve()).issue_id;
      else Object.assign(body, {issue_type:type.value, title:title.value, report:report.value || null});
      const result = await mutate('/api/cases/' + caseId + '/issue-assignment', 'POST', body);
      await done(result.issue_id);
      dialog.close();
    } catch (err) {
      error.replaceChildren(errorBox(err), ...(err.status === 409
        ? [el("button", {onclick:loadMembership}, "重新加载归属")] : []));
    }
    finally { submit.disabled = expected === null; }
  }}, submitLabel);
  submit.disabled = true;
  const escape = event => { if (event.key === 'Escape') dialog.close(); };
  const close = el('button', {onclick:() => dialog.close(), 'aria-label':'关闭标记问题窗口'}, '关闭');
  const dialog = el('dialog', {class:'assignment-dialog', 'aria-label':reassign ? '重新关联 issue' : '标记问题',
    onclick:event => event.stopPropagation(), onclose:() => {
      document.removeEventListener('keydown', escape);
      picker.hide();
      dialog.remove();
    }},
    el('div', {class:'assignment-dialog-header'}, el('h2', {}, reassign ? '重新关联 issue' : '标记问题'), close),
    el('div', {class:'assignment-body'},
      el('div', {class:'assignment-new-row'}, field('问题类型', type), picker.element),
      field('问题标题', title), field('分析报告', report),
      el('div', {class:'assignment-footer'}, reasonField, submit), error));
  const header = dialog.querySelector('.assignment-dialog-header');
  let drag = null;
  header.addEventListener('pointerdown', event => {
    if (event.button !== 0 || event.target.closest('button')) return;
    const rect = dialog.getBoundingClientRect();
    drag = {x:event.clientX - rect.left, y:event.clientY - rect.top};
    header.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  header.addEventListener('pointermove', event => {
    if (!drag) return;
    dialog.style.left = Math.max(0, Math.min(innerWidth - dialog.offsetWidth, event.clientX - drag.x)) + 'px';
    dialog.style.top = Math.max(0, Math.min(innerHeight - dialog.offsetHeight, event.clientY - drag.y)) + 'px';
    dialog.style.margin = '0';
  });
  header.addEventListener('lostpointercapture', () => { drag = null; });
  const trigger = el('button', {class:'assignment-trigger', 'aria-haspopup':'dialog', onclick:() => {
    const active = document.querySelector('.assignment-dialog[open]');
    if (active === dialog) { target.focus(); return; }
    active?.close();
    const container = trigger.closest('table') || trigger.parentElement;
    dialog.style.left = ''; dialog.style.top = ''; dialog.style.margin = '';
    dialog.style.width = Math.max(320, container.getBoundingClientRect().width) + 'px';
    document.body.append(dialog);
    dialog.show();
    document.addEventListener('keydown', escape);
    loadMembership();
  }}, reassign ? '修改' : '标记问题');
  return trigger;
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
