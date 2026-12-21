"use strict";
// 平台运维: client fleet, per-user throughput, hourly chart, platform settings and
// per-user task configuration.
import { el, svg, api, rkey, time, fmt, label, archLabel, BACKEND_LABEL } from "./core.js";
import { PAGES, render, openCase, go } from "./router.js";
import { me, isAdmin } from "./auth.js";
import { loadRegion } from "./async-region.js";

PAGES.ops = async (root, params) => {
  const data = await api("/api/ops/summary?scope=all");
  const mb = Object.values(data.db_bytes).reduce((a, b) => a + b, 0) / 1048576;
  root.append(el("div", { class: "tiles" }, [["在线客户端", fmt(data.online_clients)], ["近 24 小时执行", fmt(data.executions_24h), "按执行发生时间统计，不含 CPU 基线；含复测"], ["待上传", fmt(data.pending_uploads)],
    ["复测队列", `${fmt(data.retest_queue.pending || 0)} 等待 / ${fmt(data.retest_queue.leased || 0)} 执行中`], ["数据库", mb.toFixed(1) + " MB"]].map(([k, v, tip]) =>
    el("div", { class: "tile", "data-tooltip": tip }, el("div", { class: "v" }, v), el("div", { class: "k" }, k)))));
  const makeClientRows = () => data.clients.map(c => el("tr", {},
    el("td", {}, el("span", { class: "chip " + (c.online ? "ok" : "gray") }, c.online ? "在线" : "离线")),
    el("td", {}, el("b", {}, c.display_name || "—"),
      c.blocked_tasks ? el("div", { class: "small" }, el("span", { class: "chip warn", "data-tooltip": "该客户端的环境指纹与名下等待中的补跑任务不一致，这些任务无法被领取。请在复测记录中取消或撤销对应任务。" }, "环境已变化，" + fmt(c.blocked_tasks) + " 个任务无法领取")) : null),
    el("td", { class: "small", style: { width: "160px", maxWidth: "160px", whiteSpace: "normal", overflowWrap: "anywhere" }, "data-tooltip": c.client_home || "客户端尚未上报目录" }, c.client_home || "未上报"),
    el("td", {}, archLabel(c.npu_arch)),
    el("td", {}, c.card_count == null ? "未上报" : fmt(c.card_count)),
    el("td", {}, c.afx_version || "—", c.afx_version && data.latest_afx_version && c.afx_version !== data.latest_afx_version ? el("span", { class: "chip warn", style: { marginLeft: "4px" } }, "落后") : null,
      c.target_afx_version && c.update_status ? el("span", { class: "chip info" }, ({queued:"等待升级",running:"升级中",activating:"切换中"})[c.update_status.state] || "升级中") : null,
      c.target_afx_version ? el("span", { class: "chip info", style: { marginLeft: "4px" } }, "→ " + c.target_afx_version) : null),
    el("td", { class: "small backend-versions", "data-tooltip": "AF = Autofuse（cann + pyautofuse/codegen 复合 sha256 前 3 位 + 较新更新时间）；Torch = TorchNPU；Triton = TritonNPU" },
      [["AF", "autofuse"], ["TF", "tensorflow", "tf"], ["Torch", "torch-npu"], ["Triton", "triton-ascend", "triton-npu"]].map(([name, ...keys]) =>
        el("div", {}, name + ": " + (keys.map(k => c.backend_versions?.[k]).find(Boolean) || "未上报")))),
    el("td", {}, clientControls(c, data.latest_afx_version, "status")),
    el("td", {}, clientControls(c, data.latest_afx_version, "actions")),
    el("td", { class: "small", "data-tooltip": "客户端主动上报的心跳时间；在线状态按此字段判断" }, c.last_heartbeat_at ? time(c.last_heartbeat_at) : "未收到心跳")
  ));
  const clientsTable = el("table", { class: "grid client-fleet" },
    el("thead", {}, el("tr", {}, ["状态", "节点", "客户端目录", "芯片", "NPU数", "afx", "后端版本", "执行状态", "操作", "最后心跳"].map(t => el("th", {}, t)))),
    el("tbody", {}, makeClientRows())
  );
  const latestVersion = el("span", { class: "small", "aria-live": "polite" }, "最新版本 " + (data.latest_afx_version || "暂未获取"));
  const versionError = el("span", { class: "small", role: "alert" });
  const refreshVersion = el("button", { class: "mini-btn", type: "button", "aria-label": "刷新客户端最新版本", onclick: async () => {
    refreshVersion.disabled = true;
    refreshVersion.textContent = "查询中…";
    versionError.textContent = "";
    try {
      const result = await api("/api/ops/client-version");
      data.latest_afx_version = result.latest_afx_version;
      latestVersion.textContent = "最新版本 " + data.latest_afx_version;
      clientsTable.tBodies[0].replaceChildren(...makeClientRows());
    } catch (err) { versionError.textContent = err.message; }
    finally { refreshVersion.disabled = false; refreshVersion.textContent = "刷新"; }
  } }, "刷新");
  const clientsPanel = el("section", { class: "panel" },
    el("h2", {}, "客户端", el("span", { class: "spacer" }), latestVersion, refreshVersion, versionError),
    el("div", { class: "table-wrap" }, clientsTable)
  );
  root.append(clientsPanel);
  const efficiencyRegion = el("div");
  root.append(efficiencyRegion);
  loadRegion(efficiencyRegion, () => api("/api/ops/efficiency"), efficiencyData => {
  const efficiencyUsers = new Map((efficiencyData.users || []).map(u => [u.user_id, u]));
  const overviewRows = (data.users || []).map(u => {
    const e = efficiencyUsers.get(u.user_id) || {};
    const clients = data.clients.filter(c => c.user_id === u.user_id);
    const pendingUploads = clients.reduce((sum, c) => sum + (c.pending_uploads || 0), 0);
    return el("tr", {},
      el("td", {}, u.user_id), el("td", {}, fmt(u.online_clients) + "/" + fmt(u.clients)),
      el("td", {}, u.npu_total == null ? "未上报" : fmt(u.npu_used) + "/" + fmt(u.npu_total)), el("td", {}, fmt(u.executions_10m)),
      el("td", {}, Number(u.cases_per_minute || 0).toFixed(2)),
      el("td", {}, fmt(u.executions_24h) + "/" + fmt(u.uploads_24h)), el("td", {}, fmt(pendingUploads)), el("td", {}, fmt(e.success)),
      el("td", {}, fmt(e.completed)), el("td", {}, fmt(e.failed)), el("td", {}, fmt(e.case_errors)),
      el("td", {}, e.success_per_minute == null ? "—" : Number(e.success_per_minute).toFixed(2)));
  });
  const overviewPanel = el("section", { class: "panel" }, el("h2", {}, "用户运行概览"),
    el("p", { class: "muted small" }, "用例指标按总览页面口径：同一 case 在不同后端或重复执行只计 1 个唯一用例；近 10 分钟用例按最近执行过的唯一 case 计数。客户端显示在线数/总数，NPU 显示当前运行任务使用数/机器总数。24 小时执行/上传中的执行和上传均为最近 24 小时累计。完成 Shape = 成功 + 失败；成功要求功能通过且精度未失败，Shape 按后端和运行计数，动态用例可包含多个 Shape。Case 错误指唯一用例在统计窗口内没有任何 Shape 明细且至少一次执行失败。"),
    el("div", { class: "table-wrap" }, el("table", { class: "grid" },
      el("thead", {}, el("tr", {}, ["用户", "客户端（在线/总数）", "NPU 使用/总数", "近 10 分钟用例", "用例/分钟", "24 小时执行/上传", "待上传", "成功 Shape", "完成 Shape", "失败 Shape", "错误用例", "成功 Shape/min"].map(t => el("th", {}, t)))),
      el("tbody", {}, overviewRows.length ? overviewRows : [el("tr", {}, el("td", { colspan: 12, class: "empty" }, "暂无用户运行数据"))]))));
  efficiencyRegion.replaceChildren(overviewPanel);
  });
  root.append(el("section", { class: "panel" }, el("h2", {}, "近 48 小时吞吐（用例/小时）"), hourly(data.hourly)));
  if (!me) return;
  const tabs = [["tasks","任务配置"], ...(isAdmin() ? [["platform","平台配置"],["environment","环境配置"],["rules","分类规则"],["jobs","刷新记录"]] : [])];
  const area = el("section"); area.dataset.custom = "1";
  const body = el("div", {role:"tabpanel"});
  const cache = new Map(); let ticket = 0;
  const nav = el("nav", {class:"toolbar", role:"tablist"});
  const select = async (id, job=null, updateUrl=true) => {
    if (!tabs.some(t => t[0] === id)) id = "tasks";
    const current = ++ticket;
    if (updateUrl) {
      const query = new URLSearchParams({tab:id}); if (job) query.set("job",job);
      history.replaceState(null,"", "#ops?" + query);
    }
    for (const button of nav.children) {
      button.classList.toggle("primary",button.dataset.tab===id);
      button.setAttribute("aria-selected",String(button.dataset.tab===id));
    }
    const key = id === "jobs" ? id + ":" + (job || "") : id;
    if (cache.has(key)) { const panel = cache.get(key); body.replaceChildren(panel); if (panel.refreshJob) panel.refreshJob(); return; }
    body.replaceChildren(el("p", {role:"status"}, "加载配置中……"));
    try {
      const panel = id === "tasks" ? await taskConfigurationPanel() : id === "jobs" ? await classificationJobsPanel(job,select) : id === "environment" ? await environmentConfigurationPanel() : await settingsPanel(id,select);
      cache.set(key,panel);
      if (current === ticket) body.replaceChildren(panel);
    } catch (err) {
      if (current === ticket) body.replaceChildren(el("div",{class:"error-box"},err.message),el("button",{onclick:() => select(id,job)},"重试"));
    }
  };
  for (const [id,title] of tabs) nav.append(el("button", {role:"tab", "data-tab":id, onclick:() => select(id)},title));
  area.append(nav,body); root.append(area);
  await select(params.get("tab") || "tasks",params.get("job"),false);
};

async function environmentConfigurationPanel() {
  const data = await api('/api/environment-config');
  const fields = [
    ['environment.cann_toolkit', 'CANN Toolkit 日构建版本'],
    ['environment.cann_ops', 'CANN OPS 日构建版本'],
    ['environment.python', 'Python 稳定版本'],
    ['environment.torch', 'Torch 稳定版本'],
    ['environment.torch_npu', 'Torch-NPU 日构建版本'],
    ['environment.triton', 'Triton 稳定版本'],
    ['environment.triton_ascend', 'Triton Ascend 日构建版本'],
  ];
  const inputs = {};
  const grid = el('div', {class:'config-grid'});
  for (const [key, title] of fields) {
    inputs[key] = el('input', {type:'text', value:data[key]?.value || '', autocomplete:'off'});
    grid.append(el('label', {}, el('span', {}, title), inputs[key]));
  }
  const graph = data['environment.graph_autofusion']?.value || {source:'cann_toolkit', version:data['environment.cann_toolkit']?.value || ''};
  const graphVersion = el('input', {type:'text', value:graph.version || '', autocomplete:'off'});
  const graphSource = el('select', {}, el('option', {value:'cann_toolkit'}, '日构建版本：复用 CANN Toolkit'), el('option', {value:'pipeline'}, '流水线版本（PR 号）'));
  graphSource.value = graph.source;
  const syncGraphVersion = () => { graphVersion.disabled = graphSource.value === 'cann_toolkit'; if (graphVersion.disabled) graphVersion.value = inputs['environment.cann_toolkit'].value.trim(); };
  graphSource.addEventListener('change', syncGraphVersion);
  inputs['environment.cann_toolkit'].addEventListener('input', syncGraphVersion);
  syncGraphVersion();
  grid.append(el('fieldset', {}, el('legend', {}, 'Graph-AutoFusion'), el('label', {}, el('span', {}, '版本来源'), graphSource), el('label', {}, el('span', {}, '版本或 PR 号'), graphVersion)));
  const notice = el('span', {class:'small', role:'status'});
  const save = async () => {
    const changes = {}; const base = {};
    for (const [key] of fields) { const value = inputs[key].value.trim(); if (value !== data[key]?.value) { changes[key] = value; base[key] = data[key].revision; } }
    const graphValue = {source:graphSource.value, version:graphVersion.value.trim()};
    if (JSON.stringify(graphValue) !== JSON.stringify(graph)) { changes['environment.graph_autofusion'] = graphValue; base['environment.graph_autofusion'] = data['environment.graph_autofusion']?.revision; }
    if (!Object.keys(changes).length) { notice.textContent = '没有需要保存的修改'; return; }
    try { await api('/api/admin/environment-config', {method:'PUT', body:{changes, base_revisions:base}}); notice.textContent = '已保存'; }
    catch (err) { notice.textContent = err.message; }
  };
  return el('section', {class:'panel config-panel'}, el('h2', {}, '环境配置'), el('p', {class:'config-intro'}, '统一管理客户端准备环境时使用的组件版本。版本值支持手写日构建日期、稳定版本或流水线 PR 号。'), el('div', {class:'config-actions config-actions-top'}, el('button', {class:'primary', onclick:save}, '保存配置'), notice), grid);
}
function clientControls(client, latestVersion, part = null) {
  const fresh = client.online && client.daemon_state_at && Date.now() - client.daemon_state_at < 300000;
  const state = { running: "运行中", stopped: "已停止" }[client.daemon_state];
  let status = el("span", { class: "chip " + (fresh && client.daemon_state === "running" ? "ok" : "gray"),
    "data-tooltip": client.daemon_state_at ? "状态上报时间：" + time(client.daemon_state_at) : "等待客户端上报任务状态" },
    state || "状态未上报");
  if (client.workload_states?.fuzz && client.workload_states?.retest) {
    const labels = { running: "已开启", stopped: "已停止", stopping: "停止中", error: "异常" };
    status = el("span", {style: {display: "inline-flex", flexDirection: "column", alignItems: "flex-start", gap: "4px"}},
      ...[["fuzz", "Fuzz"], ["retest", "复测"]].map(([name, label]) => {
        const value = client.workload_states[name].state;
        const activity = client.workload_states[name].activity;
        const recent = activity && Date.now() / 1000 - activity.at < 120;
        if (name === 'retest' && fresh && value === 'running' && recent &&
            ['no_matching_tasks', 'unavailable'].includes(activity.phase)) {
          const unavailable = activity.unavailable?.length ? '；不可用：' + activity.unavailable.join(', ') : '';
          return el('span', {class: 'chip ' + (activity.phase === 'unavailable' ? 'gray' : 'ok'),
            'data-tooltip': (activity.phase === 'unavailable' ? '无可用后端' : '最近一次领取：无匹配任务') + unavailable},
            activity.phase === 'unavailable' ? '复测：无可用后端' : '复测：已开启，空闲');
        }
        return el("span", {class: "chip " + (fresh && value === "running" ? "ok" : "gray")},
          `${label}：${name === "retest" && fresh ? ({running: "执行中", waiting_receipt: "等待回执", idle: "已开启，空闲", unknown: "待确认"}[client.retest_activity] || labels[value] || "未知") : labels[value] || "未知"}`);
      }));
  }
  if (!me || !(isAdmin() || client.mine)) return part === "actions" ? el("span", {}, "—") : status;
  const column = () => el("div", { style: { display: "flex", flexDirection: "column", gap: "4px", alignItems: "stretch" } });
  const toggles = column(), maintenance = column();
  const actions = el("div", { class: "fleet-actions", style: { display: "flex", gap: "4px" } }, toggles, maintenance);
  const supported = !!client.workload_states?.fuzz && !!client.workload_states?.retest;
  for (const [workload, label] of [["fuzz", "fuzz"], ["retest", "复测"]]) {
    const pending = client.workload_controls?.[workload];
    const actual = client.workload_states?.[workload]?.state;
    const running = (pending?.state || actual || client.daemon_state) === "running";
    const state = running ? "stopped" : "running";
    toggles.append(el("button", { class: "mini-btn fleet-btn", disabled: !supported || !!client.target_afx_version || actual === "stopping",
      "data-tooltip": !supported ? "客户端需升级后才能独立控制 Fuzz 和复测" : pending ? "指令已下发，等待客户端确认" : "", onclick: async event => {
      const button = event.currentTarget;
      button.disabled = true;
      try {
        await api("/api/clients/daemon", { method: "POST", body: { request_key: rkey(), client_id: client.client_id, workload, state } });
        render();
      } catch (err) { button.disabled = false; alert(err.message); }
    } }, (running ? "停" : "启") + label));
  }
  const canUpgrade = isAdmin() && latestVersion && client.afx_version !== latestVersion && !client.target_afx_version;
  maintenance.append(el("button", { class: "mini-btn fleet-btn", disabled: !canUpgrade,
    "data-tooltip": client.target_afx_version ? "正在升级" : !isAdmin() ? "仅管理员可升级" : !latestVersion ? "等待获取最新版本" : client.afx_version === latestVersion ? "已是最新版本" : "", onclick: async event => {
    const button = event.currentTarget;
    if (!confirm(`将客户端 ${client.display_name || client.client_id} 停止后升级到 ${latestVersion}，继续吗？`)) return;
    button.disabled = true;
    try { await api("/api/admin/clients/update", { method: "POST", body: { request_key: rkey(), client_ids: [client.client_id] } }); render(); }
    catch (err) { button.disabled = false; alert(err.message); }
  } }, "升级"));
  if (isAdmin() && !client.online) maintenance.append(el("button", { class: "danger mini-btn fleet-btn", onclick: async event => {
    if (!confirm(`删除离线客户端 ${client.display_name || client.client_id}？`)) return;
    const button = event.currentTarget;
    button.disabled = true;
    try { await api(`/api/admin/clients/${client.client_id}`, { method: "DELETE" }); render(); }
    catch (err) { button.disabled = false; alert(err.message); }
  } }, "删除"));
  const pending = { running: "启动中（等待回执）", stopped: "停止中（等待回执）", restart: "重启中（等待回执）" }[client.target_daemon_state];
  const statuses = el("div", { style: { display: "flex", flexDirection: "column", gap: "4px", alignItems: "flex-start" } },
    status, ...Object.entries(client.workload_controls || {}).map(([name, command]) =>
      el("span", {class: "chip info"}, `${name === "fuzz" ? "Fuzz" : "复测"}${command.state === "running" ? "启动" : "停止"}中（等待回执）`)), pending ? el("span", { class: "chip info" }, pending) : null,
    client.target_afx_version && client.update_status?.phase === "stop_timeout" ? el("span", { class: "chip danger" }, "停止失败") : null,
    client.target_afx_version && client.update_status?.phase === "upgrade_timeout" ? el("span", { class: "chip danger" }, "升级失败") : null);
  return part === "status" ? statuses : part === "actions" ? actions : el("div", {}, statuses, actions);
}
// One bar per hour for the last 48 hours, counted by unique case IDs when they ran.
function hourly(series) {
  if (!series.length) return el("div", { class: "empty" }, "暂无执行数据");
  const W = 900, H = 170, pad = 26, bottom = 22, max = Math.max(1, ...series.map(s => s.cases || 0));
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "hourly throughput" });
  const bw = (W - 2 * pad) / 48, plotH = H - pad - bottom;
  const last = Math.floor(Date.now() / 3600000);
  const hourText = h => { const d = new Date(h * 3600000); return `${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:00`; };
  root.append(svg("line", { x1: pad, x2: W - pad, y1: H - bottom, y2: H - bottom, stroke: "var(--line, #8884)", "stroke-width": 1 }));
  const byHour = new Map(series.map(s => [s.hour, s]));
  for (let i = 0; i < 48; i++) {
    const hour = last - (47 - i), s = byHour.get(hour) || { cases: 0 };
    const h = s.cases ? Math.max(2, plotH * s.cases / max) : 0;
    if (h) root.append(svg("rect", { x: pad + i * bw, y: H - bottom - h, width: Math.max(1, bw - 2), height: h, fill: "var(--accent)" }));
    // Full-height transparent hit area per hour, so empty and tiny bars can be hovered too (the custom tooltip reads data-tooltip).
    root.append(svg("rect", { x: pad + i * bw, y: pad, width: bw, height: H - bottom - pad, fill: "transparent", "pointer-events": "all",
      "data-tooltip": `${hourText(hour)}\n${s.cases || 0} 个用例` }));
  }
  for (const k of [0, 12, 24, 36, 47]) root.append(svg("text", { x: pad + k * bw + bw / 2, y: H - 6, "text-anchor": k === 0 ? "start" : k === 47 ? "end" : "middle", class: "muted small" }, hourText(last - (47 - k))));
  root.append(svg("text", { x: pad, y: 14 }, `峰值 ${max} 个用例/小时`));
  return root;
}
async function settingsPanel(mode = "platform", selectTab = (tab,job) => go("ops", {tab,job})) {
  const [settings, pins, ruleData] = await Promise.all([api("/api/settings"), api("/api/regression/pins"), api("/api/admin/classification/rules")]);
  const fields = [["perf.tie_threshold", "Kernel 持平阈值", "number", "0.01", "判定性能差异接近持平的比例阈值。"], ["regression.budget", "回归默认预算", "number", "1", "每个问题默认抽取的回归用例总数。"], ["regression.max_budget", "单问题回归上限", "number", "1", "单个问题允许的最大回归用例数。"],
    ["issue.perf_anchor", "性能对比基准后端", "select", null, "自定义性能对比的基准后端，不是测试任务的执行后端。", ["cpu", "af-legacy", "af-mlir", "triton-npu", "eager-npu"]], ["issue.perf_slowdown", "性能问题阈值（倍）", "number", "0.1", "被测后端慢于基准达到该倍数时生成性能问题。"], ["issue.lease_days", "问题租约（天）", "number", "1", "Agent 领取问题后的最长占用时间。"]];
  for (const [kind, label] of [['verify', '验证'], ['regress', '回归'], ['retest', '复测'], ['fuzz', '普通 Fuzz']]) {
    fields.push(['scheduling.priority.' + kind, label + '优先级', 'number', '1', '0–1000，数值越大越优先；不强行抢占正在执行的阶段。']);
  }
  const inputs = {};
  const grid = el("div", { class: "config-grid" });
  for (const [key, text, type, step, desc, options] of fields) {
    inputs[key] = type === "select" ? el("select", {}, options.map(v => el("option", {value:v}, BACKEND_LABEL[v] || v))) : el("input", { type, step, value: settings[key].value });
    inputs[key].value = settings[key].value;
    grid.append(el("label", {class:"config-field"}, el("span", {class:"config-label"}, text), el("span", {class:"config-help"}, desc), inputs[key]));
  }
  const shares = settings["regression.shares"].value;
  const shareInputs = {};
  grid.append(el("label", {class:"config-field config-share-field"}, el("span", {class:"config-label"}, "回归四层占比"), el("span", {class:"config-help"}, "控制邻域、哨兵、历史和随机用例在回归任务中的比例。"), el("span", {class:"toolbar"}, Object.entries({ neighbor: "邻域", sentinel: "哨兵", history: "历史", random: "随机" }).map(([k, t]) => {
    shareInputs[k] = el("input", { type: "number", min: 0, max: 100, value: shares[k], style: { width: "70px" } }); return el("label", {}, t, " ", shareInputs[k]); }))));
  const out = el("div");
  const rulesText = el("textarea", { rows: 8, style: { width: "100%", fontFamily: "monospace" }, value: JSON.stringify(ruleData.rules || [], null, 2) });
  rulesText.value = JSON.stringify(ruleData.rules || [], null, 2);
  const ruleOut = el("div", {role: "status", "aria-live": "polite", class: "panel"}, "预览结果将在这里显示。预览不会修改数据。");
  let ruleBusy = false;
  const ruleButtons = [];
  let remoteBusy = Boolean(ruleData.busy);
  const setRuleBusy = () => ruleButtons.forEach(button => { button.disabled = ruleBusy || remoteBusy; });
  const ruleButton = (props, text) => { const button = el("button", props, text); ruleButtons.push(button); setRuleBusy(); return button; };
  const pollBusy = async () => {
    if (!rulesText.isConnected) return;
    try { remoteBusy = Boolean((await api("/api/admin/classification/rules")).busy); setRuleBusy(); }
    catch (_) { /* Retry on the next poll. */ }
    finally { if (rulesText.isConnected) setTimeout(pollBusy, 3000); }
  };
  setTimeout(pollBusy, 3000);
  let ruleRevision = ruleData.revision;
  let preview = null;
  const backups = el("select", {}, el("option", {value:""}, "选择历史备份"), (ruleData.history || []).map(h => el("option", {value:String(h.id)}, "版本 " + h.revision + " · " + time(h.at))));
  const restoreBackup = () => {
    const h = (ruleData.history || []).find(h => String(h.id) === backups.value);
    if (h) { rulesText.value = JSON.stringify(h.rules, null, 2); ruleOut.textContent = "已载入备份，保存后恢复生效"; }
  };
  const saveRules = async apply => {
    if (ruleBusy) return;
    ruleBusy = true;
    setRuleBusy();
    ruleOut.textContent = !apply ? "正在预览，请稍候……只读取日志摘要，不会修改数据。" : "正在保存规则，请稍候……";
    try {
      const rules = JSON.parse(rulesText.value);
      if (apply === true && (!preview || preview.text !== rulesText.value)) throw new Error('请先预览当前规则，再提交已确认的记录');
      if (!apply) {
        const r = await api("/api/admin/classification/refresh", { method: "POST", body: { rules, apply: false } });
        preview = {id:r.preview_id, text:rulesText.value};
        const counts = new Map();
        for (const c of r.changes || []) counts.set(c.rule_id, (counts.get(c.rule_id) || 0) + 1);
        ruleOut.replaceChildren(el("h4", {}, `预览完成：待更新 ${r.count} 条`),
          el("p", {}, r.count ? "预览未修改数据。以下展示前 50 条记录。" : "没有需要更新的记录：规则未命中，或命中记录已是目标分类。"),
          el("div", {class:"toolbar"}, [...counts].map(([id,n]) => el("span", {class:"chip info"}, `${id}：${n}`))),
          el("div", {class:"table-wrap"}, el("table", {class:"grid"},
            el("thead", {}, el("tr", {}, ["用例","规则","原分类","新分类","日志摘要"].map(x => el("th", {}, x)))),
            el("tbody", {}, (r.changes || []).slice(0,50).map(c => el("tr", {},
              el("td", {}, el("a", {href:"#case?key=" + encodeURIComponent(c.case_key) + "&exec=" + encodeURIComponent(c.exec_uuid)}, c.case_key || c.exec_uuid)),
              el("td", {}, c.rule_id), el("td", {}, c.before.slice(0,3).join(" / ")), el("td", {}, c.after.slice(0,3).join(" / ")), el("td", {}, c.log_summary)))))));
        return;
      }
      const saved = await api("/api/admin/classification/rules", { method: "PUT", body: { rules, base_revision: ruleRevision } });
      ruleRevision = saved["classification.rules"].revision;
      rulesText.value = JSON.stringify(saved["classification.rules"].value, null, 2);
      const latest = await api("/api/admin/classification/rules");
      ruleData.history = latest.history;
      backups.replaceChildren(el("option", {value:""}, "选择历史备份"), latest.history.map(h => el("option", {value:String(h.id)}, "版本 " + h.revision + " · " + time(h.at))));
      if (apply === "save") { ruleOut.textContent = "已保存并自动备份上一版本，新上报数据立即生效"; return; }
      const job = await api("/api/admin/classification/jobs", {method:"POST", body:{request_key:rkey(), rules:saved["classification.rules"].value, preview_id:preview.id}});
      await selectTab("jobs",job.job_id);
    } catch (err) { ruleOut.replaceChildren(el("div", {class:"error-box",role:"alert"}, String(err.message || err))); }
    finally { ruleBusy = false; setRuleBusy(); }
  };
  const save = async () => {
    const changes = {}, base = {};
    for (const [key, , type] of fields) { const v = type === "number" ? Number(inputs[key].value) : inputs[key].value.trim(); if (JSON.stringify(v) !== JSON.stringify(settings[key].value)) { changes[key] = v; base[key] = settings[key].revision; } }
    const newShares = Object.fromEntries(Object.entries(shareInputs).map(([k, i]) => [k, Number(i.value)]));
    if (JSON.stringify(newShares) !== JSON.stringify(shares)) { changes["regression.shares"] = newShares; base["regression.shares"] = settings["regression.shares"].revision; }
    if (!Object.keys(changes).length) { out.replaceChildren(el("span", { class: "muted" }, "没有改动")); return; }
    try { await api("/api/admin/settings", { method: "PUT", body: { changes, base_revisions: base } }); out.replaceChildren(el("span", { class: "chip ok" }, "已保存")); }
    catch (err) { out.replaceChildren(el("div", { class: "error-box" }, String(err.message || err))); }
  };
  const loadBuiltin = () => {
    try {
      const current = JSON.parse(rulesText.value), ids = new Set(current.map(r => r.id));
      rulesText.value = JSON.stringify([...current, ...(ruleData.builtin_rules || []).filter(r => !ids.has(r.id))], null, 2);
      ruleOut.textContent = "已补全内置规则，现有编辑已保留";
    } catch (err) { ruleOut.textContent = err.message; }
  };
  const platform = el("section", { class: "panel config-panel" }, el("h2", {}, "平台配置"), el("div", { class: "config-actions config-actions-top" }, el("button", { class: "primary", onclick: save }, "保存配置"), out), grid);
  if (mode === "rules") return el("section", {class:"panel config-panel"}, el("h3", {}, "日志分类规则"), el("p", { class: "config-intro" }, "规则会同时用于新上报数据和存量刷新；匹配字段是页面显示的日志摘要。"), el("div", { class: "config-actions" }, el("button", { onclick: loadBuiltin }, "补全内置规则"), backups, el("button", {onclick:restoreBackup}, "载入备份")), rulesText, el("div", { class: "config-actions" }, ruleButton({ onclick: () => saveRules(false) }, "预览命中"), ruleButton({onclick:() => saveRules("save")}, "保存规则"), ruleButton({ class: "primary", onclick: () => saveRules(true) }, "保存并刷新"), ruleOut));
  return el("div", {}, platform,
    el("h3", {}, `全局与特征必选回归用例（${pins.length}）`),
    pins.length ? el("table", { class: "grid" }, el("tbody", {}, pins.map(p => el("tr", {}, el("td", {}, p.scope === "global" ? "全局" : p.scope_value), el("td", {}, el("a", { href: "#", class: "mono small", onclick: e => { e.preventDefault(); openCase(p.case_key); } }, p.case_key)),
      el("td", { class: "small" }, p.reason || ""), el("td", { class: "small" }, p.added_by), el("td", {}, el("button", { class: "danger", onclick: async () => {
        try { await api("/api/regression/pins/" + p.pin_id, { method: "DELETE", body: { request_key: rkey() } }); render(); } catch (err) { alert(err.message); } } }, "移除")))))) : el("div", { class: "muted" }, "在问题发现页选中用例后可加入回归集"));
}

async function taskConfigurationPanel() {
  const actions = el("div", {class:"config-actions config-actions-top"});
  const body = el("div", {}), notice = el("div", {role:"status"});
  const panel = el("section", {class:"panel config-panel"},
    el("h2", {}, "Fuzz Profile 配置"),
    actions,
    el("p", {class:"config-intro"}, "所有新 Fuzz 任务统一使用管理员选择的 profile。profile 内容由客户端内置并通过 digest 固定；页面只允许选择版本和查看信息，不允许编辑采样规则。"));
  try {
    const [current, catalog] = await Promise.all([api("/api/config/profile"), api("/api/config/profiles")]);
    const profiles = catalog.profiles || [];
    const admin = isAdmin();
    let selected = current.profile_code, saving = false;
    if (!selected || !profiles.some(profile => profile.profile_code === selected)) {
      throw new Error("服务端未返回有效的当前 Fuzz Profile");
    }
    const select = el("select", {}, ...profiles.map(profile => el("option", {value: profile.profile_code}, profile.profile_code + " · " + profile.profile_id + " v" + profile.profile_version + (profile.production_enabled ? "" : " · 仅预览"))));
    select.value = selected;
    const active = el("strong", {});
    const summary = el("div", {class:"config-grid"});
    const distribution = el("div", {class:"profile-distribution"});
    const table = (headers, rows) => el("div", {class:"table-wrap"}, el("table", {class:"grid"},
      el("thead", {}, el("tr", {}, headers.map(label => el("th", {scope:"col"}, label)))),
      el("tbody", {}, rows)));
    const percent = value => value === 0 ? "0%" : value < 0.000001 ? "<0.0001%" :
      (value * 100).toFixed(value < 0.01 ? 4 : 2).replace(/0+$/, "").replace(/\.$/, "") + "%";
    const showDistribution = profile => {
      const sampling = profile.category_sampling;
      const children = [el("h3", {}, "类别抽样概率")];
      if (sampling) {
        const rows = sampling.categories.map(({category, weight, probability, display_name_count, target_count}) =>
          el("tr", {}, el("th", {scope:"row"}, category), el("td", {}, String(weight)),
            el("td", {}, String(display_name_count)), el("td", {}, String(target_count)),
            el("td", {class:"profile-probability"},
              el("progress", {value:probability, max:1, "aria-label":category + "抽样概率"}),
              el("span", {}, percent(probability)))));
        children.push(el("p", {class:"config-intro"}, "单次默认算子抽样的理论概率，不是每张图出现的概率。有效权重合计：" + sampling.total_weight),
          table(["类别", "权重", "有效逻辑名", "有效 ATen 入口", "类别概率"], rows));
        children.push(...sampling.categories.filter(row => row.display_name_count).map(category => {
          const details = el("details", {}, el("summary", {}, category.category + " · " + category.display_name_count + " 个逻辑名"));
          details.addEventListener("toggle", () => {
            if (!details.open || details.dataset.loaded) return;
            details.dataset.loaded = "true";
            const probability = category.probability / category.display_name_count;
            details.append(table(["逻辑算子名", "逻辑名概率", "ATen 入口", "每个入口概率"], category.operators.map(op =>
              el("tr", {}, el("th", {scope:"row"}, op.display_name), el("td", {}, percent(probability)),
                el("td", {}, el("ul", {class:"profile-targets mono"}, op.targets.map(target => el("li", {}, target)))),
                el("td", {}, percent(probability / op.targets.length))))));
          });
          return details;
        }));
      } else {
        children.push(el("p", {class:"config-intro"}, "此版本不使用加权 A/B 抽样，不显示类别概率。"));
      }
      children.push(el("details", {}, el("summary", {}, "Dtype 权重"),
        el("p", {class:"config-intro"}, "实际概率按各算子的合法 dtype 候选重新归一化。"),
        table(["Dtype", "权重"], Object.entries(profile.dtype_weights || {}).map(([dtype, weight]) =>
          el("tr", {}, el("th", {scope:"row"}, dtype), el("td", {}, String(weight)))))),
        el("details", {}, el("summary", {}, "排除算子（" + (profile.excluded_targets || []).length + "）"),
          (profile.excluded_targets || []).length ? el("ul", {class:"profile-targets mono"}, profile.excluded_targets.map(target => el("li", {}, target))) : el("p", {}, "无")));
      if (profile.configuration) children.push(el("details", {}, el("summary", {}, "查看 " + profile.profile_code + ".json（只读）"),
        el("pre", {class:"profile-config-source"}, JSON.stringify(profile.configuration, null, 2))));
      distribution.replaceChildren(...children);
    };
    const preview = () => profiles.find(item => item.profile_code === select.value);
    const save = el("button", {class:"primary", onclick: async () => {
      const profile = preview();
      if (!admin || saving || !profile?.production_enabled || profile.profile_code === selected) return;
      const code = profile.profile_code;
      saving = true; render();
      try {
        await api("/api/config/profile", {method:"POST", body:{profile_code: code}});
        selected = code;
        notice.textContent = "已保存：新启动的 Fuzz 任务将使用 profile " + code;
      } catch (err) { notice.textContent = err.message; }
      finally { saving = false; render(); }
    }}, "设为当前 Profile");
    const render = () => {
      const profile = preview();
      active.textContent = selected;
      save.disabled = !admin || saving || !profile?.production_enabled || profile.profile_code === selected;
      if (!profile) { summary.replaceChildren(el("div", {class:"muted"}, "没有可用 profile")); distribution.replaceChildren(); return; }
      const digest = String(profile.profile_digest || "");
      summary.replaceChildren(
        el("div", {class:"config-field"}, el("span", {class:"config-label"}, "Profile"), el("span", {}, profile.profile_id + " · code " + profile.profile_code + " · version " + profile.profile_version)),
        el("div", {class:"config-field"}, el("span", {class:"config-label"}, "生产状态"), el("span", {}, profile.production_enabled ? "可用于生产 Fuzz" : "仅供查看，暂不可用于生产 Fuzz")),
        el("div", {class:"config-field"}, el("span", {class:"config-label"}, "Catalog"), el("span", {}, profile.catalog_version + " · " + profile.target_count + " targets")),
        el("div", {class:"config-field"}, el("span", {class:"config-label"}, "最小客户端版本"), el("span", {}, profile.min_client_version || "—")),
        el("div", {class:"config-field"}, el("span", {class:"config-label"}, "Digest"), el("span", {class:"mono"}, digest.slice(0, 20) + (digest.length > 20 ? "…" : "")))
      );
      showDistribution(profile);
    };
    select.addEventListener("change", () => { notice.textContent = ""; render(); }); render();
    body.append(el("div", {class:"config-field"}, el("span", {class:"config-label"}, "当前统一 Profile"), active),
      el("label", {class:"config-field"}, el("span", {class:"config-label"}, "查看 Profile 版本"), el("span", {class:"config-help"}, "切换预览不会修改当前配置；保存只影响新启动的 Fuzz 任务。"), select), summary, distribution);
    if (admin) actions.append(save);
  } catch (err) { notice.textContent = err.message; }
  actions.append(notice);
  panel.append(body);
  return panel;
}

async function classificationJobsPanel(jobId, selectTab) {
  const panel = el("section", {class:"panel"}, el("h2", {}, "分类刷新任务"));
  const content = el("div", {role:"status", "aria-live":"polite"}); panel.append(content);
  const phases = {queued:"等待执行",scanning:"扫描日志摘要",applying:"更新分类",issues:"更新关联问题",statistics:"重建统计",completed:"已完成",failed:"失败"};
  let timer, loading = false;
  const load = async () => {
    if (loading) return;
    loading = true; clearTimeout(timer);
    try {
      const jobs = await api("/api/admin/classification/jobs");
      const job = jobId ? await api("/api/admin/classification/jobs/" + encodeURIComponent(jobId)) : null;
      content.replaceChildren(el("div", {class:"toolbar"}, el("button", {onclick:load}, "刷新状态"), el("a", {href:"#ops?tab=rules", onclick:e => { if (selectTab) { e.preventDefault(); selectTab("rules"); } }}, "返回分类规则")),
        el("table", {class:"grid"}, el("thead", {}, el("tr", {}, ["任务","阶段","已扫描","待更新","提交时间"].map(x => el("th", {}, x)))),
          el("tbody", {}, jobs.map(j => el("tr", {}, el("td", {}, el("a", {href:"#ops?tab=jobs&job="+j.job_id, onclick:e => { if (selectTab) { e.preventDefault(); selectTab("jobs",j.job_id); } }},j.job_id)), el("td", {}, phases[j.phase] || j.phase), el("td", {},fmt(j.scanned)), el("td", {},fmt(j.matched)), el("td", {},time(j.created_at)))))));
      if (job) {
        content.append(el("h3", {}, "任务 " + job.job_id), el("p", {}, phases[job.phase] || job.phase), el("p", {}, "离开或刷新页面不会取消任务。服务重启后会继续处理未完成任务。"));
        if (job.error) content.append(el("div", {class:"error-box"},job.error));
        if (job.result) {
          content.append(el("p", {}, "已完成：更新 " + job.result.count + " 条；审计批次 " + job.result.batch_id),
            el("div", {class:"toolbar"},Object.entries(job.result.rules).map(([id,n]) => el("span", {class:"chip info"},id+"："+n))),
            el("h4", {}, "结果样本（最多 50 条）"),
            el("table", {class:"grid"}, el("tbody", {},job.result.samples.map(c => el("tr", {},el("td", {},el("a", {href:"#case?key="+encodeURIComponent(c.case_key)+"&exec="+c.exec_uuid},c.case_key)),el("td", {},c.rule_id),el("td", {},c.before.slice(0,3).join(" / ")),el("td", {},c.after.slice(0,3).join(" / ")))))));
        }
      }
      if (jobs.some(j => ["queued","running"].includes(j.status))) timer = setTimeout(() => { if (panel.isConnected) load(); },3000);
    } catch (err) { content.replaceChildren(el("div", {class:"error-box"},err.message),el("button",{onclick:load},"重试")); }
    finally { loading = false; }
  };
  panel.refreshJob = load;
  await load(); return panel;
}
