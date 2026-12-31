"use strict";
// 平台运维: client fleet, per-user throughput, hourly chart, platform settings and
// per-user task configuration.
import { el, svg, api, rkey, time, fmt, archLabel } from "./core.js";
import { PAGES, render } from "./router.js";
import { me, isAdmin } from "./auth.js";
import { loadRegion } from "./async-region.js";

const COMPONENT_KEY = { AF: "af", torch_npu: "torch_npu", Triton: "triton", "cann-toolkit": "cann_toolkit", "cann-ops": "cann_ops" };

function componentTargetSummary(target) {
  const value = target.mode === "pr" ? `PR ${target.pr}` : target.mode === "latest" ? "最新" : target.date || "";
  const status = target.status || "pending";
  const phase = target.phase && target.phase !== status ? ` · ${target.phase}` : "";
  const labels = {
    pending: `待更新 · ${value}`,
    claimed: `更新中 · ${value}`,
    running: `更新中${phase} · ${value}`,
    verifying: `更新中 · ${value}`,
    success: `已更新 · ${value}`,
    failed: `更新失败${phase}`,
    cancelled: `已取消 · ${value}`,
  };
  return { text: labels[status] || `待更新 · ${value}`, status };
}

function componentTargetDetail(target) {
  const value = target.mode === "pr" ? `PR ${target.pr}` : target.mode === "latest" ? "最新" : target.date || "";
  return [
    target.component ? `组件：${target.component}` : "",
    `目标版本：${value}`,
    target.status ? `状态：${target.status}` : "",
    target.phase ? `阶段：${target.phase}` : "",
    target.progress != null ? `进度：${target.progress}%` : "",
    target.requested_at ? `请求时间：${time(target.requested_at)}` : "",
    target.started_at ? `开始时间：${time(target.started_at)}` : "",
    target.updated_at ? `更新时间：${time(target.updated_at)}` : "",
    target.finished_at ? `结束时间：${time(target.finished_at)}` : "",
    target.message ? `信息：${target.message}` : "",
    target.log_tail ? `日志：\n${target.log_tail}` : "",
  ].filter(Boolean).join("\n");
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return true; }
  } catch {}
  const area = document.createElement("textarea");
  area.value = text;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch {}
  area.remove();
  return ok;
}

function openComponentUpdateDetail(target) {
  const detail = componentTargetDetail(target);
  const dlg = el("dialog", { class: "testdev-dialog component-update-dialog" });
  const pre = el("pre", { class: "component-update-detail" }, detail);
  const status = el("span", { class: "small muted", role: "status" });
  const copy = el("button", { class: "primary", type: "button", onclick: async () => {
    copy.disabled = true;
    try {
      const ok = await copyText(target.status === "failed" && target.message ? target.message + (target.log_tail ? "\n" + target.log_tail : "") : detail);
      status.textContent = ok ? "已复制" : "复制失败，请手动选择文本复制";
    } finally { copy.disabled = false; }
  } }, target.status === "failed" && target.message ? "复制失败原因" : "复制");
  const cancel = el("button", { type: "button", onclick: () => dlg.close() }, "关闭");
  dlg.append(el("h2", {}, "更新详情"), pre, el("div", { class: "toolbar component-update-actions" }, status, copy, cancel));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg);
  dlg.showModal();
  status.textContent = "";
}

function componentTargetChip(target) {
  const { text, status } = componentTargetSummary(target);
  const cls = status === "success" ? "ok" : status === "failed" ? "bad" : status === "cancelled" ? "gray" : status === "pending" ? "info" : "warn";
  const detail = componentTargetDetail(target);
  return el("span", { class: "chip component-update-chip " + cls, "data-tooltip": detail || text,
    role: "button", tabindex: "0", style: { marginLeft: "4px", cursor: "pointer" },
    onclick: () => openComponentUpdateDetail(target),
    onkeydown: event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openComponentUpdateDetail(target); } } }, text);
}

function openComponentUpdate(client, componentName) {
  const dlg = el("dialog", { class: "testdev-dialog component-update-dialog" });
  const today = new Date(), pad = value => String(value).padStart(2, "0");
  const date = el("input", { type: "date", value: `${today.getFullYear()}-${pad(today.getMonth() + 1)}-${pad(today.getDate())}`, "aria-label": "更新包日期" });
  const pr = el("input", { type: "text", placeholder: "输入 PR 号，如 12345", maxlength: 128, "aria-label": "PR 号" });
  const modeOptions = [["latest", "最新包"], ["date", "按日期选择"]];
  const modeRadios = modeOptions.map(([value]) => el("input", { type: "radio", name: "component-update-mode", value, checked: value === "latest" ? "" : null }));
  const mode = { get value() { return modeRadios.find(input => input.checked)?.value || "latest"; } };
  const dateRow = el("label", { class: "login-field" }, "更新包日期（年-月-日）", date);
  const prRow = el("label", { class: "login-field" }, "PR 号", pr);
  prRow.hidden = true;
  const syncMode = () => {
    const value = mode.value;
    dateRow.hidden = value !== "date";
    prRow.hidden = true;
  };
  for (const input of modeRadios) input.addEventListener("change", syncMode);
  const modeField = el("fieldset", { class: "login-field" }, el("legend", {}, "更新方式"),
    el("div", { class: "component-update-modes" },
      modeRadios.map((input, index) => el("label", { class: "component-update-mode" },
        input, el("span", {}, modeOptions[index][1])))));
  syncMode();
  const error = el("p", { class: "dialog-error", role: "alert", hidden: "" });
  const cancel = el("button", { type: "button", onclick: () => dlg.close() }, "取消");
  const confirm = el("button", { class: "primary", type: "button" }, "确认更新");
  confirm.addEventListener("click", async () => {
    error.hidden = true; error.textContent = "";
    const value = mode.value;
    if (value === "date" && !date.value) { error.textContent = "请选择更新日期"; error.hidden = false; return; }
    if (value === "pr" && !pr.value.trim()) { error.textContent = "请输入 PR 号"; error.hidden = false; return; }
    const body = { request_key: rkey(), component: COMPONENT_KEY[componentName], mode: value };
    if (value === "date") body.date = date.value.replaceAll("-", "");
    if (value === "pr") body.pr = pr.value.trim();
    confirm.disabled = true;
    try {
      await api(`/api/admin/clients/${client.client_id}/component-update`, { method: "POST", body });
      dlg.close();
      render();
    } catch (err) {
      error.textContent = err.message || String(err); error.hidden = false;
    } finally { confirm.disabled = false; }
  });
  dlg.append(el("h2", {}, `更新 ${componentName} 包`),
    el("p", { class: "muted" }, `节点：${client.display_name || client.machine_id || client.client_id}`),
    modeField,
    dateRow, prRow,
    error, el("div", { class: "toolbar component-update-actions" }, confirm, cancel));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg);
  dlg.showModal();
}

PAGES.ops = async (root, params) => {
  root.autoRefreshMs = 5000;
  const data = await api("/api/ops/summary?scope=all");
  const mb = Object.values(data.db_bytes).reduce((a, b) => a + b, 0) / 1048576;
  root.append(el("div", { class: "tiles" }, [["在线客户端", fmt(data.online_clients)], ["近 24 小时执行", fmt(data.executions_24h), "按执行发生时间统计，不含 CPU 基线；含复测"],
    ["复测队列", `${fmt(data.retest_queue.pending || 0)} 等待 / ${fmt(data.retest_queue.leased || 0)} 执行中`], ["数据库", mb.toFixed(1) + " MB"]].map(([k, v, tip]) =>
    el("div", { class: "tile", "data-tooltip": tip }, el("div", { class: "v" }, v), el("div", { class: "k" }, k)))));
  const clientSortRank = c => {
    const capability = c.agent_capability || {};
    const agent = capability.agent || {}, model = capability.model || {};
    const probeInterval = Number(model.probe_interval_seconds || 0);
    const probeStale = probeInterval > 0 && (!model.checked_at || Date.now() - model.checked_at > probeInterval * 2000 + 60000);
    const agentReady = agent.installed && agent.ready && model.available && !probeStale;
    if (c.online && agentReady) return 0;
    if (c.online) return 1;
    return 2;
  };
  const orderedClients = () => data.clients
    .filter(client => client.npu_arch && String(client.npu_arch).toLowerCase() !== "unknown")
    .map((client, index) => ({ client, index }))
    .sort((a, b) => clientSortRank(a.client) - clientSortRank(b.client) || a.index - b.index)
    .map(item => item.client);
  const makeClientRows = () => orderedClients().map(c => el("tr", {},
    el("td", {}, el("span", { class: "chip " + (c.online ? "ok" : "gray") }, c.online ? "在线" : "离线")),
    el("td", {}, el("b", {}, c.display_name || "—"),
      c.blocked_tasks ? el("div", { class: "small" }, el("span", { class: "chip warn", "data-tooltip": "该客户端的环境指纹与名下等待中的补跑任务不一致，这些任务无法被领取。请在复测记录中取消或撤销对应任务。" }, "环境已变化，" + fmt(c.blocked_tasks) + " 个任务无法领取")) : null),
    el("td", { class: "small", style: { width: "160px", maxWidth: "160px", whiteSpace: "normal", overflowWrap: "anywhere" }, "data-tooltip": c.client_home || "客户端尚未上报目录" }, c.client_home || "未上报"),
    el("td", {}, archLabel(c.npu_arch)),
    el("td", {}, c.card_count == null ? "未上报" : fmt(c.card_count)),
    el("td", {}, c.afx_version || "—", c.afx_version && data.latest_afx_version && c.afx_version !== data.latest_afx_version ? el("span", { class: "chip warn", style: { marginLeft: "4px" } }, "落后") : null,
      updateFailureChip(c),
      c.target_afx_version && c.update_status ? el("span", { class: "chip info" }, ({queued:"等待升级",running:"升级中",activating:"切换中"})[c.update_status.state] || "升级中") : null,
      c.target_afx_version ? el("span", { class: "chip info", style: { marginLeft: "4px" } }, "→ " + c.target_afx_version) : null),
    el("td", {}, agentCapabilityChip(c)),
    el("td", { class: "small backend-versions", "data-tooltip": "AF = Autofuse（cann + pyautofuse/codegen 复合 sha256 前 3 位 + 较新更新时间）；torch_npu = TorchNPU；Triton = TritonNPU" },
      [["AF", "autofuse"], ["TF", "tensorflow", "tf"], ["cann-toolkit", "cann-toolkit"], ["cann-ops", "cann-ops"], ["torch_npu", "torch-npu"], ["Triton", "triton-ascend", "triton-npu"]].map(([name, ...keys]) => {
        const target = COMPONENT_KEY[name] ? c.component_targets?.[COMPONENT_KEY[name]] : null;
        const pathKey = { AF: "autofuse_path", TF: "tensorflow_path", "cann-toolkit": "cann_root", "cann-ops": "cann_root", torch_npu: "torch_npu_path", Triton: "triton_path" }[name];
        const installPath = pathKey ? c.backend_versions?.[pathKey] : "";
        const pluginPath = name === "TF" ? c.backend_versions?.tensorflow_plugin_path : "";
        const tooltip = `${name} 安装路径：${installPath || "未上报"}${pluginPath ? `\n插件路径：${pluginPath}` : ""}`;
        return el("div", { class: "backend-version-line", "data-tooltip": tooltip }, name + ": " + (keys.map(k => c.backend_versions?.[k]).find(Boolean) || "未上报"),
          isAdmin() && c.online && COMPONENT_KEY[name] ? el("button", { class: "mini-btn component-update-btn", type: "button", onclick: () => openComponentUpdate(c, name) }, "更新") : null,
          target ? componentTargetChip(target) : null);
      })),
    el("td", {}, clientControls(c, data.latest_afx_version, "status")),
    el("td", {}, clientControls(c, data.latest_afx_version, "actions")),
    el("td", { class: "small", "data-tooltip": "客户端主动上报的心跳时间；在线状态按此字段判断" }, c.last_heartbeat_at ? time(c.last_heartbeat_at) : "未收到心跳")
  ));
  const clientsTable = el("table", { class: "grid client-fleet" },
    el("thead", {}, el("tr", {}, ["状态", "节点", "客户端目录", "芯片", "NPU数", "afx", "Agent 状态", "后端版本", "执行状态", "操作", "最后心跳"].map(t => el("th", {}, t)))),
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
};

function agentCapabilityChip(client) {
  const capability = client.agent_capability;
  if (!capability) return el("span", { class: "chip gray" }, "Agent：未上报");
  const agent = capability.agent || {}, model = capability.model || {};
  const skills = capability.skills || [];
  const probeInterval = Number(model.probe_interval_seconds || 0);
  const probeStale = probeInterval > 0 && (!model.checked_at || Date.now() - model.checked_at > probeInterval * 2000 + 60000);
  const ready = client.online && agent.ready && model.available && !probeStale;
  const label = !agent.installed ? "Agent：未安装" : !model.available ? "模型：不可用" : probeStale ? "Agent：探测过期" : ready ? "Agent：可用" : "Agent：离线";
  const detail = [
    `Provider：${agent.provider || "—"}`, `Agent 版本：${agent.version || "—"}`,
    `模型：${model.name || "—"}`,
    `上次探测：${model.checked_at ? time(model.checked_at) : "未探测"}`,
    `探测周期：${probeInterval > 0 ? `${probeInterval} 秒` : "未上报"}`,
    `Skill：${skills.map(skill => `${skill.name}@${skill.version}`).join(", ") || "无"}`,
    agent.reason || model.reason || "", client.agent_capability_at ? `上报时间：${time(client.agent_capability_at)}` : "",
  ].filter(Boolean).join("\n");
  return el("span", { class: "chip " + (ready ? "ok" : model.available === false || probeStale ? "warn" : "gray"), "data-tooltip": detail }, label + (ready ? "" : " · 禁止执行任务") + ` · Skill ${skills.length}`);
}

function updateFailureChip(client) {
  const update = client.update_status || {};
  if (!["failed", "needs_attention"].includes(update.state) && !["stop_timeout", "upgrade_timeout"].includes(update.phase)) return null;
  const reason = update.error || (update.phase === "stop_timeout" ? "停止超时" : update.phase === "upgrade_timeout" ? "升级超时" : "未知原因");
  return el("span", { class: "chip danger", style: { marginLeft: "4px" }, "data-tooltip": reason }, "升级失败：" + reason);
}

function clientControls(client, latestVersion, part = null) {
  const fresh = client.online && client.daemon_state_at && Date.now() - client.daemon_state_at < 300000;
  const state = { running: "运行中", stopped: "已停止" }[client.daemon_state];
  let status = el("span", { class: "chip " + (fresh && client.daemon_state === "running" ? "ok" : "gray"),
    "data-tooltip": client.daemon_state_at ? "状态上报时间：" + time(client.daemon_state_at) : "等待客户端上报任务状态" },
    state || "状态未上报");
  if (client.workload_states?.execution || client.workload_states?.retest) {
    const labels = { running: "已开启", stopped: "已停止", stopping: "停止中", error: "异常" };
    const workloads = [["execution", "用例执行"], ["retest", "问题回归"]]
      .filter(([name]) => client.workload_states?.[name]);
    status = el("span", {style: {display: "inline-flex", flexDirection: "column", alignItems: "flex-start", gap: "4px"}},
      ...workloads.map(([name, label]) => {
        const value = client.workload_states[name].state;
        const activity = client.workload_states[name].activity;
        const recent = activity && Date.now() / 1000 - activity.at < 120;
        if (name === 'retest' && fresh && value === 'running' && recent &&
            ['no_matching_tasks', 'unavailable'].includes(activity.phase)) {
          const unavailable = activity.unavailable?.length ? '；不可用：' + activity.unavailable.join(', ') : '';
          return el('span', {class: 'chip ' + (activity.phase === 'unavailable' ? 'gray' : 'ok'),
            'data-tooltip': (activity.phase === 'unavailable' ? '无可用后端' : '最近一次领取：无匹配任务') + unavailable},
            activity.phase === 'unavailable' ? `${label}：无可用后端` : `${label}：已开启`);
        }
        return el("span", {class: "chip " + (fresh && value === "running" ? "ok" : "gray")},
          `${label}：${name === "retest" && fresh ? ({running: "执行中", waiting_receipt: "等待回执", idle: "已开启", unknown: "待确认"}[client.retest_activity] || labels[value] || "未知") : labels[value] || "未知"}`);
      }));
  }
  if (!me || !(isAdmin() || client.mine)) return part === "actions" ? el("span", {}, "—") : status;
  const column = () => el("div", { style: { display: "flex", flexDirection: "column", gap: "4px", alignItems: "stretch" } });
  const toggles = column(), maintenance = column();
  const actions = el("div", { class: "fleet-actions", style: { display: "flex", gap: "4px" } }, toggles, maintenance);
  const supported = !!client.workload_states?.execution && !!client.workload_states?.retest;
  const workloadLabels = { execution: ["启动用例执行", "停止用例执行"], retest: ["启动问题回归", "停止问题回归"] };
  for (const workload of ["execution", "retest"]) {
    const pending = client.workload_controls?.[workload];
    const actual = client.workload_states?.[workload]?.state;
    const running = (pending?.state || actual || client.daemon_state) === "running";
    const state = running ? "stopped" : "running";
    const actionLabel = workloadLabels[workload][running ? 1 : 0];
    toggles.append(el("button", { class: "mini-btn fleet-btn", disabled: !supported || !!client.target_afx_version || actual === "stopping",
      "data-tooltip": !supported ? "客户端需升级后才能独立控制用例执行和问题回归" : pending ? "指令已下发，等待客户端确认" : "", onclick: async event => {
      const button = event.currentTarget;
      button.disabled = true;
      try {
        await api("/api/clients/daemon", { method: "POST", body: { request_key: rkey(), client_id: client.client_id, workload, state } });
        render();
      } catch (err) { button.disabled = false; alert(err.message); }
    } }, actionLabel));
  }
  const canUpgrade = isAdmin() && latestVersion && client.afx_version !== latestVersion && !client.target_afx_version;
  maintenance.append(el("button", { class: "mini-btn fleet-btn", disabled: !canUpgrade,
    "data-tooltip": client.target_afx_version ? "正在升级" : !isAdmin() ? "仅管理员可升级" : !latestVersion ? "等待获取最新版本" : client.afx_version === latestVersion ? "已是最新版本" : "", onclick: async event => {
    const button = event.currentTarget;
    if (!confirm(`将客户端 ${client.display_name || client.client_id} 停止后升级到 ${latestVersion}，继续吗？`)) return;
    button.disabled = true;
    try { await api("/api/admin/clients/update", { method: "POST", body: { request_key: rkey(), client_ids: [client.client_id], version: latestVersion } }); render(); }
    catch (err) { button.disabled = false; alert(err.message); }
  } }, "升级"));
  const unknownChip = !client.npu_arch || String(client.npu_arch).toLowerCase() === "unknown";
  const canDelete = !client.online || unknownChip;
  if (isAdmin()) maintenance.append(el("button", { class: "danger mini-btn fleet-btn", disabled: !canDelete,
    "data-tooltip": canDelete ? "" : "在线且芯片已知的客户端需先离线后才能删除", onclick: async event => {
    if (!confirm(`删除客户端 ${client.display_name || client.client_id}？`)) return;
    const button = event.currentTarget;
    button.disabled = true;
    try { await api(`/api/admin/clients/${client.client_id}`, { method: "DELETE" }); render(); }
    catch (err) { button.disabled = false; alert(err.message); }
  } }, "删除"));
  const pending = { running: "启动中（等待回执）", stopped: "停止中（等待回执）", restart: "重启中（等待回执）" }[client.target_daemon_state];
  const statuses = el("div", { style: { display: "flex", flexDirection: "column", gap: "4px", alignItems: "flex-start" } },
    status, ...Object.entries(client.workload_controls || {}).map(([name, command]) =>
      el("span", {class: "chip info"}, `${({ fuzz: "Fuzz", execution: "用例执行", retest: "问题回归" }[name] || name)}${command.state === "running" ? "启动" : "停止"}中（等待回执）`)), pending ? el("span", { class: "chip info" }, pending) : null);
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
