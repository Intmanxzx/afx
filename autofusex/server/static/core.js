"use strict";
// Foundational constants, DOM helpers, formatting and the API client. Every
// other module imports from here; this module itself only reaches into
// auth.js, and only lazily (inside api()'s body) to handle a 401 response —
// see the comment there for why that is not a real circular dependency.

export const $ = (sel, root = document) => root.querySelector(sel);
export const TOKEN_KEY = "afx.token";
export const COLS_KEY = "afx.discovery.columns";
export const FLEET_SCOPE_KEY = "afx.fleet.scope";
export const VIEW_KEY = "afx.discovery.view";
export const BACKEND_LABEL = { "cpu": "CPU", "eager-npu": "EagerNPU", "af-legacy": "AF-AscIR", "af-mlir": "AF-MLIR", "triton-npu": "TritonNPU" };
export const STAGE_LABEL = { inductor: "Inductor", nnsmith: "NNSmith", af_fronted: "AF前端", legacy_codegen: "AF-AscIR Codegen", triton_ascend: "TritonNPU", aclnn: "aclNN单算子", fused_kernel: "融合算子", af_common: "AF其他", environment: "环境", schedule: "Schedule", graph_check: "图校验", mlir: "AF-MLIR", lowering: "Lowering", codegen: "Codegen",
  tiling: "Tiling", autofuse: "AF其他", first_call_combined: "首次调用", timeout: "超时", unknown: "未知", unknown_retest: "未知·待复测", aicpu: "AICPU" };
// Offer current attribution stages; legacy labels above still render old records.
const SEARCH_STAGES = ["nnsmith", "inductor", "af_fronted", "schedule", "legacy_codegen", "mlir",
  "triton_ascend", "af_common", "aclnn", "aicpu", "fused_kernel", "environment", "unknown", "unknown_retest"];
export const DIM_LABEL = { all: "全部", op_category: "算子类别", op_display: "算子覆盖", dtype: "数据类型", dim_bucket: "最大维度", size_bucket: "张量规模", dynamic: "静态/动态", source: "用例来源" };
export const DIM_ORDER = ["op_display", "dtype", "dim_bucket", "size_bucket", "op_category", "dynamic", "source"];
export const STATUS_LABEL = { open: "待修复", claimed: "修复中", verifying: "验证中", regressing: "回归中", summarizing: "总结中", resolved: "已关闭", closed: "已关闭" };

// ---------- global search field catalog (mirrors autofusex/server/search.py) ----------
export const SEARCH_RESULT_LABEL = { invalid: "无效用例", pass: "通过", fail: "失败（功能或精度）", function_fail: "功能失败", accuracy_fail: "精度失败", unsupported: "不支持" };
export const SEARCH_SOURCE_LABEL = { nnsmith: "NNSmith 随机生成", baize_torch: "Baize Torch 导入" };
export const SEARCH_DYNAMIC_LABEL = { dynamic: "动态 Shape", static: "静态 Shape" };
export let searchFieldValues = {};  // op/dtype/category/size/dim/arch/user, fetched lazily from /api/search/fields
let searchFieldValuesPromise = null;
export function loadSearchFieldValues() {
  if (!searchFieldValuesPromise) searchFieldValuesPromise = api("/api/search/fields").then(v => { searchFieldValues = v; }).catch(() => { searchFieldValuesPromise = null; });
  return searchFieldValuesPromise;
}
// ---------- DOM helpers ----------
export function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(node.style, v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
export function svg(tag, attrs, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}
export const fmt = n => n == null ? "—" : Number(n).toLocaleString("zh-CN");
export const pct = (a, b) => b ? (100 * a / b).toFixed(1) + "%" : "—";
export const label = b => BACKEND_LABEL[b] || b;
export function archFamily(value) {
  const text = String(value || "").toLowerCase();
  if (!text) return "";
  if (text.includes("910")) return "A2/A3";
  if (text.includes("950")) return "A5";
  return String(value);
}
export const archLabel = a => { if (!a) return a || "—"; const s = String(a).toLowerCase(); return s.includes("910") ? "A2/A3" : s.includes("950") ? "A5" : a; };
export function comparisonMeaning(value) {
  if (value === "Unknown") return "缺少同一构图版本、同一芯片的 AF-AscIR 或 AF-MLIR 执行记录";
  const dimension = { F: "功能", A: "精度", P: "性能" }[value[0]];
  const outcome = {
    LegacyPassMlirFail: "AF-AscIR 通过，AF-MLIR 未通过",
    LegacyFailMlirPass: "AF-AscIR 未通过，AF-MLIR 通过",
    BothFail: "AF-AscIR 和 AF-MLIR 均未通过",
    BothPass: "AF-AscIR 和 AF-MLIR 均通过"
  }[value.slice(1)];
  return dimension && outcome ? dimension + "：" + outcome : value;
}
export const SEARCH_FIELDS = [
  { name: "batch", label: "复跑批次", example: "batch:6d78b475 user:alice", desc: "支持批次 ID 前缀，可加执行用户和后端" },
  { name: "tag", label: "后端对比标记", example: "tag:ALegacyPassMlirFail", enum: () => ["Unknown", ...["F", "A", "P"].flatMap(p => ["LegacyPassMlirFail", "LegacyFailMlirPass", "BothFail", "BothPass"].map(s => p + s))], text: comparisonMeaning },
  { name: "user", label: "用户", example: "user:alice", enum: () => (searchFieldValues.user || []).map(v => v.id), text: v => ((searchFieldValues.user || []).find(u => u.id === v) || {}).name || v },
  { name: "op", label: "算子", example: "op:aten.add.Tensor", enum: () => searchFieldValues.op || [] },
  { name: "dtype", label: "数据类型", example: "dtype:bfloat16", enum: () => searchFieldValues.dtype || [] },
  { name: "category", label: "算子类别", example: "category:reduce", enum: () => searchFieldValues.category || [] },
  { name: "source", label: "用例来源", example: "source:nnsmith", enum: () => Object.keys(SEARCH_SOURCE_LABEL), text: v => SEARCH_SOURCE_LABEL[v] || v },
  { name: "dynamic", label: "动态/静态", example: "dynamic:static", enum: () => Object.keys(SEARCH_DYNAMIC_LABEL), text: v => SEARCH_DYNAMIC_LABEL[v] || v },
  { name: "size", label: "张量规模", example: "size:<=64K", enum: () => searchFieldValues.size || [] },
  { name: "dim", label: "最大维度", example: "dim:<=512", enum: () => searchFieldValues.dim || [] },
  { name: "error", label: "错误文本", example: "error:tiling", desc: "日志摘要中包含的文本，3..64 个字符" },
  { name: "case", label: "用例 ID", example: "case:E000000000000000000000000A", desc: "精确匹配一个用例 ID" },
  { name: "backend", label: "后端", example: "backend:af-mlir", enum: () => Object.keys(BACKEND_LABEL), text: label },
  { name: "status", label: "结果", example: "status:fail", enum: () => Object.keys(SEARCH_RESULT_LABEL), text: v => SEARCH_RESULT_LABEL[v] || v },
  { name: "stage", label: "失败阶段", example: "stage:schedule", enum: () => SEARCH_STAGES, text: v => STAGE_LABEL[v] || v },
  { name: "arch", label: "芯片", example: "arch:910b", enum: () => searchFieldValues.arch || [], text: archLabel },
];
export const time = ms => ms ? new Date(ms).toLocaleString("zh-CN", { hour12: false }) : "—";
export function localStamp(date = new Date()) {
  const pad = value => String(value).padStart(2, "0");
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}
export function batchLabel(kind, count = null) {
  const stamp = localStamp();
  return count == null ? `${kind}-${stamp}` : `${kind}-${stamp}-${count}例`;
}
export const ns = v => v == null ? "—" : v >= 1e9 ? (v / 1e9).toFixed(2) + "s" : v >= 1e6 ? (v / 1e6).toFixed(1) + "ms" : (v / 1e3).toFixed(1) + "µs";
export const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
};
export function token() { try { return localStorage.getItem(TOKEN_KEY) || null; } catch { return null; } }
// Keep an empty value after logout so a tab with an old session token cannot restore it.
export function setToken(value) { localStorage.setItem(TOKEN_KEY, value || ""); }
export function migrateToken() {
  try {
    const legacy = sessionStorage.getItem(TOKEN_KEY);
    if (legacy === null) return;
    if (localStorage.getItem(TOKEN_KEY) === null) setToken(legacy);
    sessionStorage.removeItem(TOKEN_KEY);
  } catch { /* browser storage unavailable */ }
}
export function rkey() { return (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random()).slice(0, 64); }

// ---------- API ----------
// true while a background refresh runs: a 401 must not replace the page with the login form
export let quietRefresh = false;
export function setQuietRefresh(v) { quietRefresh = v; }
export class ApiError extends Error {
  constructor(status, code, message) {
    super(status === 429 && code === "rate_limited" ? "请求过于频繁，请稍后重试"
      : status === 503 && code === "busy" ? "当前服务器流量过载，请稍后重试" : message);
    this.status = status;
    this.code = code;
  }
}
const pageReads = new Set();
export function cancelPageReads() {
  for (const controller of pageReads) controller.abort();
  pageReads.clear();
}
export async function api(path, { method = "GET", body, raw = false, signal, credential = token(), handleUnauthorized = true } = {}) {
  const headers = {};
  if (credential) headers["Authorization"] = "Bearer " + credential;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const controller = method === "GET" && !signal ? new AbortController() : null;
  if (controller) pageReads.add(controller);
  let res;
  try {
    res = await fetch(path, { method, headers, credentials: "same-origin", signal:signal || controller?.signal,
      body: body === undefined ? undefined : JSON.stringify(body) });
  } catch (err) {
    if (controller) pageReads.delete(controller);
    throw err;
  }
  if (raw && res.ok) {
    try { return await res.blob(); }
    finally { if (controller) pageReads.delete(controller); }
  }
  let payload = null;
  try { payload = await res.json(); }
  catch (err) { if (err.name === 'AbortError') throw err; }
  finally { if (controller) pageReads.delete(controller); }
  if (res.status === 401 && handleUnauthorized) {
    if (credential === token()) {
      // auth.js imports api() from this module; this is the one place that calls back into
      // it, and only once api() actually runs (well after both modules have finished loading),
      // so the circular import is safe — see the module comment at the top of this file.
      const { clearSession, showLogin } = await import("./auth.js");
      if (credential === token()) {
        if (credential) {
          try { setToken(null); } catch { /* ignore */ }
          clearSession();
        }
        if (!quietRefresh) showLogin(credential ? "登录已失效，请重新输入 token；也可以返回以访客身份浏览" : "该操作需要登录：请输入 token，或申请加入平台");
      }
    }
    throw new ApiError(401, "unauthorized", "需要登录");
  }
  if (!res.ok || !payload || !payload.ok) {
    const err = (payload && payload.error) || {};
    throw new ApiError(res.status, err.code || "http_error", err.message || res.statusText);
  }
  return payload.data;
}
export const qs = obj => { const p = new URLSearchParams(); for (const [k, v] of Object.entries(obj)) if (v !== null && v !== undefined && v !== "") p.set(k, v); const s = p.toString(); return s ? "?" + s : ""; };
export function errorBox(err) { if (err instanceof ApiError && ((err.status === 503 && err.code === "busy") || (err.status === 429 && err.code === "rate_limited"))) return el("div", { class: "error-box", role: "alert" }, err.message); return el("div", { class: "error-box" }, err instanceof ApiError ? `${err.message}（${err.status} ${err.code}）` : String(err)); }

let archesRequest = null, archesExpires = 0;
export async function archOptions() {
  if (!archesRequest || Date.now() >= archesExpires) {
    archesExpires = Date.now() + 60000;
    archesRequest = api("/api/overview/pipeline").then(data => data.arches).catch(error => { archesRequest = null; throw error; });
  }
  return archesRequest;
}

export function agentStatusChip(client) {
  const capability = client?.agent_capability;
  if (!capability) return el("span", { class: "chip gray" }, "Agent：未上报");
  const agent = capability.agent || {}, model = capability.model || {};
  const skills = capability.skills || [];
  const heartbeat = Number(client?.last_heartbeat_at || 0);
  const online = client?.online === true || (heartbeat > 0 && Date.now() - heartbeat <= 5 * 60 * 1000);
  const probeInterval = Number(model.probe_interval_seconds || 0);
  const probeStale = probeInterval > 0 && (!model.checked_at || Date.now() - model.checked_at > probeInterval * 2000 + 60000);
  const ready = online && agent.installed && agent.ready && model.available && !probeStale;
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

export function clientUnavailableReason(client) {
  const heartbeat = Number(client?.last_heartbeat_at || 0);
  const online = client?.online === true || (heartbeat > 0 && Date.now() - heartbeat <= 5 * 60 * 1000);
  if (!online) return "离线";
  if (client?.target_afx_version) return "客户端需要升级";
  let update = client?.update_status;
  if (typeof update === "string") { try { update = JSON.parse(update); } catch { update = {}; } }
  if (update && ["queued", "running", "activating"].includes(update.state) && update.state !== "failed") return "客户端正在升级";
  const capability = client?.agent_capability;
  if (!capability) return "Agent 未上报";
  const agent = capability.agent || {}, model = capability.model || {};
  const probeInterval = Number(model.probe_interval_seconds || 0);
  const probeStale = probeInterval > 0 && (!model.checked_at || Date.now() - model.checked_at > probeInterval * 2000 + 60000);
  if (!agent.installed) return "Agent 未安装";
  if (!agent.ready) return "Agent 未就绪";
  if (!model.available) return "模型不可用";
  if (probeStale) return "Agent 探测过期";
  return "";
}

export function selectableClients(clients) {
  return (clients || []).filter(client => client?.npu_arch && String(client.npu_arch).toLowerCase() !== "unknown");
}
