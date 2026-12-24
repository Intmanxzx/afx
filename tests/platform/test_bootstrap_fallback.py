import shutil
import subprocess


def test_bootstrap_failure_shows_retry_instead_of_blank_page():
    node = shutil.which("node")
    if not node:
        return
    script = r'''
globalThis.fetch = async () => { throw new Error("network down"); };
const main = { children: [], replaceChildren(...items) { this.children = items; } };
globalThis.document = {
  getElementById: () => main,
  querySelector: () => null,
  body: main,
  createElement: tag => ({
    tag, children: [], textContent: "",
    append(...items) { this.children.push(...items); },
    addEventListener() {},
  }),
};
await import("./autofusex/server/static/bootstrap.js");
const panel = main.children[0];
if (!panel) throw new Error("no fallback panel");
const text = panel.children.map(item => item.textContent).join(" ");
if (!text.includes("network down") || !text.includes("重新加载")) {
  throw new Error("missing failure message or retry: " + text);
}
console.log("fallback ok");
'''
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "fallback ok" in result.stdout


def test_bootstrap_auto_reloads_with_backoff_then_shows_retry():
    node = shutil.which("node")
    if not node:
        return
    script = r'''
globalThis.fetch = async () => { throw new Error("network down"); };
const main = { children: [], replaceChildren(...items) { this.children = items; } };
globalThis.document = {
  getElementById: () => main,
  querySelector: () => null,
  body: main,
  createElement: tag => ({
    tag, children: [], textContent: "",
    append(...items) { this.children.push(...items); },
    addEventListener() {},
  }),
};
const store = new Map();
globalThis.sessionStorage = {
  getItem: key => store.has(key) ? store.get(key) : null,
  setItem: (key, value) => store.set(key, String(value)),
  removeItem: key => store.delete(key),
};
let reloads = 0;
globalThis.location = { reload() { reloads += 1; } };
const timers = [];
globalThis.setTimeout = (fn, delay) => { timers.push({fn, delay}); return timers.length; };
for (const [index, expectedDelay] of [[0, 1000], [1, 2500], [2, 5000]]) {
  await import("./autofusex/server/static/bootstrap.js?retry" + index);
  if (reloads !== index) throw new Error("unexpected reload timing " + reloads);
  const timer = timers.shift();
  if (!timer || timer.delay !== expectedDelay) throw new Error("wrong retry delay " + JSON.stringify(timer));
  timer.fn();
  if (reloads !== index + 1) throw new Error("reload was not triggered " + reloads);
  if (main.children.length) throw new Error("fallback shown before retries exhausted");
}
await import("./autofusex/server/static/bootstrap.js?retry3");
if (reloads !== 3) throw new Error("must stop after three auto reloads, got " + reloads);
if (timers.length) throw new Error("no further reload should be scheduled");
const panel = main.children[0];
const text = panel.children.map(item => item.textContent).join(" ");
if (!text.includes("network down") || !text.includes("重新加载")) throw new Error("missing fallback: " + text);
console.log("auto reload ok");
'''
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "auto reload ok" in result.stdout
