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
