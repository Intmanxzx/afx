from pathlib import Path
import shutil
import subprocess
import pytest


def test_ops_soft_refresh_preserves_dom_focus_and_scroll():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/router.js").read_text()
    helper = source[source.index("export function syncVisibleNode"):source.index("// ---------- silent auto refresh")]
    helper = helper.replace("export function", "function", 1)
    script = r'''
const assert = require('assert').strict;
class N {
  constructor(type, tag, value = '', children = []) {
    this.nodeType = type; this.tagName = tag; this.nodeValue = value;
    this.childNodes = children; this.attrs = {}; this.parent = null;
    for (const child of children) child.parent = this;
  }
  get innerHTML() { return this.nodeType === 1 ? this.childNodes.map(child => child.innerHTML).join('') : this.nodeValue || ''; }
  getAttributeNames() { return Object.keys(this.attrs); }
  getAttribute(name) { return Object.hasOwn(this.attrs, name) ? this.attrs[name] : null; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  removeAttribute(name) { delete this.attrs[name]; }
  replaceWith(other) { if (this.parent) { const i = this.parent.childNodes.indexOf(this); this.parent.childNodes[i] = other; other.parent = this.parent; } }
  replaceChildren(...children) { this.childNodes = children; for (const child of children) child.parent = this; }
}
const element = (tag, ...children) => new N(1, tag.toUpperCase(), '', children);
const text = value => new N(3, null, value);
const oldClick = () => 'old', freshClick = () => 'fresh';
const oldButton = element('button', text('Agent：可用'));
oldButton.onclick = oldClick;
oldButton.focused = true;
const oldTable = element('table', element('tbody', element('tr', element('td', oldButton))));
oldTable.scrollLeft = 42;
const oldPanel = element('section', oldTable);
oldPanel.setAttribute('data-stale', 'remove');
const freshButton = element('button', text('Agent：离线'));
freshButton.onclick = freshClick;
freshButton.setAttribute('aria-label', 'latest');
const freshTable = element('table', element('tbody', element('tr', element('td', freshButton))));
const freshPanel = element('section', freshTable);
freshPanel.setAttribute('data-status', 'fresh');
syncVisibleNode(oldPanel, freshPanel);
assert.strictEqual(oldPanel.childNodes[0], oldTable);
assert.strictEqual(oldTable.scrollLeft, 42);
assert.strictEqual(oldButton.onclick, freshClick);
assert.strictEqual(oldButton.focused, true);
assert.strictEqual(oldButton.childNodes[0].nodeValue, 'Agent：离线');
assert.strictEqual(oldButton.getAttribute('aria-label'), 'latest');
assert.strictEqual(oldPanel.getAttribute('data-stale'), null);
assert.strictEqual(oldPanel.getAttribute('data-status'), 'fresh');
// A changed number of rows only rebuilds that container's children, never the page panel.
const before = oldPanel.childNodes[0];
const expanded = element('section', element('table', element('tbody', element('tr'), element('tr'))));
syncVisibleNode(oldPanel, expanded);
assert.strictEqual(oldPanel.childNodes[0], before);
assert.strictEqual(oldPanel.childNodes[0].childNodes[0].childNodes.length, 2);
// An async region that is still busy and empty must not erase visible content.
const pending = element('section');
pending.setAttribute('aria-busy', 'true');
syncVisibleNode(oldPanel, pending);
assert.strictEqual(oldPanel.childNodes[0], before);
assert.strictEqual(oldPanel.childNodes[0].childNodes[0].childNodes.length, 2);
'''
    result = subprocess.run([node, "-e", helper + script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
