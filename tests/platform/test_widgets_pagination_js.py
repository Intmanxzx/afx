from pathlib import Path
import shutil
import subprocess

import pytest


def test_pagination_layout_and_configurable_page_window():
    node = shutil.which("node")
    if not node:
        pytest.skip("node unavailable")
    source = Path("autofusex/server/static/widgets.js").read_text()
    helpers = source[source.index("export function paginationLayout"):source.index("export function statusChip")]
    script = r'''
const assert = require('node:assert/strict');
class E {
  constructor(tag, attrs, children) { this.tag=tag; this.attrs=attrs||{}; this.style={setProperty(){}}; this.children=children.flat(Infinity); }
  append(...children) { this.children.push(...children); }
  setAttribute(key,value) { this.attrs[key]=value; }
}
const el = (tag, attrs, ...children) => new E(tag, attrs, children);
const fmt = String;
''' + helpers.replace("export ", "") + r'''
assert.deepEqual(
  (({leadingPages,trailingPages,nearbyPages,gap,buttonPaddingX,buttonPaddingY,buttonFontSize,buttonMinWidth,buttonHeight}) =>
    ({leadingPages,trailingPages,nearbyPages,gap,buttonPaddingX,buttonPaddingY,buttonFontSize,buttonMinWidth,buttonHeight}))(paginationLayout(500)),
  {leadingPages:1,trailingPages:1,nearbyPages:0,gap:3,buttonPaddingX:6,buttonPaddingY:3,buttonFontSize:11,buttonMinWidth:28,buttonHeight:28});
assert.equal(paginationLayout(700).leadingPages, 3);
assert.equal(paginationLayout(700).trailingPages, 3);
assert.equal(paginationLayout(700).buttonMinWidth, 34);
assert.equal(paginationLayout(1000).leadingPages, 4);
const labels = nav => nav.children.filter(n => n.tag === 'button').map(n => n.children[0]);
const first = pagination(1, 47, 922, () => {}, '任务', false, '', paginationLayout(700));
assert.deepEqual(labels(first), ['上一页','1','2','3','45','46','47','下一页','跳转']);
const middle = pagination(24, 47, 922, () => {}, '任务', false, '', paginationLayout(700));
assert.deepEqual(labels(middle), ['上一页','1','2','3','23','24','25','45','46','47','下一页','跳转']);
console.log('ok');
'''
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
