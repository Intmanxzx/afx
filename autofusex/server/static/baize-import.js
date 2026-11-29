"use strict";
import { el, api } from './core.js';

export function baizeImportPanel() {
  const status = el('p', {role:'status'}, '支持多个 Python 文件或目录。来源：baize；仅提取 Torch 用例。');
  const output = el('div');
  const files = el('input', {type:'file', accept:'.py', multiple:true});
  const directory = el('input', {type:'file', multiple:true, webkitdirectory:''});
  let busy = false;
  async function upload(entries) {
    if (busy) return;
    busy = true; files.disabled = directory.disabled = true;
    let count = 0, extracted = 0, unsupported = 0, failed = 0;
    output.replaceChildren();
    try {
      for (const {file, path} of entries) {
        if (!path.endsWith('.py')) continue;
        try {
          if (file.size > 524288) throw new Error('文件超过 512 KiB');
          const bytes = new Uint8Array(await file.arrayBuffer());
          let binary = '';
          for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
          const result = await api('/api/baize/imports', {method:'POST', body:{path, data:btoa(binary)}});
          if (result.state === 'extracted') extracted++; else unsupported++;
          if (result.state !== 'extracted') output.append(el('p', {}, path + '：' + result.reason));
        } catch (error) { failed++; output.append(el('p', {}, path + '：' + error.message)); }
        count++; status.textContent = `已处理 ${count} 个文件：提取 ${extracted}，不支持 ${unsupported}，上传失败 ${failed}`;
      }
    } finally { busy = false; files.disabled = directory.disabled = false; }
  }
  files.onchange = () => upload([...files.files].map(file => ({file, path:file.name})));
  directory.onchange = () => upload([...directory.files].map(file => ({file, path:file.webkitRelativePath || file.name})));
  const drop = el('div', {class:'panel', tabIndex:0}, '将 Python 文件或目录拖到这里');
  drop.ondragover = event => {event.preventDefault();};
  async function walk(entry, prefix = '') {
    if (entry.isFile) return [{file:await new Promise((resolve,reject) => entry.file(resolve,reject)), path:prefix + entry.name}];
    const reader = entry.createReader(), results = [];
    while (true) {
      const entries = await new Promise((resolve,reject) => reader.readEntries(resolve,reject));
      if (!entries.length) break;
      for (const child of entries) results.push(...await walk(child, prefix + entry.name + '/'));
    }
    return results;
  }
  drop.ondrop = async event => {
    event.preventDefault();
    if (busy) return;
    const entries = [...event.dataTransfer.items].map(item => item.webkitGetAsEntry?.()).filter(Boolean);
    try {
      if (entries.length) {
        const gathered = [];
        for (const entry of entries) gathered.push(...await walk(entry));
        await upload(gathered);
      } else await upload([...event.dataTransfer.files].map(file => ({file,path:file.name})));
    } catch (error) {status.textContent = error.message;}
  };
  return el('section', {class:'panel'}, el('h2', {}, '导入 Baize Torch 用例'),
    status, drop, el('label', {}, '选择文件 ', files), el('label', {}, '选择目录 ', directory),
    el('p', {class:'muted'}, '提取成功表示模型与输入构造代码已保存，尚未执行或验证。'), output);
}
