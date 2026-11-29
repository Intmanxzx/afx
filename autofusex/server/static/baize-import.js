"use strict";
import { el, api } from './core.js';

export function baizeImportPanel(onImported = () => {}) {
  const status = el('p', {role:'status', hidden:true});
  const output = el('div');
  const files = el('input', {type:'file', accept:'.py', multiple:true, hidden:true, tabIndex:-1});
  let busy = false;
  async function upload(entries) {
    if (busy) return;
    busy = true; files.disabled = drop.disabled = true;
    let count = 0, extracted = 0, skipped = 0, unsupported = 0, failed = 0, duplicates = 0, updated = 0;
    const failures = [];
    output.replaceChildren();
    status.hidden = false;
    status.textContent = '正在导入…';
    try {
      for (const {file, path} of entries) {
        if (!path.endsWith('.py')) continue;
        try {
          if (file.size > 524288) throw new Error('文件超过 512 KiB');
          const bytes = new Uint8Array(await file.arrayBuffer());
          let binary = '';
          for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
          const result = await api('/api/baize/imports', {method:'POST', body:{path, data:btoa(binary)}});
          if (result.duplicate) duplicates++;
          else if (result.updated) updated++;
          else if (result.state === 'extracted') extracted++;
          else if (result.state === 'skipped') {
            skipped++;
          } else {unsupported++; failures.push({path, reason:result.reason || '无法提取 Torch 用例'});}
        } catch (error) { failed++; failures.push({path, reason:error.message || '上传失败'}); }
        count++; status.textContent = `已处理 ${count} 个文件：新增 ${extracted}，更新 ${updated} 个用例，已存在 ${duplicates}，跳过 ${skipped}，不支持 ${unsupported}，上传失败 ${failed}`;
      }
    } finally {
      status.textContent = `导入完成：已处理 ${count} 个文件，新增 ${extracted}，更新 ${updated} 个用例，已存在 ${duplicates}，跳过 ${skipped}，失败 ${unsupported + failed}`;
      if (failures.length) {
        const body = el('tbody');
        for (const {path, reason} of failures) body.append(el('tr', {}, el('td', {}, path), el('td', {}, reason)));
        output.append(el('h3', {}, `导入失败的用例（${failures.length}）`),
          el('table', {class:'grid'}, el('thead', {}, el('tr', {},
            el('th', {}, '文件路径'), el('th', {}, '失败原因'))), body));
      }
      busy = false; files.disabled = drop.disabled = false; await onImported();
    }
  }
  files.onchange = async () => {
    await upload([...files.files].map(file => ({file, path:file.name})));
    files.value = '';
  };
  const drop = el('button', {type:'button', class:'baize-dropzone', onclick:() => files.click(), 'aria-label':'上传 Baize Torch 用例'},
    el('span', {class:'baize-dropzone-plus', 'aria-hidden':'true'}, '＋'),
    el('span', {class:'baize-dropzone-title'}, '点击上传或将文件、目录拖到这里'),
    el('span', {class:'baize-dropzone-hint'}, '支持多个 .py 文件 · 仅导入 Torch 用例'));
  drop.ondragover = event => {event.preventDefault(); if (!busy) drop.classList.add('is-dragging');};
  drop.ondragleave = event => {if (!drop.contains(event.relatedTarget)) drop.classList.remove('is-dragging');};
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
    drop.classList.remove('is-dragging');
    if (busy) return;
    const entries = [...event.dataTransfer.items].map(item => item.webkitGetAsEntry?.()).filter(Boolean);
    try {
      if (entries.length) {
        const gathered = [];
        for (const entry of entries) gathered.push(...await walk(entry));
        await upload(gathered);
      } else await upload([...event.dataTransfer.files].map(file => ({file,path:file.name})));
    } catch (error) {status.hidden = false; status.textContent = error.message;}
  };
  return el('section', {class:'panel'}, el('h2', {}, '导入 Baize Torch 用例'),
    drop, files, status,
    output);
}
