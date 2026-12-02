"use strict";
import { el, errorBox } from './core.js';

// Each visible region owns its request, errors and retry; siblings never wait for it.
export function loadRegion(target, read, render) {
  let version = 0;
  const load = async () => {
    const ticket = ++version;
    target.setAttribute('aria-busy', 'true');
    try {
      const data = await read();
      if (ticket === version && target.isConnected) render(data);
    } catch (err) {
      if (ticket === version && target.isConnected && err.name !== 'AbortError')
        target.replaceChildren(errorBox(err), el('button', {onclick:load}, '重试'));
    } finally {
      if (ticket === version) target.removeAttribute('aria-busy');
    }
  };
  void load();
  return load;
}
