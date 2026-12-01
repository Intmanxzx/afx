"use strict";
import { PAGES } from "./router.js";
import { baizeImportPanel } from './baize-import.js';
import { baizeLibrary } from './baize-library.js';

PAGES.models = async (root, params) => {
  const library = baizeLibrary(params);
  root.append(baizeImportPanel(library.refresh), library.panel);
  await library.refresh();
};
