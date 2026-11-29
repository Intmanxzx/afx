"use strict";
import { PAGES, go } from "./router.js";

// Preserve old bookmarks while sharing discovery selection and filters.
PAGES["full-regression"] = async (root, params) => {
  go("discovery", { ...Object.fromEntries(params), sub: null });
};
