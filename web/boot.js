// web/boot.js - applies saved visual preferences before first paint (no theme flash, CSP-friendly external file).
"use strict";
(function () {
  try {
    var s = JSON.parse(localStorage.getItem("slender.settings") || "{}"), d = document.documentElement;
    var t = s.theme || "black";
    if (t === "system") t = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "black";
    d.dataset.theme = t;
    d.dataset.font = s.font || "system";
    d.dataset.corners = s.corners || "soft";
    d.dataset.size = s.textSize || "normal";
  } catch (e) { /* storage blocked: defaults in <html> tag stay */ }
})();
