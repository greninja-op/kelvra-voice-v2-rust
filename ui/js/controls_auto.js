/*
 * Kelvra Voice: apply Kelvra controls everywhere, including content the HUD renders later
 * (Settings, Style, Notetaker). Copied library: js/kelvra_controls.js (from KELVRA Bench).
 */
(function () {
  "use strict";
  if (!window.KelvraControls) return;
  const KC = window.KelvraControls;

  // Programmatic select.value / selectedIndex changes fire no event, so keep the
  // visible Kelvra dropdown in step with the hidden <select>.
  const proto = HTMLSelectElement.prototype;
  ["value", "selectedIndex"].forEach((prop) => {
    const desc = Object.getOwnPropertyDescriptor(proto, prop);
    if (!desc || !desc.set) return;
    Object.defineProperty(proto, prop, {
      configurable: true,
      enumerable: desc.enumerable,
      get: desc.get,
      set(v) {
        desc.set.call(this, v);
        if (this._kTrigger) KC.sync(this);
      },
    });
  });

  // title="..." draws the OS tooltip; move it to the Kelvra tooltip.
  function convertTitles(root) {
    (root.querySelectorAll ? root.querySelectorAll("[title]") : []).forEach((el) => {
      const t = el.getAttribute("title");
      if (t && !el.hasAttribute("data-k-tip")) el.setAttribute("data-k-tip", t);
      el.removeAttribute("title");
    });
  }

  function apply(root) {
    KC.upgrade(root);
    // Options may have been rebuilt since the last pass; refresh the visible labels.
    root.querySelectorAll("select").forEach((s) => s._kTrigger && KC.sync(s));
    convertTitles(root);
  }

  function start() {
    apply(document);
    let pending = false;
    new MutationObserver(() => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => {
        pending = false;
        apply(document);
      });
    }).observe(document.body, { childList: true, subtree: true });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
