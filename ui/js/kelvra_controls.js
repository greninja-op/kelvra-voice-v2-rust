/*
 * Kelvra controls: custom replacements for browser-default form widgets.
 *
 *   KelvraControls.upgrade(root)   turns every <select> inside root into a Kelvra dropdown.
 *                                  The <select> stays in the DOM (hidden) as the source of truth,
 *                                  so form.name.value, select.value and "change" listeners keep working.
 *   data-k-tip="text"              on any element shows a Kelvra tooltip on hover and keyboard focus
 *                                  (use instead of the title attribute, which draws the OS tooltip).
 *
 * Opt out for one select with data-k-native (only when a native control is truly required).
 */
(function () {
  "use strict";

  const CHEVRON = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>';
  const CHECK = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>';
  const reduceMotion = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let uid = 0;
  const nextId = (p) => `${p}-${++uid}`;

  // Menus and tooltips go in the nearest full-window layer so dialogs and sheets do not clip them.
  const layerFor = (el) => el.closest(".ps-sheet-layer, .settings-modal-backdrop, [data-k-layer]") || document.body;

  // ---------------------------------------------------------------------------------------------
  // Dropdown
  // ---------------------------------------------------------------------------------------------

  let open = null; // { select, trigger, menu, active, cleanup }

  function label(select) {
    const o = select.options[select.selectedIndex];
    return o ? o.textContent : "";
  }

  function sync(select) {
    const t = select._kTrigger;
    if (t) t.querySelector(".k-select-value").textContent = label(select);
  }

  function upgradeOne(select) {
    if (select._kTrigger || select.hasAttribute("data-k-native") || select.multiple) return;
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "k-select" + (select.dataset.kClass ? ` ${select.dataset.kClass}` : "");
    trigger.setAttribute("aria-haspopup", "listbox");
    trigger.setAttribute("aria-expanded", "false");
    if (select.getAttribute("aria-label")) trigger.setAttribute("aria-label", select.getAttribute("aria-label"));
    if (select.labels && select.labels.length) {
      const ids = Array.from(select.labels).map((l) => l.id || (l.id = nextId("k-lbl")));
      trigger.setAttribute("aria-labelledby", ids.join(" "));
    }
    if (select.disabled) trigger.disabled = true;
    trigger.innerHTML = `<span class="k-select-value"></span><span class="k-select-chevron">${CHEVRON}</span>`;
    select.classList.add("k-native-hidden");
    select.tabIndex = -1;
    select.setAttribute("aria-hidden", "true");
    select.insertAdjacentElement("afterend", trigger);
    select._kTrigger = trigger;
    trigger._kSelect = select;
    sync(select);
    select.addEventListener("change", () => sync(select));
    trigger.addEventListener("click", () => (open && open.select === select ? close(true) : show(select)));
    trigger.addEventListener("keydown", (ev) => {
      if (["ArrowDown", "ArrowUp", "Enter", " "].includes(ev.key)) {
        ev.preventDefault();
        show(select);
      }
    });
  }

  function upgrade(root) {
    (root || document).querySelectorAll("select").forEach(upgradeOne);
  }

  function place(trigger, menu) {
    const r = trigger.getBoundingClientRect();
    const gap = 4;
    menu.style.minWidth = `${Math.round(r.width)}px`;
    menu.style.left = "0px";
    menu.style.top = "0px";
    const mh = menu.offsetHeight;
    const mw = menu.offsetWidth;
    const below = window.innerHeight - r.bottom - gap - 8;
    const above = r.top - gap - 8;
    const up = mh > below && above > below;
    const top = up ? r.top - gap - Math.min(mh, above) : r.bottom + gap;
    // Line the menu up with the trigger's left edge, or its right edge when the menu would run past the panel it is in.
    const panel = trigger.closest("[data-k-bounds], .ps-sheet, .ps-page, .settings-content-container");
    const edge = panel ? panel.getBoundingClientRect().right : window.innerWidth - 8;
    const alignRight = mw > r.width && r.left + mw > edge;
    const left = Math.max(8, Math.min(alignRight ? r.right - mw : r.left, window.innerWidth - mw - 8));
    menu.style.maxHeight = `${Math.max(120, Math.min(320, up ? above : below))}px`;
    menu.style.left = `${Math.round(left)}px`;
    menu.style.top = `${Math.round(top)}px`;
    menu.classList.toggle("is-up", up);
  }

  function show(select) {
    if (open) close(false);
    const trigger = select._kTrigger;
    const menu = document.createElement("div");
    menu.className = "k-menu";
    menu.id = nextId("k-menu");
    menu.setAttribute("role", "listbox");
    menu.tabIndex = -1;
    if (trigger.getAttribute("aria-label")) menu.setAttribute("aria-label", trigger.getAttribute("aria-label"));
    menu.innerHTML = Array.from(select.options)
      .map((o, i) => {
        const sel = i === select.selectedIndex;
        return `<div class="k-opt${sel ? " is-selected" : ""}${o.disabled ? " is-disabled" : ""}" role="option" id="${menu.id}-${i}" data-i="${i}" aria-selected="${sel}"${o.disabled ? ' aria-disabled="true"' : ""}><span class="k-opt-text"></span><span class="k-opt-check">${sel ? CHECK : ""}</span></div>`;
      })
      .join("");
    menu.querySelectorAll(".k-opt-text").forEach((el, i) => (el.textContent = select.options[i].textContent));
    layerFor(trigger).appendChild(menu);
    place(trigger, menu);
    trigger.setAttribute("aria-expanded", "true");
    trigger.setAttribute("aria-controls", menu.id);
    trigger.classList.add("is-open");
    if (!reduceMotion()) requestAnimationFrame(() => menu.classList.add("is-in"));
    else menu.classList.add("is-in");

    const state = { select, trigger, menu, active: Math.max(0, select.selectedIndex), typed: "", typedAt: 0 };
    open = state;
    setActive(state, state.active, true);
    menu.focus({ preventScroll: true });

    menu.addEventListener("pointermove", (ev) => {
      const o = ev.target.closest(".k-opt");
      if (o && !o.classList.contains("is-disabled")) setActive(state, Number(o.dataset.i), false);
    });
    menu.addEventListener("click", (ev) => {
      const o = ev.target.closest(".k-opt");
      if (o && !o.classList.contains("is-disabled")) choose(state, Number(o.dataset.i));
    });
    menu.addEventListener("keydown", (ev) => onMenuKey(state, ev));
    const outside = (ev) => {
      if (!menu.contains(ev.target) && !trigger.contains(ev.target)) close(false);
    };
    const onScroll = (ev) => {
      if (!menu.contains(ev.target)) close(false);
    };
    const onResize = () => close(false);
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", onResize);
    state.cleanup = () => {
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", onResize);
    };
  }

  function setActive(state, i, scroll) {
    const opts = state.menu.querySelectorAll(".k-opt");
    if (!opts.length) return;
    i = Math.max(0, Math.min(opts.length - 1, i));
    opts.forEach((o) => o.classList.remove("is-active"));
    opts[i].classList.add("is-active");
    state.active = i;
    state.menu.setAttribute("aria-activedescendant", opts[i].id);
    if (scroll) opts[i].scrollIntoView({ block: "nearest" });
  }

  function step(state, dir) {
    const opts = state.menu.querySelectorAll(".k-opt");
    let i = state.active;
    for (let n = 0; n < opts.length; n++) {
      i = Math.max(0, Math.min(opts.length - 1, i + dir));
      if (!opts[i].classList.contains("is-disabled")) break;
    }
    setActive(state, i, true);
  }

  function onMenuKey(state, ev) {
    const n = state.select.options.length;
    switch (ev.key) {
      case "ArrowDown":
        ev.preventDefault();
        step(state, 1);
        break;
      case "ArrowUp":
        ev.preventDefault();
        step(state, -1);
        break;
      case "Home":
        ev.preventDefault();
        setActive(state, 0, true);
        break;
      case "End":
        ev.preventDefault();
        setActive(state, n - 1, true);
        break;
      case "Enter":
      case " ":
        ev.preventDefault();
        if (!state.select.options[state.active].disabled) choose(state, state.active);
        break;
      case "Escape":
        ev.preventDefault();
        ev.stopPropagation();
        close(true);
        break;
      case "Tab":
        close(false);
        break;
      default:
        if (ev.key.length === 1 && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
          const now = Date.now();
          state.typed = (now - state.typedAt < 700 ? state.typed : "") + ev.key.toLowerCase();
          state.typedAt = now;
          const opts = Array.from(state.select.options);
          const hit = opts.findIndex((o, i) => !o.disabled && o.textContent.trim().toLowerCase().startsWith(state.typed) && (state.typed.length > 1 || i > state.active));
          const any = hit >= 0 ? hit : opts.findIndex((o) => !o.disabled && o.textContent.trim().toLowerCase().startsWith(state.typed));
          if (any >= 0) setActive(state, any, true);
        }
    }
  }

  function choose(state, i) {
    const { select } = state;
    const changed = select.selectedIndex !== i;
    select.selectedIndex = i;
    close(true);
    if (changed) {
      select.dispatchEvent(new Event("input", { bubbles: true }));
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
    sync(select);
  }

  function close(refocus) {
    if (!open) return;
    const { trigger, menu, cleanup } = open;
    open = null;
    cleanup && cleanup();
    trigger.setAttribute("aria-expanded", "false");
    trigger.removeAttribute("aria-controls");
    trigger.classList.remove("is-open");
    if (reduceMotion()) menu.remove();
    else {
      menu.classList.remove("is-in");
      setTimeout(() => menu.remove(), 120);
    }
    if (refocus && trigger.isConnected) trigger.focus({ preventScroll: true });
  }

  // ---------------------------------------------------------------------------------------------
  // Tooltip
  // ---------------------------------------------------------------------------------------------

  let tip = null;
  let tipFor = null;
  let tipTimer = null;

  function showTip(el) {
    const text = el.getAttribute("data-k-tip");
    if (!text) return;
    hideTip();
    tipFor = el;
    tip = document.createElement("div");
    tip.className = "k-tip";
    tip.setAttribute("role", "tooltip");
    tip.id = nextId("k-tip");
    tip.textContent = text;
    layerFor(el).appendChild(tip);
    el.setAttribute("aria-describedby", tip.id);
    const r = el.getBoundingClientRect();
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    const up = r.top - h - 8 > 8;
    const top = up ? r.top - h - 6 : r.bottom + 6;
    const left = Math.max(8, Math.min(r.left + r.width / 2 - w / 2, window.innerWidth - w - 8));
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
    tip.classList.toggle("is-below", !up);
    if (reduceMotion()) tip.classList.add("is-in");
    else requestAnimationFrame(() => tip && tip.classList.add("is-in"));
  }

  function hideTip() {
    clearTimeout(tipTimer);
    if (tipFor) tipFor.removeAttribute("aria-describedby");
    if (tip) tip.remove();
    tip = null;
    tipFor = null;
  }

  document.addEventListener("mouseover", (ev) => {
    const el = ev.target.closest && ev.target.closest("[data-k-tip]");
    if (!el || el === tipFor) return;
    clearTimeout(tipTimer);
    tipTimer = setTimeout(() => el.isConnected && el.matches(":hover") && showTip(el), 350);
  });
  document.addEventListener("mouseout", (ev) => {
    const el = ev.target.closest && ev.target.closest("[data-k-tip]");
    if (el && !el.contains(ev.relatedTarget)) {
      clearTimeout(tipTimer);
      if (el === tipFor) hideTip();
    }
  });
  document.addEventListener("focusin", (ev) => {
    const el = ev.target.closest && ev.target.closest("[data-k-tip]");
    if (el && ev.target.matches(":focus-visible")) showTip(el);
  });
  document.addEventListener("focusout", () => hideTip());
  document.addEventListener("pointerdown", () => hideTip(), true);
  document.addEventListener("scroll", () => hideTip(), true);
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && tip) hideTip();
  });

  window.KelvraControls = { upgrade, sync, close: () => close(false) };
})();
