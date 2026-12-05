/*
 * Kelvra Voice desktop: push-to-talk settings card and the in-app transcript hand-off.
 *
 * Only runs inside the Tauri app (window.__TAURI__ present). It adds a "Push to talk" card to
 * the Settings panel whenever app.js renders it into #artifactContentBody, and talks to the
 * app through three commands: ptt_get_config, ptt_set_config, ptt_capture_pause.
 */
(function () {
  "use strict";
  var tauri = window.__TAURI__;
  if (!tauri || !tauri.core || typeof tauri.core.invoke !== "function") return;
  var invoke = tauri.core.invoke;

  var CARD_ID = "pttSettingsCard";
  var view = null;

  // KeyboardEvent.code -> shortcut main-key name accepted by the app.
  function mainKeyName(code) {
    if (code === "ControlRight") return "RightCtrl";
    if (code === "AltRight") return "RightAlt";
    if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) return code;
    if (["CapsLock", "ScrollLock", "Pause", "Insert", "Space"].indexOf(code) >= 0) return code;
    return null;
  }

  function label(name) {
    return String(name || "")
      .split("+")
      .map(function (p) {
        return { RightCtrl: "Right Ctrl", RightAlt: "Right Alt", CapsLock: "Caps Lock", ScrollLock: "Scroll Lock" }[p] || p;
      })
      .join(" + ");
  }

  function el(tag, attrs, children) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") n.textContent = attrs[k];
      else if (k === "className") n.className = attrs[k];
      else n.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) n.appendChild(c); });
    return n;
  }

  function option(value, text) {
    var o = document.createElement("option");
    o.value = value;
    o.textContent = text;
    return o;
  }

  function fieldLabel(text, forId) {
    return el("label", { className: "ptt-field-label", for: forId, text: text });
  }

  function toggle(id, ariaLabel) {
    var input = el("input", { type: "checkbox", id: id, "aria-label": ariaLabel });
    return { wrap: el("label", { className: "settings-toggle-switch" }, [input, el("span", { className: "toggle-slider" })]), input: input };
  }

  function buildCard() {
    var enable = toggle("pttEnabled", "Enable push to talk");
    var mode = el("select", { className: "settings-field-select", id: "pttMode" });
    mode.appendChild(option("hold", "Hold the key while speaking"));
    mode.appendChild(option("toggle", "Press to start, press again to stop"));
    var insert = el("select", { className: "settings-field-select", id: "pttInsert" });
    insert.appendChild(option("type", "Type the text"));
    insert.appendChild(option("paste", "Paste from the clipboard"));
    var longPaste = toggle("pttLongPaste", "Paste long text instead of typing it");
    var keyBtn = el("button", { type: "button", className: "ptt-key-button", id: "pttKey", "aria-describedby": "pttKeyHint" });
    var keyHint = el("span", { className: "ptt-hint", id: "pttKeyHint" });
    var statusDot = el("span", { className: "ptt-status-dot", "aria-hidden": "true" });
    var statusText = el("span", { className: "ptt-status-text", id: "pttStatusText" });

    var card = el("div", { className: "settings-card ptt-card", id: CARD_ID }, [
      el("div", { className: "settings-card-header" }, [
        el("span", { className: "settings-card-label", text: "Push to talk" }),
        enable.wrap
      ]),
      el("p", {
        className: "settings-card-desc",
        text: "Dictate into any app. Hold the shortcut, speak, release: the text is typed where your cursor is. If focus moves while you speak, the text is copied instead so it never lands in the wrong window."
      }),
      el("div", { className: "settings-card-control ptt-row" }, [
        fieldLabel("Shortcut", "pttKey"),
        el("div", { className: "ptt-key-row" }, [keyBtn, keyHint])
      ]),
      el("div", { className: "settings-card-control ptt-row" }, [fieldLabel("Mode", "pttMode"), mode]),
      el("div", { className: "settings-card-control ptt-row" }, [fieldLabel("Insert by", "pttInsert"), insert]),
      el("div", { className: "settings-card-control ptt-row ptt-inline" }, [
        el("span", { className: "ptt-field-label", id: "pttLongPasteLabel", text: "Paste text longer than 400 characters" }),
        longPaste.wrap
      ]),
      el("div", { className: "ptt-status", role: "status", "aria-live": "polite" }, [statusDot, statusText])
    ]);

    var capturing = false;

    function render() {
      if (!view) return;
      var c = view.config, s = view.status;
      enable.input.checked = !!c.enabled;
      mode.value = c.mode;
      insert.value = c.insert_mode;
      longPaste.input.checked = !!c.paste_long_text;
      longPaste.input.disabled = c.insert_mode !== "type";
      document.getElementById("pttLongPasteLabel").textContent =
        "Paste text longer than " + c.long_text_chars + " characters";
      if (!capturing) {
        keyBtn.textContent = label(c.key);
        keyHint.textContent = "Change";
      }
      var state, text;
      if (!s.supported) { state = "error"; text = s.error || "Not supported on this platform yet."; }
      else if (s.error) { state = "error"; text = s.error; }
      else if (!c.enabled) { state = "idle"; text = "Off. The shortcut is not watched."; }
      else if (s.paused) { state = "blocked"; text = "Paused while you pick a shortcut."; }
      else if (s.hook_active) { state = "complete"; text = "Listening for " + label(c.key) + " in every app."; }
      else { state = "blocked"; text = "Shortcut not active."; }
      if (s.warning) text += " " + s.warning;
      statusDot.dataset.state = state;
      statusText.textContent = text;
      [enable.input, mode, insert, keyBtn].forEach(function (n) { n.disabled = !s.supported; });
    }

    function save(patch) {
      var next = Object.assign({}, view.config, patch);
      return invoke("ptt_set_config", { config: next })
        .then(function (v) { view = v; render(); })
        .catch(function (e) {
          statusDot.dataset.state = "error";
          statusText.textContent = "Not saved: " + String(e);
          render();
        });
    }

    enable.input.addEventListener("change", function () { save({ enabled: enable.input.checked }); });
    mode.addEventListener("change", function () { save({ mode: mode.value }); });
    insert.addEventListener("change", function () { save({ insert_mode: insert.value }); });
    longPaste.input.addEventListener("change", function () { save({ paste_long_text: longPaste.input.checked }); });

    function endCapture(name) {
      capturing = false;
      keyBtn.classList.remove("capturing");
      document.removeEventListener("keydown", onCaptureKey, true);
      document.removeEventListener("keyup", swallowKey, true);
      invoke("ptt_capture_pause", { paused: false })
        .then(function (v) { view = v; if (name) return save({ key: name }); render(); })
        .catch(function () { render(); });
    }

    function swallowKey(e) { e.preventDefault(); e.stopPropagation(); }

    function onCaptureKey(e) {
      e.preventDefault();
      e.stopPropagation();
      if (e.repeat) return;
      if (e.key === "Escape") { endCapture(null); return; }
      if (["ControlLeft", "ShiftLeft", "ShiftRight", "AltLeft", "MetaLeft", "MetaRight"].indexOf(e.code) >= 0) {
        keyHint.textContent = "Now press the main key";
        return;
      }
      var main = mainKeyName(e.code);
      if (!main) {
        keyHint.textContent = "That key is not allowed. Use F1-F24, Right Ctrl, Right Alt, Caps Lock, Scroll Lock, Pause, Insert, or Ctrl/Shift with one of them or Space.";
        return;
      }
      var modifierKey = main === "RightCtrl" || main === "RightAlt";
      var prefix = "";
      if (!modifierKey) {
        if (e.altKey || e.metaKey) { keyHint.textContent = "Alt and Win cannot be part of the shortcut."; return; }
        if (e.ctrlKey) prefix += "Ctrl+";
        if (e.shiftKey) prefix += "Shift+";
      }
      if (main === "Space" && !prefix) { keyHint.textContent = "Space needs Ctrl and/or Shift with it."; return; }
      endCapture(prefix + main);
    }

    keyBtn.addEventListener("click", function () {
      if (capturing) { endCapture(null); return; }
      capturing = true;
      keyBtn.classList.add("capturing");
      keyBtn.textContent = "Press a key";
      keyHint.textContent = "Esc cancels";
      document.addEventListener("keydown", onCaptureKey, true);
      document.addEventListener("keyup", swallowKey, true);
      invoke("ptt_capture_pause", { paused: true }).then(function (v) { view = v; render(); }).catch(function () {});
    });

    card._pttRender = render;
    return card;
  }

  function ensureCard(body) {
    var container = body.querySelector(".settings-view-container");
    if (!container || document.getElementById(CARD_ID)) return;
    var card = buildCard();
    container.appendChild(card);
    invoke("ptt_get_config")
      .then(function (v) { view = v; card._pttRender(); })
      .catch(function (e) {
        var t = card.querySelector(".ptt-status-text");
        if (t) t.textContent = "Push-to-talk settings unavailable: " + String(e);
      });
  }

  // In-app hand-off: called by the app when the shortcut was used while Kelvra Voice had focus.
  function insertIntoField(field, text) {
    if (field.isContentEditable) {
      document.execCommand("insertText", false, text);
      return true;
    }
    if (typeof field.setRangeText !== "function") return false;
    var start = field.selectionStart, end = field.selectionEnd;
    if (start == null) return false;
    field.setRangeText(text, start, end, "end");
    field.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  }

  var toastTimer = null;
  function showToast(text) {
    var t = document.getElementById("pttToast");
    if (!t) {
      t = el("div", { id: "pttToast", className: "ptt-toast", role: "status", "aria-live": "polite" }, [
        el("div", { className: "ptt-toast-head" }, [
          el("span", { className: "ptt-toast-title", text: "Push to talk" }),
          el("button", { type: "button", className: "ptt-toast-btn", id: "pttToastCopy", text: "Copy" }),
          el("button", { type: "button", className: "ptt-toast-btn", id: "pttToastClose", text: "Dismiss" })
        ]),
        el("p", { className: "ptt-toast-text", id: "pttToastText" })
      ]);
      document.body.appendChild(t);
      document.getElementById("pttToastClose").addEventListener("click", function () { t.classList.remove("shown"); });
      document.getElementById("pttToastCopy").addEventListener("click", function () {
        var btn = this;
        var value = document.getElementById("pttToastText").textContent;
        (navigator.clipboard ? navigator.clipboard.writeText(value) : Promise.reject())
          .then(function () { btn.textContent = "Copied"; })
          .catch(function () { btn.textContent = "Copy failed"; });
      });
    }
    document.getElementById("pttToastText").textContent = text;
    document.getElementById("pttToastCopy").textContent = "Copy";
    t.classList.add("shown");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove("shown"); }, 12000);
  }

  window.KelvraPTT = {
    onTranscript: function (payload) {
      var text = payload && typeof payload.text === "string" ? payload.text : "";
      if (!text) return;
      var f = document.activeElement;
      var editable = f && (f.isContentEditable ||
        f.tagName === "TEXTAREA" ||
        (f.tagName === "INPUT" && /^(text|search|url|email)?$/.test(f.type || "")));
      if (!(editable && !f.disabled && !f.readOnly && insertIntoField(f, text))) showToast(text);
      document.dispatchEvent(new CustomEvent("kelvra:ptt-transcript", { detail: { text: text } }));
    }
  };

  function start() {
    var body = document.getElementById("artifactContentBody");
    if (!body) return;
    ensureCard(body);
    new MutationObserver(function () { ensureCard(body); }).observe(body, { childList: true, subtree: true });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
