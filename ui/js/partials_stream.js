/* Kelvra P1-7 shared partials-stream reconcile helper.
 * Pure functions only (no DOM): mirrors src/partials_stream.py semantics.
 * Event shape: {type: "partial"|"final", text: string, seq: number}.
 * Rule: apply only events with seq newer than state.seq (drop stale /
 * duplicates); a "final" event replaces all prior partials (reconcile).
 * Rendering callers MUST assign this text via textContent only.
 */
(function () {
  "use strict";

  function emptyState() {
    return { text: "", seq: 0, isFinal: false };
  }

  function toSeq(value) {
    var n = Number(value);
    if (!isFinite(n) || n < 0) return -1;
    return Math.floor(n);
  }

  function applyStreamEvent(state, event) {
    if (!state || !event || typeof event !== "object") return state;
    var seq = toSeq(event.seq);
    if (seq <= (state.seq || 0)) return state; // stale or duplicate: drop
    if (event.type !== "partial" && event.type !== "final") return state;
    if (typeof event.text !== "string") return state;
    var next = { text: event.text, seq: seq, isFinal: event.type === "final" };
    // ST-1: carry the confirmed/tentative split only when the event has it,
    // so legacy text-only events keep the exact original shape.
    if (event.confirmed !== undefined || event.tentative !== undefined) {
      next.confirmed = typeof event.confirmed === "string"
        ? event.confirmed
        : (event.type === "final" ? event.text : "");
      next.tentative = typeof event.tentative === "string"
        ? event.tentative
        : (event.type === "final" ? "" : event.text);
    }
    return next;
  }

  function reconcileEvents(events) {
    var state = emptyState();
    if (!events || !events.length) return state;
    var ordered = events.slice().sort(function (a, b) {
      return toSeq(a && a.seq) - toSeq(b && b.seq);
    });
    for (var i = 0; i < ordered.length; i++) {
      state = applyStreamEvent(state, ordered[i]);
    }
    return state;
  }

  var KelvraPartialsApi = {
    emptyState: emptyState,
    applyStreamEvent: applyStreamEvent,
    reconcileEvents: reconcileEvents,
  };

  if (typeof window !== "undefined") {
    window.KelvraPartials = KelvraPartialsApi;
  }
  // globalThis carries the API under ESM scopes (e.g. require(esm)); the
  // browser path via window is unchanged.
  if (typeof globalThis !== "undefined") {
    globalThis.KelvraPartials = KelvraPartialsApi;
  }
  try {
    if (typeof module !== "undefined" && module.exports) {
      module.exports = KelvraPartialsApi;
    }
  } catch (e) {
    /* ESM scope: globalThis carries the API. */
  }
})();
