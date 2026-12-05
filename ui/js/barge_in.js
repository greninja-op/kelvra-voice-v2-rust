/**
 * Kelvra Voice — P1-5 barge-in HUD helpers (pure, dependency-free).
 *
 * Speech during TTS output cancels the announcement and starts listening.
 * The HUD <audio> element owns voice-surface playback; starting capture
 * MUST stop it first (delivered bytes cannot be recalled server-side).
 *
 * Works as a browser global (`window.KelvraBargeIn`) and as a Node module
 * (for unit tests — no DOM access in this file).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.KelvraBargeIn = api;
})(typeof window !== "undefined" ? window : globalThis, function () {
  /**
   * Endpointed speech during playback = barge event for callers.
   * Mirrors `src/vad.py::is_barge_event` (keep the two in sync).
   */
  function isBargeEvent({ vadEndpointFired, ttsPlaying }) {
    return Boolean(vadEndpointFired && ttsPlaying);
  }

  /**
   * Mic-start playback action: "stop" when TTS audio is playing (caller
   * must pause the <audio> element first), else "none".
   */
  function micStartPlaybackAction({ isPlaying }) {
    return isPlaying ? "stop" : "none";
  }

  return { isBargeEvent, micStartPlaybackAction };
});
