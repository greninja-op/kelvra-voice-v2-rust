/**
 * EchoScribe — Claude.ai Interface Controller
 * 
 * Implements:
 * - Spacebar & embedded mic streaming dictation
 * - Per-token fade-in animation in the live stream turn
 * - Universal Right-Panel Artifact Viewer for Personal Dictionary ("Corrected / Raw" toggle)
 * - Quiet App-Context indicator line
 * - Direct Swarm Bridge dispatch to CLI Workflow
 */

class EchoScribeApp {
  constructor() {
    this.isRecording = false;
    this.isPaused = false;
    this.activeTone = "clean";
    this.localOnly = true;
    this.swarmArmed = true;
    this.activeAppTarget = "VS Code";
    this.dictionaryData = {};
    this.activeArtifactMode = "corrected"; // "corrected" or "raw"
    this.currentArtifactType = "dictionary"; // "dictionary" or "settings"
    this.correctionStrength = "full";
    this.activeEngineId = "auto";
    this.wakeWordEnabled = false;
    this.wakeWordState = "idle";
    this.wakeWordLabel = "kelvra";
    this.vadEnabled = true;
    this.vadState = "idle";
    this.selectedAudioDeviceId = localStorage.getItem("echoscribe_audio_device") || "default";
    this.pendingCommandReplacement = "";
    this.pendingCommandTargetEl = null;
    this.pulseAnimFrame = null;
    this.mediaStream = null;
    this.mediaRecorder = null;
    this.audioChunks = [];
    this.audioContext = null;
    this.audioAnalyser = null;

    // Wispr Flow Views State
    this.activeView = "dictation";
    this.savedNotes = [];
    this.activeNote = null;
    this.isNotetakerRecording = false;
    this.notetakerDurationSec = 0;
    this.notetakerTimerInterval = null;
    this.snippetsData = {};
    this.activeTransform = "concise";
    this.isTransforming = false;
    this.scratchpadRecording = false;

    this.initElements();
    this.initEvents();
    this.loadInitialData();
  }

  escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  initElements() {
    // Window Topbar
    this.btnCommandMode = document.getElementById("btnCommandMode");
    this.bridgeToggleBtn = document.getElementById("bridgeToggleBtn");
    this.airgapBadge = document.getElementById("airgapBadge");
    this.wakeBadge = document.getElementById("wakeBadge");
    this.wakeDot = document.getElementById("wakeDot");
    this.wakeLabel = document.getElementById("wakeLabel");
    this.wakeToggleBtn = document.getElementById("wakeToggleBtn");
    this.wakeToggleLabel = document.getElementById("wakeToggleLabel");
    this.vadBadge = document.getElementById("vadBadge");
    this.vadDot = document.getElementById("vadDot");
    this.vadLabel = document.getElementById("vadLabel");
    this.vadToggleBtn = document.getElementById("vadToggleBtn");
    this.vadToggleLabel = document.getElementById("vadToggleLabel");
    this.currentWakeLabel = document.getElementById("currentWakeLabel");

    // Sidebar Navigation: 8 Wispr Flow views + Settings
    this.btnNavDictation = document.getElementById("btnNavDictation");
    this.btnNavNotetaker = document.getElementById("btnNavNotetaker");
    this.btnNavInsights = document.getElementById("btnNavInsights");
    this.btnNavDictionary = document.getElementById("btnNavDictionary");
    this.btnNavSnippets = document.getElementById("btnNavSnippets");
    this.btnNavStyle = document.getElementById("btnNavStyle");
    this.btnNavTransforms = document.getElementById("btnNavTransforms");
    this.btnNavScratchpad = document.getElementById("btnNavScratchpad");
    this.btnNavSettings = document.getElementById("btnNavSettings");
    this.sidebarRecentList = document.getElementById("sidebarRecentList");

    // 8 Main View Containers
    this.views = {
      dictation: document.getElementById("viewDictation"),
      notetaker: document.getElementById("viewNotetaker"),
      insights: document.getElementById("viewInsights"),
      dictionary: document.getElementById("viewDictionary"),
      snippets: document.getElementById("viewSnippets"),
      style: document.getElementById("viewStyle"),
      transforms: document.getElementById("viewTransforms"),
      scratchpad: document.getElementById("viewScratchpad"),
    };

    // Main Pane (Dictation view elements)
    this.conversationThread = document.getElementById("conversationThread");
    this.liveStreamingTurn = document.getElementById("liveStreamingTurn");
    this.liveTranscriptText = document.getElementById("liveTranscriptText");
    this.liveReplacementsContainer = document.getElementById("liveReplacementsContainer");
    this.liveStreamMeta = document.getElementById("liveStreamMeta");

    // Composer & App-Context Line
    this.currentAppTarget = document.getElementById("currentAppTarget");
    this.currentToneLabel = document.getElementById("currentToneLabel");
    this.currentEngineLabel = document.getElementById("currentEngineLabel");
    this.currentEgressLabel = document.getElementById("currentEgressLabel");
    this.composerPill = document.getElementById("composerPill");
    this.composerMicBtn = document.getElementById("composerMicBtn");
    this.composerPauseBtn = document.getElementById("composerPauseBtn");
    this.copyLatestBtn = document.getElementById("copyLatestBtn");
    this.dispatchSwarmBtn = document.getElementById("dispatchSwarmBtn");
    this.suggestionsChipsRow = document.getElementById("suggestionsChipsRow");

    // Command Mode Diff Elements
    this.commandDiffContainer = document.getElementById("commandDiffContainer");
    this.commandDiffBody = document.getElementById("commandDiffBody");
    this.btnDiscardCommand = document.getElementById("btnDiscardCommand");
    this.btnAcceptCommand = document.getElementById("btnAcceptCommand");

    // Notetaker View Elements
    this.btnNotetakerRecord = document.getElementById("btnNotetakerRecord");
    this.notetakerRecordLabel = document.getElementById("notetakerRecordLabel");
    this.notetakerTimer = document.getElementById("notetakerTimer");
    this.btnNotetakerPaste = document.getElementById("btnNotetakerPaste");
    this.notetakerSearchInput = document.getElementById("notetakerSearchInput");
    this.btnNotetakerNewNote = document.getElementById("btnNotetakerNewNote");
    this.notetakerNotesList = document.getElementById("notetakerNotesList");
    this.noteTitleInput = document.getElementById("noteTitleInput");
    this.noteMetaDate = document.getElementById("noteMetaDate");
    this.noteSummaryText = document.getElementById("noteSummaryText");
    this.notePointsList = document.getElementById("notePointsList");
    this.noteActionItemsList = document.getElementById("noteActionItemsList");
    this.noteTranscriptBody = document.getElementById("noteTranscriptBody");
    this.btnNoteCopyMd = document.getElementById("btnNoteCopyMd");
    this.btnNoteDelete = document.getElementById("btnNoteDelete");
    this.btnAddActionItem = document.getElementById("btnAddActionItem");

    // Insights View Elements
    this.btnRefreshStats = document.getElementById("btnRefreshStats");
    this.statTotalWords = document.getElementById("statTotalWords");
    this.statTimeSaved = document.getElementById("statTimeSaved");
    this.statWpm = document.getElementById("statWpm");
    this.statStreak = document.getElementById("statStreak");
    this.activityBarsRow = document.getElementById("activityBarsRow");
    this.groqLatencyMetric = document.getElementById("groqLatencyMetric");
    this.groqRemainingMetric = document.getElementById("groqRemainingMetric");
    this.milestoneRankBadge = document.getElementById("milestoneRankBadge");
    this.milestonePercent = document.getElementById("milestonePercent");
    this.milestoneProgressBar = document.getElementById("milestoneProgressBar");

    // Dictionary View Elements
    this.btnDictViewAddWord = document.getElementById("btnDictViewAddWord");
    this.dictSearchInput = document.getElementById("dictSearchInput");
    this.dictAddDrawer = document.getElementById("dictAddDrawer");
    this.btnCloseDictDrawer = document.getElementById("btnCloseDictDrawer");
    this.dictInputSpoken = document.getElementById("dictInputSpoken");
    this.dictInputReplacement = document.getElementById("dictInputReplacement");
    this.dictInputCategory = document.getElementById("dictInputCategory");
    this.btnSaveWordPair = document.getElementById("btnSaveWordPair");
    this.dictTableBody = document.getElementById("dictTableBody");

    // Snippets View Elements
    this.btnOpenNewSnippet = document.getElementById("btnOpenNewSnippet");
    this.snippetDrawer = document.getElementById("snippetDrawer");
    this.btnCloseSnippetDrawer = document.getElementById("btnCloseSnippetDrawer");
    this.btnCancelSnippet = document.getElementById("btnCancelSnippet");
    this.btnSaveSnippet = document.getElementById("btnSaveSnippet");
    this.snippetCueInput = document.getElementById("snippetCueInput");
    this.snippetContentInput = document.getElementById("snippetContentInput");
    this.snippetsGrid = document.getElementById("snippetsGrid");

    // Style View Elements
    this.tonesSelectionGrid = document.getElementById("tonesSelectionGrid");
    this.btnSaveStyleSettings = document.getElementById("btnSaveStyleSettings");
    this.selectFillerAggressiveness = document.getElementById("selectFillerAggressiveness");
    this.checkPreserveJargon = document.getElementById("checkPreserveJargon");
    this.checkAutoPunctuate = document.getElementById("checkAutoPunctuate");
    this.appRoutingTableBody = document.getElementById("appRoutingTableBody");

    // Transforms View Elements
    this.transformPresetsBar = document.getElementById("transformPresetsBar");
    this.transformSourceInput = document.getElementById("transformSourceInput");
    this.transformSourceWords = document.getElementById("transformSourceWords");
    this.btnExecuteTransform = document.getElementById("btnExecuteTransform");
    this.transformResultBox = document.getElementById("transformResultBox");
    this.transformResultWords = document.getElementById("transformResultWords");
    this.transformReductionBadge = document.getElementById("transformReductionBadge");
    this.btnCopyTransformResult = document.getElementById("btnCopyTransformResult");
    this.btnApplyTransformToDictation = document.getElementById("btnApplyTransformToDictation");
    this.btnTransformVoiceInput = document.getElementById("btnTransformVoiceInput");
    this.btnTransformClear = document.getElementById("btnTransformClear");

    // Scratchpad View Elements
    this.btnScratchpadRecord = document.getElementById("btnScratchpadRecord");
    this.scratchpadRecordLabel = document.getElementById("scratchpadRecordLabel");
    this.btnScratchpadCopy = document.getElementById("btnScratchpadCopy");
    this.btnScratchpadExport = document.getElementById("btnScratchpadExport");
    this.btnScratchpadClear = document.getElementById("btnScratchpadClear");
    this.spWordsCount = document.getElementById("spWordsCount");
    this.spCharsCount = document.getElementById("spCharsCount");
    this.spReadTime = document.getElementById("spReadTime");
    this.scratchpadTextarea = document.getElementById("scratchpadTextarea");

    // Universal Right-Panel Artifact Viewer
    this.rightPanel = document.getElementById("rightArtifactPanel");
    this.artifactViewToggle = document.getElementById("artifactViewToggle");
    this.btnArtifactCorrected = document.getElementById("btnArtifactCorrected");
    this.btnArtifactRaw = document.getElementById("btnArtifactRaw");
    this.artifactTitle = document.getElementById("artifactTitle");
    this.artifactBadge = document.getElementById("artifactBadge");
    this.btnArtifactCopy = document.getElementById("btnArtifactCopy");
    this.btnArtifactClose = document.getElementById("btnArtifactClose");
    this.artifactContentBody = document.getElementById("artifactContentBody");

    // Command Palette Modal
    this.paletteOverlay = document.getElementById("paletteOverlay");
    this.paletteSearchInput = document.getElementById("paletteSearchInput");

    // Talkback TTS Audio Player
    this.talkbackAudioPlayer = document.getElementById("talkbackAudioPlayer") || new Audio();
    this._talkbackObjectUrl = null;
    this.ttsStatus = null;
    this.ttsVoices = null;

    // P1-7 live partials stream (EventSource + textContent-only render).
    this.partialsSource = null;
    this.partialsSessionId = null;
    this.partialsState = null;
    this.partialsStreamActive = false;
  }

  initEvents() {
    // Topbar Actions
    this.btnCommandMode?.addEventListener("click", () => this.triggerCommandMode());
    this.bridgeToggleBtn?.addEventListener("click", () => this.toggleSwarmBridge());
    this.wakeToggleBtn?.addEventListener("click", () => this.setWakeWordEnabled(!this.wakeWordEnabled));
    this.vadToggleBtn?.addEventListener("click", () => this.setVadEnabled(!this.vadEnabled));

    // Wispr Flow Sidebar Navigation Clicks
    this.btnNavDictation?.addEventListener("click", () => this.switchMainView("dictation"));
    this.btnNavNotetaker?.addEventListener("click", () => this.switchMainView("notetaker"));
    this.btnNavInsights?.addEventListener("click", () => this.switchMainView("insights"));
    this.btnNavDictionary?.addEventListener("click", () => this.switchMainView("dictionary"));
    this.btnNavSnippets?.addEventListener("click", () => this.switchMainView("snippets"));
    this.btnNavStyle?.addEventListener("click", () => this.switchMainView("style"));
    this.btnNavTransforms?.addEventListener("click", () => this.switchMainView("transforms"));
    this.btnNavScratchpad?.addEventListener("click", () => this.switchMainView("scratchpad"));
    this.btnNavSettings?.addEventListener("click", () => this.openSettingsArtifact());

    // Mic Button, Pause Button & Composer Actions (Dictation)
    this.composerMicBtn?.addEventListener("click", () => this.toggleRecording());
    this.composerPauseBtn?.addEventListener("click", () => this.togglePause());
    this.copyLatestBtn?.addEventListener("click", () => this.copyLatestTranscript());
    this.dispatchSwarmBtn?.addEventListener("click", () => this.dispatchLatestToSwarm());
    this.btnDiscardCommand?.addEventListener("click", () => this.discardCommandEdit());
    this.btnAcceptCommand?.addEventListener("click", () => this.acceptCommandEdit());

    // Right-Panel Controls
    this.btnArtifactClose?.addEventListener("click", () => this.closeArtifact());
    this.btnArtifactCorrected?.addEventListener("click", () => this.setArtifactMode("corrected"));
    this.btnArtifactRaw?.addEventListener("click", () => this.setArtifactMode("raw"));
    this.btnArtifactCopy?.addEventListener("click", () => this.copyArtifactData());

    // Global Hotkeys: Spacebar (Hold-to-talk), ⌘K, Alt+C
    let spaceDown = false;
    window.addEventListener("keydown", (e) => {
      // ⌘K or Ctrl+K opens palette
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        this.openPalette();
        return;
      }

      // Alt+C toggles Command Mode
      if (e.altKey && e.key.toLowerCase() === "c") {
        e.preventDefault();
        this.triggerCommandMode();
        return;
      }

      // Escape closes palette, artifact, or diff preview
      if (e.key === "Escape") {
        // Esc while dictating discards the take (CANCEL on the live stream).
        if (this.isRecording) {
          spaceDown = false;
          this.cancelRecording();
        }
        this.closePalette();
        this.closeArtifact();
        this.discardCommandEdit();
        return;
      }

      // Spacebar hold-to-talk if not in an input
      if (e.code === "Space" && !spaceDown && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "TEXTAREA") {
        spaceDown = true;
        this.startRecording();
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space" && spaceDown) {
        spaceDown = false;
        this.stopRecording();
      }
    });

    // Command Palette backdrop close & item clicks
    this.paletteOverlay?.addEventListener("click", (e) => {
      if (e.target === this.paletteOverlay) this.closePalette();
    });

    document.querySelectorAll(".palette-item").forEach((item) => {
      item.addEventListener("click", () => {
        const action = item.getAttribute("data-action");
        const val = item.getAttribute("data-value");
        this.handlePaletteAction(action, val);
      });
    });

    // --- Wire Notetaker Events ---
    this.btnNotetakerRecord?.addEventListener("click", () => this.toggleNotetakerRecord());
    this.btnNotetakerPaste?.addEventListener("click", () => this.pasteTranscriptPrompt());
    this.btnNotetakerNewNote?.addEventListener("click", () => this.createNewBlankNote());
    this.btnNoteCopyMd?.addEventListener("click", () => this.copyNoteMarkdown());
    this.btnNoteDelete?.addEventListener("click", () => this.deleteCurrentNote());
    this.btnAddActionItem?.addEventListener("click", () => this.promptAddActionItem());
    this.notetakerSearchInput?.addEventListener("input", (e) => this.filterNotesList(e.target.value));

    // --- Wire Insights Events ---
    this.btnRefreshStats?.addEventListener("click", () => this.loadInsightsView());

    // --- Wire Dictionary Events ---
    this.btnDictViewAddWord?.addEventListener("click", () => {
      if (this.dictAddDrawer) this.dictAddDrawer.style.display = "flex";
      this.dictInputSpoken?.focus();
    });
    this.btnCloseDictDrawer?.addEventListener("click", () => {
      if (this.dictAddDrawer) this.dictAddDrawer.style.display = "none";
    });
    this.btnSaveWordPair?.addEventListener("click", () => this.saveDictionaryWordPair());
    this.dictSearchInput?.addEventListener("input", (e) => this.filterDictionaryTable(e.target.value));
    document.querySelectorAll(".dict-filter-chips .filter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll(".dict-filter-chips .filter-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        this.filterDictionaryTable(this.dictSearchInput?.value || "", chip.getAttribute("data-filter"));
      });
    });

    // --- Wire Snippets Events ---
    this.btnOpenNewSnippet?.addEventListener("click", () => {
      if (this.snippetDrawer) this.snippetDrawer.style.display = "block";
      this.snippetCueInput?.focus();
    });
    this.btnCloseSnippetDrawer?.addEventListener("click", () => {
      if (this.snippetDrawer) this.snippetDrawer.style.display = "none";
    });
    this.btnCancelSnippet?.addEventListener("click", () => {
      if (this.snippetDrawer) this.snippetDrawer.style.display = "none";
    });
    this.btnSaveSnippet?.addEventListener("click", () => this.saveSnippetEntry());

    // --- Wire Style Events ---
    this.tonesSelectionGrid?.querySelectorAll(".tone-card").forEach((card) => {
      card.addEventListener("click", () => {
        const tone = card.getAttribute("data-tone");
        this.selectStyleTone(tone);
      });
    });
    this.btnSaveStyleSettings?.addEventListener("click", () => this.saveStyleSettings());
    this.selectFillerAggressiveness?.addEventListener("change", () => this.saveStyleSettings());
    this.checkPreserveJargon?.addEventListener("change", () => this.saveStyleSettings());
    this.checkAutoPunctuate?.addEventListener("change", () => this.saveStyleSettings());
    this.appRoutingTableBody?.querySelectorAll(".table-select").forEach((sel) => {
      sel.addEventListener("change", () => this.saveStyleSettings());
    });

    // --- Wire Transforms Events ---
    this.transformPresetsBar?.querySelectorAll(".preset-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        this.transformPresetsBar.querySelectorAll(".preset-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        this.activeTransform = pill.getAttribute("data-transform") || "concise";
      });
    });
    this.btnExecuteTransform?.addEventListener("click", () => this.executeTextTransform());
    this.btnCopyTransformResult?.addEventListener("click", () => this.copyTransformResult());
    this.btnApplyTransformToDictation?.addEventListener("click", () => this.applyTransformToDictation());
    this.btnTransformVoiceInput?.addEventListener("click", () => this.dictateIntoTransformInput());
    this.btnTransformClear?.addEventListener("click", () => {
      if (this.transformSourceInput) this.transformSourceInput.value = "";
      if (this.transformSourceWords) this.transformSourceWords.innerText = "0 words";
      if (this.transformResultBox) this.transformResultBox.innerHTML = `<span class="result-placeholder">Transformed output will appear here with instant turnaround...</span>`;
      if (this.transformResultWords) this.transformResultWords.innerText = "0 words";
      if (this.transformReductionBadge) this.transformReductionBadge.innerText = "0% reduction";
    });
    this.transformSourceInput?.addEventListener("input", () => {
      const words = (this.transformSourceInput.value.trim().match(/\S+/g) || []).length;
      if (this.transformSourceWords) this.transformSourceWords.innerText = `${words} words`;
    });

    // --- Wire Scratchpad Events ---
    this.btnScratchpadRecord?.addEventListener("click", () => this.toggleScratchpadDictation());
    this.btnScratchpadCopy?.addEventListener("click", () => this.copyScratchpad());
    this.btnScratchpadExport?.addEventListener("click", () => this.exportScratchpadMarkdown());
    this.btnScratchpadClear?.addEventListener("click", () => this.clearScratchpad());
    this.scratchpadTextarea?.addEventListener("input", () => this.handleScratchpadInput());
  }

  // ==========================================
  // STREAMING DICTATION & TOKEN FADE-IN
  // ==========================================

  toggleRecording() {
    if (this.isRecording) {
      this.stopRecording();
    } else {
      this.startRecording();
    }
  }

  startRecording() {
    if (this.isRecording) return;
    // P1-5 barge-in: starting capture MUST stop TTS playback first.
    // Uses the shared helper when loaded, with an inline fallback.
    try {
      const helper = (typeof window !== "undefined" && window.KelvraBargeIn) || null;
      const playing = !!(this.talkbackAudioPlayer && !this.talkbackAudioPlayer.paused && !this.talkbackAudioPlayer.ended);
      const action = helper
        ? helper.micStartPlaybackAction({ isPlaying: playing })
        : (playing ? "stop" : "none");
      if (action === "stop" || playing) this.stopTalkbackPlayback();
      // Best-effort server-side cancel for in-flight synthesis renders.
      if (typeof fetch !== "undefined") {
        fetch("/api/tts/stop", { method: "POST" }).catch(() => {});
      }
    } catch (e) {
      try { this.stopTalkbackPlayback(); } catch (_) {}
    }
    this.isRecording = true;
    this.isPaused = false;
    this.recordingGen = (this.recordingGen || 0) + 1;
    const gen = this.recordingGen;
    // Where the final text goes is decided when recording starts (notetaker,
    // scratchpad and transforms clear their flags before calling stop).
    this.dictationTarget = this.currentDictationTarget();
    const helper = (typeof window !== "undefined" && window.KelvraPartials) || null;
    this.partialsState = helper ? helper.emptyState() : { text: "", seq: 0, isFinal: false };

    this.composerMicBtn.classList.add("recording");
    this.composerMicBtn.classList.remove("is-paused");
    this.composerPill.classList.add("recording");
    if (this.composerPauseBtn) {
      this.composerPauseBtn.style.display = "inline-flex";
      this.composerPauseBtn.classList.remove("active-paused");
      this.composerPauseBtn.title = "Pause Recording";
      this.composerPauseBtn.innerHTML = `
        <svg class="pause-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="6" y="4" width="4" height="16"/>
          <rect x="14" y="4" width="4" height="16"/>
        </svg>
      `;
    }

    this.liveStreamingTurn.style.display = "flex";
    this.liveTranscriptText.innerHTML = `<span class="listening-live-hint" style="color: var(--text-tertiary); font-style: italic; display: inline-flex; align-items: center; gap: 6px;"><span class="status-dot" style="color: var(--color-success-dot);">●</span> Listening</span>`;
    this.liveReplacementsContainer.innerHTML = "";
    this.liveStreamMeta.innerText = `Recording · Tone: ${this.activeTone}`;

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      const audioConstraints = (this.selectedAudioDeviceId && this.selectedAudioDeviceId !== "default")
        ? { audio: { deviceId: { exact: this.selectedAudioDeviceId } } }
        : { audio: true };

      navigator.mediaDevices.getUserMedia(audioConstraints)
        .then(async (stream) => {
          if (gen !== this.recordingGen || !this.isRecording) {
            // Released (or cancelled) before the microphone opened.
            stream.getTracks().forEach((track) => track.stop());
            return;
          }
          this.mediaStream = stream;
          this.audioChunks = [];
          // The recorder is the fallback: its blob is uploaded only if the
          // live stream is unavailable or drops before the final arrives.
          this.startBlobRecorder(stream);
          try {
            await this.startLiveStream(stream, gen);
          } catch (e) {
            console.debug("Live streaming unavailable, transcribing after stop:", e);
            if (gen === this.recordingGen && this.isRecording) this.startPulseAnalyser(stream, null, null);
          }
        })
        .catch((err) => {
          console.debug("Microphone stream note:", err);
          this.liveTranscriptText.innerHTML = `<span style="color: var(--accent-coral); display: inline-flex; align-items: center; gap: 6px;"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>Microphone access error. Please ensure microphone permissions are granted.</span>`;
        });
    }
  }

  currentDictationTarget() {
    if (this.isNotetakerRecording && this.activeNote) return "notetaker";
    if (this.scratchpadRecording && this.scratchpadTextarea) return "scratchpad";
    if (this.activeView === "transforms" && this.transformSourceInput) return "transforms";
    return "thread";
  }

  startBlobRecorder(stream) {
    try {
      let mimeType = "";
      if (typeof MediaRecorder !== "undefined") {
        if (MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) {
          mimeType = "audio/webm;codecs=opus";
        } else if (MediaRecorder.isTypeSupported("audio/webm")) {
          mimeType = "audio/webm";
        } else if (MediaRecorder.isTypeSupported("audio/ogg;codecs=opus")) {
          mimeType = "audio/ogg;codecs=opus";
        }
        const options = mimeType ? { mimeType } : {};
        this.mediaRecorder = new MediaRecorder(stream, options);
        this.mediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) {
            this.audioChunks.push(e.data);
          }
        };
        this.mediaRecorder.start(100);
      }
    } catch (recErr) {
      console.warn("MediaRecorder init error:", recErr);
    }
  }

  startPulseAnalyser(stream, ctx, source) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!ctx) {
        if (!AudioCtx) return;
        ctx = new AudioCtx();
        source = ctx.createMediaStreamSource(stream);
        this.audioContext = ctx;
      }
      this.audioAnalyser = ctx.createAnalyser();
      this.audioAnalyser.fftSize = 64;
      source.connect(this.audioAnalyser);
      const dataArray = new Uint8Array(this.audioAnalyser.frequencyBinCount);
      const updatePulse = () => {
        if (!this.isRecording || this.isPaused) return;
        this.audioAnalyser.getByteFrequencyData(dataArray);
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
        const avg = sum / dataArray.length;
        const intensity = Math.min(2.2, Math.max(0.7, avg / 24));
        this.composerMicBtn?.style.setProperty("--audio-intensity", intensity.toFixed(2));
        this.pulseAnimFrame = requestAnimationFrame(updatePulse);
      };
      this.pulseAnimFrame = requestAnimationFrame(updatePulse);
    } catch (e) {
      console.debug("Audio analyzer note:", e);
    }
  }

  // Live dictation: 16 kHz mono PCM16 frames (~100 ms) over /ws/transcribe.
  // The server answers PARTIAL_TRANSCRIPT (confirmed + tentative) while
  // speaking and one FINAL_TRANSCRIPT after FINISH.
  streamSocketUrl() {
    const base = (typeof window !== "undefined" && window.KELVRA_BASE) || window.location.origin;
    const u = new URL("/ws/transcribe", base);
    u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
    return u.toString();
  }

  async startLiveStream(stream, gen) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (typeof WebSocket === "undefined" || !AudioCtx || typeof AudioWorkletNode === "undefined") {
      throw new Error("Live streaming is not supported in this view");
    }
    const ws = new WebSocket(this.streamSocketUrl());
    ws.binaryType = "arraybuffer";
    const live = {
      ws, ctx: null, node: null, session: null,
      finalHandled: false, finishing: false, cancelled: false,
      lastError: "", onFlushed: null, finalTimer: null,
    };
    ws.onmessage = (ev) => this.handleStreamFrame(live, ev.data);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("WebSocket connect timeout")), 3000);
      ws.onopen = () => { clearTimeout(timer); resolve(); };
      ws.onerror = () => { clearTimeout(timer); reject(new Error("WebSocket unavailable")); };
    }).catch((e) => {
      try { ws.close(); } catch (_) {}
      throw e;
    });

    let ctx = null;
    let source = null;
    try {
      // Let the browser resample when it can; the worklet handles any rate.
      ctx = new AudioCtx({ sampleRate: 16000 });
      source = ctx.createMediaStreamSource(stream);
    } catch (e) {
      this.closeAudioContext(ctx);
      ctx = new AudioCtx();
      source = ctx.createMediaStreamSource(stream);
    }
    live.ctx = ctx;
    try {
      if (ctx.state === "suspended") { try { await ctx.resume(); } catch (_) {} }
      await ctx.audioWorklet.addModule("./js/pcm_worklet.js?v=2.18.0");
      const node = new AudioWorkletNode(ctx, "kelvra-pcm-16k", {
        processorOptions: { targetRate: 16000, frameSamples: 1600 },
      });
      const sink = ctx.createGain();
      sink.gain.value = 0;
      source.connect(node);
      node.connect(sink);
      sink.connect(ctx.destination);
      node.port.onmessage = (e) => {
        const d = e.data;
        if (d instanceof ArrayBuffer) {
          if (!this.isPaused && live.ws.readyState === WebSocket.OPEN) live.ws.send(d);
        } else if (d && d.type === "flushed" && live.onFlushed) {
          const cb = live.onFlushed;
          live.onFlushed = null;
          cb();
        }
      };
      live.node = node;
    } catch (e) {
      this.teardownLive(live);
      throw e;
    }
    if (gen !== this.recordingGen || !this.isRecording) {
      // Stopped while connecting: the blob recorder already covers this take.
      this.teardownLive(live);
      return;
    }
    ws.onerror = null;
    ws.onclose = () => this.handleStreamClosed(live);
    this.live = live;
    this.audioContext = ctx;
    this.startPulseAnalyser(stream, ctx, source);
  }

  teardownLive(live) {
    if (!live) return;
    if (live.finalTimer) { clearTimeout(live.finalTimer); live.finalTimer = null; }
    live.onFlushed = null;
    if (live.node) {
      try { live.node.port.onmessage = null; live.node.disconnect(); } catch (_) {}
      live.node = null;
    }
    if (live.ctx) {
      if (this.audioContext === live.ctx) this.audioContext = null;
      this.closeAudioContext(live.ctx);
      live.ctx = null;
    }
    try {
      live.ws.onclose = null;
      if (live.ws.readyState === WebSocket.OPEN || live.ws.readyState === WebSocket.CONNECTING) live.ws.close();
    } catch (_) {}
    if (this.live === live) this.live = null;
  }

  streamErrorText(msg) {
    const detail = typeof msg.detail === "string" ? msg.detail : "";
    switch (msg.error) {
      case "local_only":
        return "Local-only mode is on: the selected cloud engine is blocked.";
      case "engine_unavailable":
        return detail ? detail.split(/[:.]/)[0] : "No speech engine available.";
      case "engine_busy":
        return "Speech engine is busy with another session.";
      case "decode_failed":
        return detail ? `Transcription error: ${detail.slice(0, 100)}` : "Transcription error.";
      default:
        return "Live transcription error.";
    }
  }

  showStreamNotice(text) {
    if (this.liveStreamMeta) this.liveStreamMeta.textContent = text;
  }

  handleStreamFrame(live, raw) {
    if (typeof raw !== "string") return;
    let msg = null;
    try { msg = JSON.parse(raw); } catch (e) { return; }
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "STREAM_READY":
        live.session = msg.session || null;
        return;
      case "ERROR":
        live.lastError = this.streamErrorText(msg);
        this.showStreamNotice(live.lastError);
        return;
      case "PARTIAL_TRANSCRIPT": {
        if (live.finalHandled || live.cancelled || msg.ack || !msg.text) return;
        if (live.session && msg.session && msg.session !== live.session) return;
        const helper = (typeof window !== "undefined" && window.KelvraPartials) || null;
        const ev = { type: "partial", text: msg.text, confirmed: msg.confirmed, tentative: msg.tentative, seq: msg.seq };
        const next = helper
          ? helper.applyStreamEvent(this.partialsState, ev)
          : { text: msg.text, confirmed: msg.confirmed, tentative: msg.tentative, seq: msg.seq, isFinal: false };
        if (next === this.partialsState) return; // stale or duplicate seq
        this.partialsState = next;
        if (this.liveTranscriptText) this.renderPartialTranscript(next);
        if (this.isRecording && !this.isPaused && !live.lastError) {
          this.showStreamNotice(`Live · Tone: ${this.activeTone}`);
        }
        return;
      }
      case "FINAL_TRANSCRIPT": {
        if (live.finalHandled || live.cancelled) return;
        live.finalHandled = true;
        this.teardownLive(live);
        this.deliverFinalTranscript(msg.payload || {}, live.target, live.lastError);
        return;
      }
      case "CANCELLED":
        this.teardownLive(live);
        return;
      default:
        return;
    }
  }

  handleStreamClosed(live) {
    if (live.finalHandled || live.cancelled) return;
    if (live.finishing) {
      // Socket dropped before the final: transcribe the recorded take instead.
      live.finalHandled = true;
      this.teardownLive(live);
      this.uploadRecordedBlob(live.target);
      return;
    }
    if (this.live === live) {
      this.teardownLive(live);
      this.showStreamNotice("Live stream lost; transcribing after stop");
    }
  }

  // ST-1: render confirmed (primary) + tentative (secondary) with textContent
  // only (no innerHTML). Falls back to a single textContent for legacy events.
  renderPartialTranscript(next) {
    if (typeof next.confirmed !== "string" && typeof next.tentative !== "string") {
      this.liveTranscriptText.textContent = next.text || "";
      return;
    }
    const nodes = [];
    const confirmed = next.confirmed || "";
    const tentative = next.tentative || "";
    if (confirmed) {
      const s = document.createElement("span");
      s.className = "live-token confirmed";
      s.textContent = confirmed;
      nodes.push(s);
    }
    if (tentative) {
      const s = document.createElement("span");
      s.className = "live-token tentative";
      s.textContent = (confirmed ? " " : "") + tentative;
      nodes.push(s);
    }
    this.liveTranscriptText.replaceChildren(...nodes);
  }

  togglePause() {
    if (!this.isRecording) return;
    this.isPaused = !this.isPaused;

    if (this.isPaused) {
      this.composerMicBtn.classList.add("is-paused");
      this.composerPauseBtn?.classList.add("active-paused");
      if (this.composerPauseBtn) {
        this.composerPauseBtn.title = "Resume Recording";
        this.composerPauseBtn.innerHTML = `
          <svg class="play-icon" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
            <polygon points="5 3 19 12 5 21 5 3"/>
          </svg>
        `;
      }
      this.liveStreamMeta.innerText = "Paused";
    } else {
      this.composerMicBtn.classList.remove("is-paused");
      this.composerPauseBtn?.classList.remove("active-paused");
      if (this.composerPauseBtn) {
        this.composerPauseBtn.title = "Pause Recording";
        this.composerPauseBtn.innerHTML = `
          <svg class="pause-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="6" y="4" width="4" height="16"/>
            <rect x="14" y="4" width="4" height="16"/>
          </svg>
        `;
      }
      this.liveStreamMeta.innerText = `Recording · Tone: ${this.activeTone}`;

      // Resume pulse loop
      if (this.audioAnalyser) {
        const dataArray = new Uint8Array(this.audioAnalyser.frequencyBinCount);
        const updatePulse = () => {
          if (!this.isRecording || this.isPaused) return;
          this.audioAnalyser.getByteFrequencyData(dataArray);
          let sum = 0;
          for (let i = 0; i < dataArray.length; i++) sum += dataArray[i];
          const avg = sum / dataArray.length;
          const intensity = Math.min(2.2, Math.max(0.7, avg / 24));
          this.composerMicBtn?.style.setProperty("--audio-intensity", intensity.toFixed(2));
          this.pulseAnimFrame = requestAnimationFrame(updatePulse);
        };
        this.pulseAnimFrame = requestAnimationFrame(updatePulse);
      }
    }
  }

  resetRecordingUi() {
    if (this.pulseAnimFrame) {
      cancelAnimationFrame(this.pulseAnimFrame);
      this.pulseAnimFrame = null;
    }
    this.composerMicBtn.classList.remove("recording", "is-paused");
    this.composerMicBtn.style.removeProperty("--audio-intensity");
    this.composerPill.classList.remove("recording");
    if (this.composerPauseBtn) {
      this.composerPauseBtn.style.display = "none";
      this.composerPauseBtn.classList.remove("active-paused");
    }
  }

  // Stop the microphone, the recorder (without uploading) and the audio graph.
  stopMediaCapture() {
    if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
      this.mediaRecorder.onstop = null;
      try { this.mediaRecorder.stop(); } catch (_) {}
    }
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }
    if (this.audioContext) {
      this.closeAudioContext(this.audioContext);
      this.audioContext = null;
    }
  }

  closeAudioContext(ctx) {
    if (!ctx || ctx.state === "closed") return;
    try {
      const p = ctx.close();
      if (p && typeof p.catch === "function") p.catch(() => {});
    } catch (_) {}
  }

  showTranscribingHint() {
    this.liveTranscriptText.innerHTML = `<span style="color: var(--accent-coral); font-family: var(--font-mono); font-size: 12px; display: inline-flex; align-items: center; gap: 6px;"><span class="status-dot" style="color: var(--accent-coral);">●</span> Transcribing</span>`;
  }

  stopRecording() {
    if (!this.isRecording) return;
    this.isRecording = false;
    this.isPaused = false;
    this.resetRecordingUi();
    const target = this.dictationTarget || "thread";
    const live = this.live;
    this.liveStreamMeta.innerText = (live && live.lastError) ? live.lastError : "Transcribing";

    if (live && live.ws.readyState === WebSocket.OPEN) {
      live.finishing = true;
      live.target = target;
      if (!this.partialsState || !this.partialsState.text) this.showTranscribingHint();
      const sendFinish = () => {
        if (live.finalHandled) return;
        this.stopMediaCapture();
        try {
          live.ws.send(JSON.stringify({ action: "FINISH", tone: this.activeTone, apply_dictionary: true }));
        } catch (e) {
          this.handleStreamClosed(live);
          return;
        }
        live.finalTimer = setTimeout(() => {
          if (live.finalHandled) return;
          live.finalHandled = true;
          this.teardownLive(live);
          this.uploadRecordedBlob(target);
        }, 20000);
      };
      if (!live.node) {
        sendFinish();
        return;
      }
      // Flush the partly filled PCM frame first so the tail of speech is sent.
      live.onFlushed = sendFinish;
      try {
        live.node.port.postMessage({ type: "flush" });
      } catch (e) {
        live.onFlushed = null;
        sendFinish();
        return;
      }
      setTimeout(() => {
        if (live.onFlushed) {
          live.onFlushed = null;
          sendFinish();
        }
      }, 400);
      return;
    }

    // No live stream: upload the recorded take after stop.
    this.showTranscribingHint();
    this.uploadRecordedBlob(target);
  }

  // Esc while recording: discard the take (no final, no history).
  cancelRecording() {
    if (!this.isRecording) return;
    this.isRecording = false;
    this.isPaused = false;
    this.recordingGen = (this.recordingGen || 0) + 1;
    this.resetRecordingUi();
    const live = this.live;
    if (live) {
      live.cancelled = true;
      live.finalHandled = true;
      try {
        if (live.ws.readyState === WebSocket.OPEN) live.ws.send(JSON.stringify({ action: "CANCEL" }));
      } catch (_) {}
      this.teardownLive(live);
    }
    this.stopMediaCapture();
    this.audioChunks = [];
    this.liveStreamingTurn.style.display = "none";
    if (this.isNotetakerRecording) this.toggleNotetakerRecord();
    if (this.scratchpadRecording) this.toggleScratchpadDictation();
  }

  // Fallback path: one blob upload to /api/transcribe after the recorder stops.
  uploadRecordedBlob(target) {
    const run = async () => {
      this.stopMediaCapture();
      let data = null;
      let failure = "";
      try {
        if (!this.audioChunks || this.audioChunks.length === 0) {
          if (!this.isRecording) this.liveStreamingTurn.style.display = "none";
          return;
        }
        const mime = (this.mediaRecorder && this.mediaRecorder.mimeType) || "audio/webm";
        const audioBlob = new Blob(this.audioChunks, { type: mime });
        this.audioChunks = [];
        if (audioBlob.size < 400) {
          // Empty or tap-only audio (< 0.1s)
          if (!this.isRecording) this.liveStreamingTurn.style.display = "none";
          return;
        }
        const formData = new FormData();
        const ext = mime.includes("ogg") ? "ogg" : "webm";
        formData.append("file", audioBlob, `speech.${ext}`);
        formData.append("tone", this.activeTone);
        formData.append("apply_dictionary", "true");
        const res = await fetch("/api/transcribe", { method: "POST", body: formData });
        if (!res.ok) {
          console.error("Transcribe request failed:", res.status);
          failure = "Transcription failed";
        } else {
          data = await res.json();
        }
      } catch (err) {
        console.error("Transcription error:", err);
        failure = "Transcription failed";
      }
      await this.deliverFinalTranscript(data || {}, target, failure);
    };
    const rec = this.mediaRecorder;
    if (rec && rec.state !== "inactive") {
      rec.onstop = () => { run(); };
      try {
        rec.stop();
      } catch (e) {
        run();
      }
    } else {
      run();
    }
  }

  // Route one final transcript exactly once (live FINAL_TRANSCRIPT or blob upload).
  async deliverFinalTranscript(data, target, errorText) {
    let delivered = false;
    try {
      if (data && data.success && data.transcript && data.transcript.trim()) {
        let text = data.transcript.trim();

        // Expand custom voice snippets/macros if cue is present
        if (this.snippetsData) {
          for (const [cue, template] of Object.entries(this.snippetsData)) {
            const cueClean = cue.toLowerCase().trim();
            if (text.toLowerCase().includes(cueClean)) {
              text = text.replace(new RegExp(cueClean.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi'), template);
            }
          }
        }

        delivered = true;
        if (target === "notetaker" && this.activeNote) {
          this.activeNote.transcript = (this.activeNote.transcript ? this.activeNote.transcript + " " : "") + text;
          if (this.noteTranscriptBody) this.noteTranscriptBody.innerText = this.activeNote.transcript;
          await this.synthesizeNoteFromTranscript(this.activeNote.transcript);
        } else if (target === "scratchpad" && this.scratchpadTextarea) {
          const cur = this.scratchpadTextarea.value;
          this.scratchpadTextarea.value = cur ? cur + (cur.endsWith("\n") ? "" : " ") + text : text;
          this.handleScratchpadInput();
        } else if (target === "transforms" && this.transformSourceInput) {
          const cur = this.transformSourceInput.value;
          this.transformSourceInput.value = cur ? cur + " " + text : text;
          const words = (this.transformSourceInput.value.trim().match(/\S+/g) || []).length;
          if (this.transformSourceWords) this.transformSourceWords.innerText = `${words} words`;
        } else {
          const latency = data.latency_ms || (data.timings && data.timings.total_ms) || null;
          this.commitTranscriptTurn(
            text,
            data.replacements || [],
            data.engine || "Windows Local (base.en)",
            latency
          );
          if (this.swarmArmed) {
            this.dispatchToSwarm(text);
          }
        }
      }
    } catch (err) {
      console.error("Transcript routing error:", err);
    }
    if (this.isRecording) return; // a new take already owns the live turn
    if (delivered) {
      this.liveStreamingTurn.style.display = "none";
      return;
    }
    const notice = errorText || (data && data.error) || "";
    if (notice) {
      // Keep the turn visible with a short reason; the next take replaces it.
      this.liveTranscriptText.textContent = notice;
      this.liveStreamMeta.textContent = "Not transcribed";
    } else {
      this.liveStreamingTurn.style.display = "none";
    }
  }

  commitTranscriptTurn(text, replacements = [], engine = "Windows Local (base.en)", latencyMs = null) {
    const turn = document.createElement("div");
    turn.className = "dictation-turn";
    const words = text.split(/\s+/).filter(Boolean);
    const wordCount = words.length;
    const latencyStr = latencyMs ? ` · ${Math.round(latencyMs)}ms` : "";

    let chipsHtml = "";
    if (replacements && replacements.length > 0) {
      chipsHtml = `<div class="replacements-applied-chips" style="margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px;">` +
        replacements.map(r => `<span class="dict-chip" style="font-size: 11px; padding: 2px 6px; border-radius: 4px; background: rgba(52,211,153,0.1); border: 1px solid rgba(52,211,153,0.3); color: #34D399; font-family: var(--font-mono); display: inline-flex; align-items: center; gap: 4px;"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>${this.escapeHtml(r.from)} → ${this.escapeHtml(r.to)}</span>`).join("") +
        `</div>`;
    }

    turn.innerHTML = `
      <div class="turn-header" style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
        <span class="app-source-icon" title="Dictation"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg></span>
        <span class="turn-author" style="font-weight: 500; color: var(--text-primary);">Dictation Entry</span>
        <span class="turn-meta" style="font-size: 12px; color: var(--text-tertiary);">just now · ${wordCount} words · ${this.activeTone} · <span style="color: var(--color-success); font-family: var(--font-mono); font-size: 11px;">${this.escapeHtml(engine)}</span>${latencyStr}</span>
      </div>
      <div class="turn-body">
        <p style="font-size: 15px; line-height: 1.6; color: var(--text-primary); white-space: pre-wrap; word-break: break-word;">${this.escapeHtml(text)}</p>
        ${chipsHtml}
      </div>
    `;
    this.conversationThread.appendChild(turn);
    this.makeTurnEditable(turn, text);
    turn.scrollIntoView({ behavior: "smooth" });

    // Update stats if element exists
    if (this.statWordCount) {
      const current = parseInt(this.statWordCount.innerText.replace(/,/g, "")) || 10050;
      this.statWordCount.innerText = (current + wordCount).toLocaleString() + " words";
    }
  }

  // Double-click a dictation turn to correct it. The before/after text is sent
  // to /api/dictionary/auto-add so the learning engine can observe the edit.
  // (Limitation: push-to-talk insertions into other apps cannot be observed
  // this way — only edits made inside this HUD feed learning.)
  makeTurnEditable(turn, originalText) {
    const p = turn.querySelector(".turn-body p");
    if (!p) return;
    p.dataset.original = originalText;
    p.title = "Double-click to correct";
    p.addEventListener("dblclick", () => {
      if (p.getAttribute("contenteditable") === "true") return;
      p.setAttribute("contenteditable", "true");
      p.classList.add("turn-editing");
      p.focus();
    });
    const commit = async () => {
      if (p.getAttribute("contenteditable") !== "true") return;
      p.setAttribute("contenteditable", "false");
      p.classList.remove("turn-editing");
      const before = p.dataset.original || "";
      const after = p.innerText.trim();
      if (!after || after === before) return;
      p.dataset.original = after;
      try {
        await fetch("/api/dictionary/auto-add", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ original_inserted: before, current_field_text: after }),
        });
      } catch (e) {
        console.warn("auto-add from HUD edit failed:", e);
      }
    };
    p.addEventListener("blur", commit);
    p.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        p.blur();
      } else if (ev.key === "Escape") {
        p.innerText = p.dataset.original || "";
        p.setAttribute("contenteditable", "false");
        p.classList.remove("turn-editing");
      }
    });
  }

  copyLatestTranscript() {
    const turns = this.conversationThread.querySelectorAll(".dictation-turn p");
    if (turns.length > 0) {
      const last = turns[turns.length - 1].innerText;
      navigator.clipboard.writeText(last);
      alert("Latest transcript copied to clipboard!");
    }
  }

  dispatchLatestToSwarm() {
    const turns = this.conversationThread.querySelectorAll(".dictation-turn p");
    if (turns.length > 0) {
      const last = turns[turns.length - 1].innerText;
      this.dispatchToSwarm(last);
    }
  }

  async dispatchToSwarm(text) {
    try {
      const formData = new FormData();
      formData.append("prompt", text);
      formData.append("preset", "swarm");
      formData.append("cli_preference", "auto");

      await fetch("http://127.0.0.1:8099/api/workflow/dispatch", {
        method: "POST",
        body: formData
      });
      console.log("Dispatched to Swarm:", text);
    } catch (e) {
      console.warn("Direct Swarm dispatch fallback notice:", e);
    }
  }

  // ==========================================
  // COMMAND MODE (VOICE-DRIVEN EDITING)
  // ==========================================

  async triggerCommandMode() {
    let targetText = "";
    let targetEl = null;

    const selection = window.getSelection();
    if (selection && selection.toString().trim()) {
      targetText = selection.toString().trim();
      targetEl = selection.anchorNode.parentElement;
    } else {
      const turns = this.conversationThread.querySelectorAll(".dictation-turn p");
      if (turns.length > 0) {
        targetEl = turns[turns.length - 1];
        targetText = targetEl.innerText.trim();
      }
    }

    if (!targetText) {
      alert("Please select text or dictate an entry to use Command Mode.");
      return;
    }

    const instruction = prompt(
      `Command Mode\nTarget: "${targetText.slice(0, 40)}..."\n\nEnter voice/edit instruction:\n(e.g. 'make this concise', 'format as bullet points', 'fix grammar', 'formal tone')`,
      "make this more concise"
    );

    if (!instruction || !instruction.trim()) return;

    try {
      const res = await fetch("/api/command/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          selected_text: targetText,
          instruction: instruction.trim()
        })
      });
      const data = await res.json();
      if (data.success) {
        this.pendingCommandReplacement = data.replacement;
        this.pendingCommandTargetEl = targetEl;
        this.commandDiffBody.innerHTML = data.diff_html;
        this.commandDiffContainer.style.display = "flex";
      } else {
        alert("Command edit error: " + (data.error || "Unknown"));
      }
    } catch (e) {
      alert("Command Mode request failed: " + e);
    }
  }

  acceptCommandEdit() {
    if (this.pendingCommandTargetEl && this.pendingCommandReplacement) {
      this.pendingCommandTargetEl.innerText = this.pendingCommandReplacement;
      // Post-paste auto add watcher simulation
      fetch("/api/dictionary/auto-add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          original_inserted: this.pendingCommandTargetEl.innerText,
          current_field_text: this.pendingCommandReplacement
        })
      }).catch(() => {});
    }
    this.discardCommandEdit();
  }

  discardCommandEdit() {
    this.commandDiffContainer.style.display = "none";
    this.pendingCommandReplacement = "";
    this.pendingCommandTargetEl = null;
  }

  // ==========================================
  // UNIVERSAL RIGHT-PANEL (PERSONAL DICTIONARY)
  // ==========================================

  async loadInitialData() {
    this.updateWakeIndicator();
    this.loadWakeWordStatus();
    this.updateVadIndicator();
    this.loadVadStatus();
    this.loadServerAudioSelection();
    try {
      const res = await fetch("/api/dictionary/entries");
      const data = await res.json();
      this.dictionaryData = (data && data.words && typeof data.words === "object") ? data.words : (data || {});
      this.loadRecentSessions();
      this.loadSuggestions();
    } catch (e) {
      this.dictionaryData = {
        "fast api": "FastAPI",
        "pie test": "pytest",
        "docker compose": "Docker Compose",
        "post gres": "PostgreSQL",
        "type script": "TypeScript",
        "claude code": "Claude Code"
      };
      this.loadRecentSessions();
    }

    // Load active transcription engine info
    try {
      const engRes = await fetch("/api/transcription/engines");
      const engData = await engRes.json();
      if (engData && engData.active_engine_name) {
        this.activeEngineId = engData.preference || engData.active_engine_id || "auto";
        if (this.currentEngineLabel) {
          this.currentEngineLabel.innerText = `Engine: ${engData.active_engine_name}`;
        }
        if (this.transcriptionEngineSelect) {
          this.transcriptionEngineSelect.value = this.activeEngineId;
        }
      }
    } catch (e) {
      console.warn("Could not load transcription engine status:", e);
    }
  }

  async switchEngine(engineId) {
    try {
      this.activeEngineId = engineId;
      const res = await fetch("/api/transcription/engine/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine_id: engineId })
      });
      const data = await res.json();
      if (data.success && this.currentEngineLabel) {
        this.currentEngineLabel.innerText = `Engine: ${data.display_name}`;
      }
    } catch (e) {
      console.warn("Failed to switch engine:", e);
    }
  }

  // ==========================================
  // WAKE WORD (ON-DEVICE, DEFAULT OFF — P1-4)
  // Mic stays local until the wake word fires. Browser voice APIs are
  // never used for wake detection.
  // ==========================================

  updateWakeIndicator() {
    const state = this.wakeWordEnabled ? this.wakeWordState : "idle";
    const label = this.wakeWordLabel || "kelvra";
    let text = "Wake word off";
    let dot = "○";
    if (this.wakeWordEnabled && state === "wake-fired") {
      text = `Wake word heard — mic live`;
      dot = "●";
    } else if (this.wakeWordEnabled) {
      text = `Wake listening · “${label}” (on-device)`;
      dot = "●";
    }
    if (this.wakeBadge) this.wakeBadge.setAttribute("data-wake-state", state);
    if (this.wakeLabel) this.wakeLabel.innerText = text;
    if (this.wakeDot) this.wakeDot.innerText = dot;
    if (this.currentWakeLabel) this.currentWakeLabel.innerText = text;
    if (this.wakeToggleBtn) {
      this.wakeToggleBtn.setAttribute("aria-pressed", this.wakeWordEnabled ? "true" : "false");
      this.wakeToggleBtn.classList.toggle("active", this.wakeWordEnabled);
    }
    if (this.wakeToggleLabel) {
      this.wakeToggleLabel.innerText = this.wakeWordEnabled ? "Wake: on" : "Wake word";
    }
    const settingsToggle = document.getElementById("settingWakeToggle");
    if (settingsToggle && settingsToggle.checked !== this.wakeWordEnabled) {
      settingsToggle.checked = this.wakeWordEnabled;
    }
  }

  async loadWakeWordStatus() {
    try {
      const res = await fetch("/api/wake-word/status");
      if (!res.ok) return;
      const data = await res.json();
      this.wakeWordEnabled = !!data.enabled;
      this.wakeWordState = data.state || "idle";
      if (data.wake_word) this.wakeWordLabel = data.wake_word;
    } catch (e) {
      console.debug("Wake-word status note:", e);
    }
    this.updateWakeIndicator();
  }

  async setWakeWordEnabled(enabled) {
    const prev = this.wakeWordEnabled;
    this.wakeWordEnabled = enabled;
    this.wakeWordState = enabled ? "listening" : "idle";
    this.updateWakeIndicator();
    try {
      const res = await fetch("/api/wake-word/enable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this.wakeWordEnabled = !!data.enabled;
      this.wakeWordState = data.state || (this.wakeWordEnabled ? "listening" : "idle");
      if (data.wake_word) this.wakeWordLabel = data.wake_word;
    } catch (e) {
      console.warn("Wake-word toggle failed:", e);
      this.wakeWordEnabled = prev;
      this.wakeWordState = prev ? "listening" : "idle";
    }
    this.updateWakeIndicator();
  }

  // ==========================================
  // VAD AUTO-ENDPOINTING (ON-DEVICE, DEFAULT ON — P1-6)
  // Utterances auto-end on trailing silence in the native capture path.
  // Manual start/stop stays as explicit fallback. Browser voice APIs are
  // never used for endpointing.
  // ==========================================

  updateVadIndicator() {
    const state = this.vadEnabled ? this.vadState : "idle";
    let text = "VAD manual mode";
    let dot = "○";
    if (this.vadEnabled && state === "endpointed") {
      text = "VAD endpointed — utterance complete";
      dot = "●";
    } else if (this.vadEnabled && state === "speech") {
      text = "VAD listening · speech…";
      dot = "●";
    } else if (this.vadEnabled) {
      text = "VAD auto-end on · listening";
      dot = "●";
    }
    if (this.vadBadge) this.vadBadge.setAttribute("data-vad-state", state);
    if (this.vadLabel) this.vadLabel.innerText = text;
    if (this.vadDot) this.vadDot.innerText = dot;
    if (this.vadToggleBtn) {
      this.vadToggleBtn.setAttribute("aria-pressed", this.vadEnabled ? "true" : "false");
      this.vadToggleBtn.classList.toggle("active", this.vadEnabled);
    }
    if (this.vadToggleLabel) {
      this.vadToggleLabel.innerText = this.vadEnabled ? "VAD: on" : "VAD: off";
    }
    const settingsToggle = document.getElementById("settingVadToggle");
    if (settingsToggle && settingsToggle.checked !== this.vadEnabled) {
      settingsToggle.checked = this.vadEnabled;
    }
  }

  async loadVadStatus() {
    try {
      const res = await fetch("/api/vad/status");
      if (!res.ok) return;
      const data = await res.json();
      this.vadEnabled = !!data.enabled;
      this.vadState = data.state || "idle";
    } catch (e) {
      console.debug("VAD status note:", e);
    }
    this.updateVadIndicator();
  }

  async setVadEnabled(enabled) {
    const prev = this.vadEnabled;
    this.vadEnabled = enabled;
    this.vadState = enabled ? "listening" : "idle";
    this.updateVadIndicator();
    try {
      const res = await fetch("/api/vad/enable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this.vadEnabled = !!data.enabled;
      this.vadState = data.state || (this.vadEnabled ? "listening" : "idle");
    } catch (e) {
      console.warn("VAD toggle failed:", e);
      this.vadEnabled = prev;
      this.vadState = prev ? "listening" : "idle";
    }
    this.updateVadIndicator();
  }

  // ==========================================
  // AUDIO DEVICES (P2-11) — server is source of truth, localStorage is
  // offline cache only. HUD already passed deviceId to getUserMedia; this
  // unifies that picker with POST /api/audio/device/select (no duplicate
  // selection paths). Gain [0.0, 4.0] unity 1.0 + noise-floor helper
  // place the P1-6 VAD gate above room hiss. No server-side AEC exists
  // (documented boundary); output selection persists but playback routing
  // stays on the HUD <audio> element (setSinkId when available).
  // ==========================================

  async loadServerAudioSelection() {
    try {
      const res = await fetch("/api/audio/status");
      if (!res.ok) return;
      const data = await res.json();
      const sel = data.selected_input || data.selected?.input || "default";
      if (sel) {
        this.selectedAudioDeviceId = sel;
        try { localStorage.setItem("echoscribe_audio_device", sel); } catch (e) {}
      }
      if (typeof data.input_gain === "number") this.serverAudioGain = data.input_gain;
      if (data.selected_output) this.selectedAudioOutputId = data.selected_output;
    } catch (e) {
      console.debug("Server audio selection note:", e);
    }
  }

  async selectServerAudioDevice(kind, deviceId) {
    try {
      const res = await fetch("/api/audio/device/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, device_id: deviceId })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      console.warn("Server audio select failed (local cache kept):", e);
      return null;
    }
  }

  async setServerAudioGain(gain, deviceId) {
    try {
      const res = await fetch("/api/audio/device/gain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(deviceId ? { gain, device_id: deviceId } : { gain })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      console.warn("Server audio gain failed:", e);
      return null;
    }
  }

  async openSettingsArtifact() {
    this.currentArtifactType = "settings";
    this.artifactTitle.innerText = "Settings";
    this.artifactBadge.innerText = "";
    this.artifactBadge.style.display = "none";
    if (this.btnArtifactCopy) this.btnArtifactCopy.style.display = "none";
    if (this.artifactViewToggle) this.artifactViewToggle.style.display = "none";
    this.rightPanel.classList.add("open");
    this.mountPanelHeader(true);
    await this.renderSettingsContent();
  }

  openDictionaryArtifact() {
    this.currentArtifactType = "dictionary";
    this.artifactTitle.innerText = "Personal Dictionary";
    this.artifactBadge.innerText = "· DICT";
    this.artifactBadge.style.display = "";
    if (this.btnArtifactCopy) this.btnArtifactCopy.style.display = "";
    if (this.artifactViewToggle) this.artifactViewToggle.style.display = "flex";
    this.rightPanel.classList.add("open");
    this.mountPanelHeader(true);
    this.renderDictionaryContent();
  }

  // The right panel's header lives in the top bar while the panel is open.
  mountPanelHeader(show) {
    // The header stays inside the rounded panel, at its top edge.
    const header = this.rightPanel?.querySelector(".artifact-header");
    if (!header || !show) return;
    if (header.parentElement !== this.rightPanel || this.rightPanel.firstElementChild !== header) {
      this.rightPanel.insertBefore(header, this.rightPanel.firstChild);
    }
  }

  closeArtifact() {
    this.mountPanelHeader(false);
    this.rightPanel.classList.remove("open", "fullscreen");
  }

  setArtifactMode(mode) {
    this.activeArtifactMode = mode;
    this.btnArtifactCorrected?.classList.toggle("active", mode === "corrected");
    this.btnArtifactRaw?.classList.toggle("active", mode === "raw");
    if (this.currentArtifactType === "dictionary") {
      this.renderDictionaryContent();
    }
  }

  showFallbackToast(message) {
    const existing = document.querySelector(".tts-fallback-toast");
    if (existing) existing.remove();

    const toast = document.createElement("div");
    toast.className = "tts-fallback-toast";
    toast.innerHTML = `<span class="dot">●</span> <span>${this.escapeHtml(message)}</span>`;
    document.body.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.5s ease";
      setTimeout(() => toast.remove(), 500);
    }, 4500);
  }

  /**
   * P1-5 barge-in: stop HUD Talkback <audio> playback immediately.
   * Safe no-op when nothing is playing. Revokes the blobs URL so stopped
   * utterances never resume; server-side renders are cancelled via
   * POST /api/tts/stop (see startRecording).
   */
  stopTalkbackPlayback() {
    try {
      const player = this.talkbackAudioPlayer;
      if (!player) return;
      try { player.pause(); } catch (e) {}
      try { player.currentTime = 0; } catch (e) {}
      try { player.removeAttribute("src"); } catch (e) {}
      try { if (typeof player.load === "function") player.load(); } catch (e) {}
    } finally {
      if (this._talkbackObjectUrl) {
        try {
          if (typeof URL !== "undefined" && URL.revokeObjectURL) {
            URL.revokeObjectURL(this._talkbackObjectUrl);
          }
        } catch (e) {}
        this._talkbackObjectUrl = null;
      }
    }
  }

  async playAudioBlob(blob) {
    try {
      // Stop any in-flight utterance before starting the next (no overlap).
      try { this.stopTalkbackPlayback(); } catch (e) {}
      const url = URL.createObjectURL(blob);
      this._talkbackObjectUrl = url;
      this.talkbackAudioPlayer.src = url;
      await this.talkbackAudioPlayer.play();
      this.talkbackAudioPlayer.onended = () => {
        try {
          URL.revokeObjectURL(url);
        } catch (e) {}
        if (this._talkbackObjectUrl === url) this._talkbackObjectUrl = null;
      };
    } catch (e) {
      console.warn("Audio playback error:", e);
    }
  }

  async speakTalkback(text, engineOverride = null, voiceId = null) {
    if (!text || !text.trim()) return;
    try {
      const resp = await fetch("/api/tts/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: text.trim(),
          engine: engineOverride,
          voice_id: voiceId,
        }),
      });

      if (!resp.ok) {
        throw new Error(`TTS HTTP error: ${resp.status}`);
      }

      const engineUsed = resp.headers.get("X-TTS-Engine") || "piper";
      const fallbackTriggered = resp.headers.get("X-TTS-Fallback") === "true";
      const fallbackReason = resp.headers.get("X-TTS-Fallback-Reason");

      if (fallbackTriggered) {
        this.showFallbackToast("Deepgram unavailable — using local Piper");
      }

      const blob = await resp.blob();
      await this.playAudioBlob(blob);
    } catch (err) {
      console.error("Talkback speech synthesis failed:", err);
    }
  }

  async previewVoice(engine, voiceId, btnEl) {
    if (btnEl) {
      btnEl.classList.add("playing");
      btnEl.innerHTML = `<span style="display: inline-flex; align-items: center; gap: 4px;"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>Speaking...</span>`;
    }

    try {
      const resp = await fetch("/api/tts/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: "Hello, this is an audition preview from Kelvra Voice.",
          engine: engine,
          voice_id: voiceId,
        }),
      });

      if (!resp.ok) {
        throw new Error(`Preview error: ${resp.status}`);
      }

      const blob = await resp.blob();
      await this.playAudioBlob(blob);
    } catch (err) {
      console.error("Preview voice failed:", err);
      alert(`Could not preview voice: ${err.message}`);
    } finally {
      if (btnEl) {
        btnEl.classList.remove("playing");
        btnEl.innerHTML = `<span>Preview</span>`;
      }
    }
  }

  async pollPiperDownload(voiceId, itemEl) {
    const pollInterval = setInterval(async () => {
      try {
        const res = await fetch(`/api/tts/piper/download/status?voice_id=${encodeURIComponent(voiceId)}`);
        const data = await res.json();
        const actionContainer = itemEl.querySelector(".tts-voice-actions");
        if (data.status === "ready" || data.downloaded) {
          clearInterval(pollInterval);
          if (actionContainer) {
            actionContainer.innerHTML = `
              <span class="tts-status-badge connected">Ready</span>
              <button type="button" class="tts-btn-preview" data-engine="piper" data-voice="${voiceId}">
                <span>Preview</span>
              </button>
            `;
            const prevBtn = actionContainer.querySelector(".tts-btn-preview");
            prevBtn?.addEventListener("click", () => this.previewVoice("piper", voiceId, prevBtn));
          }
          // Refresh voice dropdowns
          await this.renderSettingsContent();
        } else if (data.status === "error") {
          clearInterval(pollInterval);
          if (actionContainer) {
            actionContainer.innerHTML = `<span class="tts-status-badge fallback" title="${data.error || 'Failed'}">Error</span>`;
          }
        } else {
          const btn = actionContainer.querySelector(".tts-btn-download");
          if (btn) btn.innerText = `Downloading ${data.progress || 0}%...`;
        }
      } catch (e) {
        clearInterval(pollInterval);
      }
    }, 1500);
  }

  async renderSettingsContent() {
    // P2-11: server selection is source of truth (localStorage = offline
    // cache). Refresh from /api/audio/status first so a headset swap on
    // another client shows up here with zero code changes.
    let serverAudio = null;
    try {
      const aRes = await fetch("/api/audio/status");
      if (aRes.ok) {
        serverAudio = await aRes.json();
        const sel = serverAudio.selected_input || serverAudio.selected?.input;
        if (sel) {
          this.selectedAudioDeviceId = sel;
          try { localStorage.setItem("echoscribe_audio_device", sel); } catch (e) {}
        }
        if (serverAudio.selected_output) this.selectedAudioOutputId = serverAudio.selected_output;
      }
    } catch (e) {
      console.debug("Server audio status note:", e);
    }
    const serverGain = (serverAudio && typeof serverAudio.input_gain === "number")
      ? serverAudio.input_gain : 1.0;
    const serverOutput = (serverAudio && (serverAudio.selected_output || serverAudio.selected?.output))
      ? (serverAudio.selected_output || serverAudio.selected.output) : (this.selectedAudioOutputId || "default");
    // Enumerate audio input devices
    let audioDeviceOptions = `<option value="default">Default System Microphone</option>`;
    try {
      if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const audioInputs = devices.filter((d) => d.kind === "audioinput");
        if (audioInputs.length > 0) {
          audioDeviceOptions = audioInputs.map((d, i) => {
            const isSel = d.deviceId === this.selectedAudioDeviceId ? "selected" : "";
            const label = d.label || `Microphone ${i + 1}`;
            return `<option value="${d.deviceId}" ${isSel}>${this.escapeHtml(label)}</option>`;
          }).join("");
        }
      }
    } catch (e) {
      console.debug("Could not enumerate audio devices:", e);
    }

    // Fetch TTS status and voice catalog
    let ttsStatus = { preferred_engine: "piper", effective_engine: "piper", fallback_active: false, piper: { available: true, active_voice: "en_US-lessac-medium" }, deepgram: { available: false, masked_key: "" } };
    let ttsVoices = { preferred_engine: "piper", piper: { active_voice: "en_US-lessac-medium", voices: [] }, deepgram: { active_voice: "aura-asteria-en", voices: [] } };

    let groqStatus = { configured: false, active: false, masked_key: "" };
    let groqUsage = null;
    try {
      const [sRes, vRes, gRes, uRes] = await Promise.all([
        fetch("/api/tts/status"),
        fetch("/api/tts/voices"),
        fetch("/api/transcription/groq/status"),
        fetch("/api/transcription/groq/usage"),
      ]);
      if (sRes.ok) ttsStatus = await sRes.json();
      if (vRes.ok) ttsVoices = await vRes.json();
      if (gRes.ok) groqStatus = await gRes.json();
      if (uRes.ok) groqUsage = await uRes.json();
      this.ttsStatus = ttsStatus;
      this.ttsVoices = ttsVoices;
    } catch (e) {
      console.debug("Could not fetch settings configuration:", e);
    }

    const groqHasKey = groqStatus.configured;
    const groqMaskedKey = groqStatus.masked_key || "";

    const preferredEngine = ttsStatus.preferred_engine || "piper";
    const piperActiveVoice = ttsVoices.piper?.active_voice || "en_US-lessac-medium";
    const deepgramActiveVoice = ttsVoices.deepgram?.active_voice || "aura-asteria-en";
    const dgHasKey = ttsStatus.deepgram?.has_key;
    const dgMaskedKey = ttsStatus.deepgram?.masked_key || "";

    // Build status badge
    let ttsStatusBadge = `<span class="tts-status-badge">● Piper Local (Air-Gapped)</span>`;
    if (preferredEngine === "deepgram") {
      if (dgHasKey) {
        ttsStatusBadge = `<span class="tts-status-badge connected">● Deepgram Connected</span>`;
      } else {
        ttsStatusBadge = `<span class="tts-status-badge fallback">● Fallback to Piper Active</span>`;
      }
    }

    // Build Piper voice options for select
    const piperVoiceOptions = (ttsVoices.piper?.voices || []).map((v) => {
      const isSel = v.id === piperActiveVoice ? "selected" : "";
      const dlBadge = v.downloaded ? "[Local] " : "";
      return `<option value="${v.id}" ${isSel}>${dlBadge}${this.escapeHtml(v.name)}</option>`;
    }).join("");

    // Build Piper voice catalog rows
    const piperCatalogRows = (ttsVoices.piper?.voices || []).map((v) => {
      const isDownloaded = v.downloaded;
      const isCurrentActive = v.id === piperActiveVoice;
      return `
        <div class="tts-voice-item ${isCurrentActive ? 'active' : ''}" data-voice-id="${v.id}">
          <div class="tts-voice-info">
            <span class="tts-voice-name">${this.escapeHtml(v.name)} ${isCurrentActive ? '<span style="color:var(--accent-coral); font-size:10px;">(Active)</span>' : ''}</span>
            <span class="tts-voice-meta">${v.language} · ${v.gender} · ~${v.size_mb} MB</span>
          </div>
          <div class="tts-voice-actions">
            ${isDownloaded 
              ? `<span class="tts-status-badge connected">Ready</span>` 
              : `<button type="button" class="tts-btn-download" data-voice="${v.id}">Download</button>`}
            <button type="button" class="tts-btn-preview" data-engine="piper" data-voice="${v.id}" title="Audition this voice">
              <span>Preview</span>
            </button>
          </div>
        </div>
      `;
    }).join("");

    // Build Deepgram Aura voice options
    const deepgramVoiceOptions = (ttsVoices.deepgram?.voices || []).map((v) => {
      const isSel = v.id === deepgramActiveVoice ? "selected" : "";
      return `<option value="${v.id}" ${isSel}>${this.escapeHtml(v.name)}</option>`;
    }).join("");

    const html = `
      <div class="settings-view-container">
        <!-- Audio Input Device (P2-11: server-persisted; gain + noise floor) -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Microphone Input Device</span>
          </div>
          <p class="settings-card-desc">Select the physical audio input stream used for speech dictation. Saved server-side — a laptop-mic/headset swap needs no code changes.</p>
          <div class="settings-card-control">
            <select class="settings-field-select" id="settingAudioDevice">
              ${audioDeviceOptions}
            </select>
          </div>
          <div class="settings-card-control" style="margin-top:8px;">
            <label style="font-size:11px; color:var(--text-tertiary);" for="settingAudioGain">Input gain (0.0–4.0, unity 1.0): <span id="audioGainVal">${serverGain.toFixed(2)}</span></label>
            <input type="range" id="settingAudioGain" min="0" max="4" step="0.05" value="${serverGain}" style="width:100%;" />
          </div>
          <p class="settings-card-desc">Output device (persisted; playback routing stays on this page's &lt;audio&gt; element — setSinkId when the browser offers it):</p>
          <div class="settings-card-control">
            <select class="settings-field-select" id="settingAudioOutput">
              <option value="default" ${serverOutput === "default" ? "selected" : ""}>Default System Output</option>
              ${serverOutput !== "default" ? `<option value="${this.escapeHtml(serverOutput)}" selected>${this.escapeHtml(serverOutput)}</option>` : ""}
            </select>
          </div>
          <p class="settings-card-desc">Noisy room? Record 1–2 s of silence, then calibrate: measures the ambient floor and suggests a VAD threshold (energy gate only — RNNoise-class suppression is explicitly out of scope; no server-side echo cancellation).</p>
          <div class="settings-card-control">
            <button type="button" class="tts-btn-preview" id="btnNoiseFloor">Calibrate noise floor</button>
            <span id="noiseFloorResult" style="font-size:11px; color:var(--text-tertiary); margin-left:8px;"></span>
          </div>
        </div>

        <!-- Transcription Engine Selection -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Transcription Engine (STT)</span>
            ${this.activeEngineId === 'groq_whisper' ? '<span class="coral-chip" style="font-size: 10px; background: rgba(52, 211, 153, 0.15); color: var(--color-success); border-color: rgba(52, 211, 153, 0.3);">● Groq Cloud Active</span>' : ''}
          </div>
          <p class="settings-card-desc">Choose between ultra-fast Groq Cloud Whisper, local on-device Whisper, or macOS Native Speech.</p>
          <div class="settings-card-control">
            <select class="settings-field-select" id="settingTranscriptionEngine">
              <option value="groq_whisper" ${this.activeEngineId === "groq_whisper" ? "selected" : ""}>Groq Cloud (Whisper Large v3 Turbo ~200ms)</option>
              <option value="auto" ${this.activeEngineId === "auto" ? "selected" : ""}>Auto: OS Detected (Local-first)</option>
              <option value="windows_local" ${this.activeEngineId === "windows_local" ? "selected" : ""}>OpenAI Whisper (base.en on-device)</option>
              <option value="macos_native" ${this.activeEngineId === "macos_native" ? "selected" : ""}>macOS Native (Apple Speech.framework)</option>
              <option value="model_api" ${this.activeEngineId === "model_api" ? "selected" : ""}>Model/API (Cloud Whisper / Local Ollama)</option>
            </select>
          </div>
        </div>

        <!-- Groq Cloud Transcription Settings Card with Usage & Rate Limits -->
        <div class="settings-card" id="cardGroqSettings">
          <div class="settings-card-header">
            <span class="settings-card-label">Groq Cloud Integration (Whisper LPU)</span>
            ${groqHasKey 
              ? `<span class="coral-chip" style="font-size: 10px; background: rgba(52, 211, 153, 0.15); color: var(--color-success); border-color: rgba(52, 211, 153, 0.3);">● Ready (~200ms LPU)</span>`
              : `<span style="font-size: 10px; font-family: var(--font-mono); color: var(--text-tertiary);">Free Tier Available</span>`}
          </div>
          <p class="settings-card-desc">Run OpenAI Whisper Large v3 Turbo on Groq LPUs for sub-300ms transcription speed. 100% free API keys available at <a href="https://console.groq.com/keys" target="_blank" style="color: var(--accent-coral); text-decoration: underline;">console.groq.com</a>.</p>
          
          <div class="settings-card-control" style="margin-top:6px;">
            <label style="font-size:11px; color:var(--text-secondary); display:block; margin-bottom:4px;">Groq API Key (gsk_...)</label>
            <div class="tts-key-input-row">
              <input type="password" class="tts-key-input" id="inputGroqKey" placeholder="${groqMaskedKey ? 'Key active: ' + groqMaskedKey : 'Paste Groq key (gsk-...)'}" />
              <button type="button" class="tts-key-save-btn" id="btnSaveGroqKey">Verify & Activate</button>
              ${groqHasKey ? `<button type="button" class="tts-key-remove-btn" id="btnRemoveGroqKey" title="Remove Key"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>` : ''}
            </div>
            <div id="groqKeyNotice" style="font-size:11px; margin-top:4px;"></div>
          </div>

          ${groqUsage ? `
            <!-- Live Quota & Usage Monitor -->
            <div class="groq-usage-container">
              <div class="groq-quota-row">
                <div class="groq-quota-header">
                  <span class="groq-quota-title">Live Hourly Audio Quota</span>
                  <span class="groq-quota-val">${groqUsage.quota.remaining_audio_seconds.toLocaleString()}s / ${groqUsage.quota.limit_audio_seconds.toLocaleString()}s (${groqUsage.quota.quota_percent_remaining}%)</span>
                </div>
                <div class="groq-progress-track">
                  <div class="groq-progress-fill" style="width: ${groqUsage.quota.quota_percent_remaining}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:10px; color:var(--text-tertiary); font-family:var(--font-mono); margin-top:2px;">
                  <span>Rate Window: 7,200s / hr</span>
                  <span>Resets in: ${groqUsage.quota.reset_audio}</span>
                </div>
              </div>

              <div class="groq-stats-grid">
                <div class="groq-stat-card">
                  <span class="groq-stat-label">Today's Audio</span>
                  <span class="groq-stat-value">${groqUsage.today.audio_minutes} min</span>
                </div>
                <div class="groq-stat-card">
                  <span class="groq-stat-label">Requests</span>
                  <span class="groq-stat-value">${groqUsage.today.requests}</span>
                </div>
                <div class="groq-stat-card">
                  <span class="groq-stat-label">Words</span>
                  <span class="groq-stat-value">${groqUsage.today.words}</span>
                </div>
              </div>

              <!-- 7-Day Usage Activity Graph -->
              <div class="groq-chart-box">
                <div class="groq-chart-header">
                  <span class="groq-chart-title">7-Day Usage Activity</span>
                  <span class="groq-chart-sub">Audio sec / day</span>
                </div>
                <div class="groq-bar-chart">
                  ${(() => {
                    const history = groqUsage.daily_history || [];
                    const maxSec = Math.max(10, ...history.map(h => h.audio_seconds));
                    return history.map(h => {
                      const pct = Math.max(5, Math.round((h.audio_seconds / maxSec) * 100));
                      return `
                        <div class="groq-bar-col ${h.is_today ? 'is-today' : ''}" title="${h.date}: ${h.requests} requests, ${h.audio_seconds}s (${h.words} words)">
                          <div class="groq-bar-track">
                            <div class="groq-bar-fill ${h.is_today ? 'today' : ''}" style="height: ${pct}%;"></div>
                          </div>
                          <span class="groq-bar-label">${h.label.split(' ')[0]}</span>
                        </div>
                      `;
                    }).join('');
                  })()}
                </div>
              </div>
            </div>
          ` : ''}
        </div>

        <!-- Talkback Speech Output (TTS Engine) Card -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Talkback Audio Output (TTS Engine)</span>
            ${ttsStatusBadge}
          </div>
          <p class="settings-card-desc">Local-first synthesis with automatic fallback. Piper requires zero GPU and runs air-gapped.</p>
          
          <div class="tts-engine-toggle-row">
            <div class="tts-engine-option ${preferredEngine === 'piper' ? 'active' : ''}" data-engine="piper" id="ttsOptionPiper">
              <div class="tts-engine-title">
                <span>Piper (Local)</span>
                <span class="coral-chip" style="font-size: 10px;">Air-Gapped</span>
              </div>
              <span class="tts-engine-sub">Zero GPU, zero network egress. Real-time CPU neural synthesis.</span>
            </div>
            <div class="tts-engine-option ${preferredEngine === 'deepgram' ? 'active' : ''}" data-engine="deepgram" id="ttsOptionDeepgram">
              <div class="tts-engine-title">
                <span>Deepgram (Cloud)</span>
                <span style="font-size: 10px; color: var(--color-success); font-family: var(--font-mono);">Aura-2</span>
              </div>
              <span class="tts-engine-sub">Ultra low-latency streaming cloud TTS ($200 free credit).</span>
            </div>
          </div>

          <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px; padding-top:8px; border-top:1px solid rgba(255,255,255,0.06);">
            <span style="font-size:11px; color:var(--text-tertiary);">Audition talkback synthesis:</span>
            <button type="button" class="tts-btn-preview" id="btnTestActiveTTS">
              <span style="display: inline-flex; align-items: center; gap: 5px;"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>Audition Speech</span>
            </button>
          </div>
        </div>

        <!-- Piper Local Voice Settings Card -->
        <div class="settings-card" id="cardPiperSettings">
          <div class="settings-card-header">
            <span class="settings-card-label">Piper Voice Models</span>
            <span class="coral-chip" style="font-size: 10px;">On-Device Cache</span>
          </div>
          <p class="settings-card-desc">Select active persona or download additional voices from Piper's neural catalog.</p>
          <div class="settings-card-control">
            <select class="settings-field-select" id="settingPiperVoice">
              ${piperVoiceOptions}
            </select>
          </div>

          <div class="tts-voice-list">
            ${piperCatalogRows}
          </div>
        </div>

        <!-- Deepgram Cloud Settings Card -->
        <div class="settings-card" id="cardDeepgramSettings">
          <div class="settings-card-header">
            <span class="settings-card-label">Deepgram Cloud Integration</span>
            <span style="font-size:10px; font-family:var(--font-mono); color:var(--text-tertiary);">OS Keyring</span>
          </div>
          <p class="settings-card-desc">Sign up at deepgram.com, verify account, and generate an API key with $200 free credits.</p>
          
          <div class="settings-card-control">
            <label style="font-size:11px; color:var(--text-secondary); display:block; margin-bottom:4px;">Aura Voice Model</label>
            <select class="settings-field-select" id="settingDeepgramVoice">
              ${deepgramVoiceOptions}
            </select>
          </div>

          <div class="settings-card-control" style="margin-top:6px;">
            <label style="font-size:11px; color:var(--text-secondary); display:block; margin-bottom:4px;">Deepgram API Key</label>
            <div class="tts-key-input-row">
              <input type="password" class="tts-key-input" id="inputDeepgramKey" placeholder="${dgMaskedKey ? 'Key saved: ' + dgMaskedKey : 'Enter API key (dg-...)'}" />
              <button type="button" class="tts-key-save-btn" id="btnSaveDeepgramKey">Test & Save</button>
              ${dgHasKey ? `<button type="button" class="tts-key-remove-btn" id="btnRemoveDeepgramKey" title="Remove Key"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>` : ''}
            </div>
            <div id="deepgramKeyNotice" style="font-size:11px; margin-top:4px; color:var(--text-secondary);"></div>
          </div>
        </div>

        <!-- Correction Strength -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Correction Intelligence Strength</span>
          </div>
          <p class="settings-card-desc">Controls how aggressively speech fillers ("um", "uh", stutters, false starts) are removed.</p>
          <div class="settings-card-control">
            <select class="settings-field-select" id="settingCorrectionStrength">
              <option value="full" ${this.correctionStrength === "full" ? "selected" : ""}>Full Correction (Disfluencies & Stutters)</option>
              <option value="light" ${this.correctionStrength === "light" ? "selected" : ""}>Light (Stutters & Repeats Only)</option>
              <option value="off" ${this.correctionStrength === "off" ? "selected" : ""}>Off (Literal Verbatim Speech)</option>
            </select>
          </div>
        </div>

        <!-- Air-Gap Privacy Mode Toggle -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Air-Gap Local Guarantee</span>
            <label class="settings-toggle-switch">
              <input type="checkbox" id="settingAirGapToggle" ${this.localOnly ? "checked" : ""} />
              <span class="toggle-slider"></span>
            </label>
          </div>
          <p class="settings-card-desc">When enabled, EchoScribe strictly forbids external cloud network egress (0 bytes outbound).</p>
        </div>

        <!-- Wake-Word Hands-Free Listening (on-device, default off) -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">Wake-Word Hands-Free Listening</span>
            <label class="settings-toggle-switch">
              <input type="checkbox" id="settingWakeToggle" ${this.wakeWordEnabled ? "checked" : ""} aria-label="Enable on-device wake-word listening" />
              <span class="toggle-slider"></span>
            </label>
          </div>
          <p class="settings-card-desc">Default off. On-device only — the mic stays local until “${this.escapeHtml(this.wakeWordLabel || "kelvra")}” fires. Browser voice APIs are never used for wake detection.</p>
        </div>

        <!-- VAD Auto-Endpointing (on-device, default on) -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">VAD Auto-Endpointing</span>
            <label class="settings-toggle-switch">
              <input type="checkbox" id="settingVadToggle" ${this.vadEnabled ? "checked" : ""} aria-label="Enable on-device VAD auto-endpointing" />
              <span class="toggle-slider"></span>
            </label>
          </div>
          <p class="settings-card-desc">Default on. Utterances auto-end on trailing silence (on-device only). Turn off to use manual start/stop. Browser voice APIs are never used for endpointing.</p>
        </div>

        <!-- Swarm Bridge Target -->
        <div class="settings-card">
          <div class="settings-card-header">
            <span class="settings-card-label">CLI Workflow Swarm Bridge</span>
            <span class="coral-chip" style="font-size: 11px;">Port 8099</span>
          </div>
          <p class="settings-card-desc">Direct dispatch destination for multi-agent swarm task execution.</p>
          <input type="text" class="dict-input" style="margin-top: 4px;" value="http://localhost:8099" readonly />
        </div>
      </div>
    `;

    this.artifactContentBody.innerHTML = html;

    // Bind Existing Settings View Controls
    // P2-11 unified: dual-write server (source of truth) + localStorage
    // (offline cache). Server rejects empty ids (400) — cache keeps last
    // good value on failure.
    const deviceSelect = this.artifactContentBody.querySelector("#settingAudioDevice");
    deviceSelect?.addEventListener("change", async (e) => {
      const prev = this.selectedAudioDeviceId;
      this.selectedAudioDeviceId = e.target.value;
      try { localStorage.setItem("echoscribe_audio_device", this.selectedAudioDeviceId); } catch (err) {}
      const res = await this.selectServerAudioDevice("input", this.selectedAudioDeviceId);
      if (!res) {
        this.selectedAudioDeviceId = prev;
        try { localStorage.setItem("echoscribe_audio_device", prev); } catch (err) {}
      }
    });

    const outputSelect = this.artifactContentBody.querySelector("#settingAudioOutput");
    outputSelect?.addEventListener("change", async (e) => {
      this.selectedAudioOutputId = e.target.value;
      await this.selectServerAudioDevice("output", this.selectedAudioOutputId);
    });

    const gainSlider = this.artifactContentBody.querySelector("#settingAudioGain");
    const gainVal = this.artifactContentBody.querySelector("#audioGainVal");
    gainSlider?.addEventListener("change", async (e) => {
      const g = parseFloat(e.target.value);
      if (gainVal) gainVal.innerText = Number.isFinite(g) ? g.toFixed(2) : e.target.value;
      if (Number.isFinite(g)) await this.setServerAudioGain(g);
    });

    const noiseBtn = this.artifactContentBody.querySelector("#btnNoiseFloor");
    const noiseOut = this.artifactContentBody.querySelector("#noiseFloorResult");
    noiseBtn?.addEventListener("click", async () => {
      if (noiseOut) noiseOut.innerText = "Listening 1.5 s…";
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) throw new Error("no AudioContext");
        const ctx = new Ctx({ sampleRate: 16000 });
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        const chunks = [];
        proc.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0);
          const buf = new Int16Array(ch.length);
          for (let i = 0; i < ch.length; i++) {
            const v = Math.max(-1, Math.min(1, ch[i]));
            buf[i] = Math.round(v * 32767);
          }
          chunks.push(new Uint8Array(buf.buffer.slice(0)));
        };
        src.connect(proc); proc.connect(ctx.destination);
        await new Promise((r) => setTimeout(r, 1500));
        proc.disconnect(); src.disconnect();
        stream.getTracks().forEach((t) => t.stop());
        try { await ctx.close(); } catch (e) {}
        let total = 0; chunks.forEach((c) => { total += c.length; });
        const pcm = new Uint8Array(total);
        let off = 0; chunks.forEach((c) => { pcm.set(c, off); off += c.length; });
        const res = await fetch("/api/audio/noise-floor", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: pcm,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (noiseOut) noiseOut.innerText = `floor ${data.rms} → suggest VAD ${data.suggested_vad_threshold} (now ${data.current_vad_threshold})`;
      } catch (e) {
        if (noiseOut) noiseOut.innerText = "Calibration unavailable here.";
      }
    });

    const engineSelect = this.artifactContentBody.querySelector("#settingTranscriptionEngine");
    engineSelect?.addEventListener("change", (e) => {
      this.switchEngine(e.target.value);
    });

    const strengthSelect = this.artifactContentBody.querySelector("#settingCorrectionStrength");
    strengthSelect?.addEventListener("change", (e) => {
      this.correctionStrength = e.target.value;
    });

    const airGapToggle = this.artifactContentBody.querySelector("#settingAirGapToggle");
    airGapToggle?.addEventListener("change", async (e) => {
      const enabled = e.target.checked;
      this.localOnly = enabled;
      if (this.currentEgressLabel) {
        this.currentEgressLabel.innerText = enabled ? "0 bytes egress (Air-Gapped)" : "Cloud egress allowed";
      }
      try {
        await fetch("/api/config/local-only", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled }),
        });
      } catch (err) {}
    });

    const wakeToggle = this.artifactContentBody.querySelector("#settingWakeToggle");
    wakeToggle?.addEventListener("change", (e) => {
      this.setWakeWordEnabled(e.target.checked);
    });

    const vadToggle = this.artifactContentBody.querySelector("#settingVadToggle");
    vadToggle?.addEventListener("change", (e) => {
      this.setVadEnabled(e.target.checked);
    });

    // --- Bind Talkback TTS Controls ---
    // Engine Selection Toggle
    const optPiper = this.artifactContentBody.querySelector("#ttsOptionPiper");
    const optDeepgram = this.artifactContentBody.querySelector("#ttsOptionDeepgram");

    const setEngineChoice = async (eng) => {
      try {
        await fetch("/api/tts/engine/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ engine: eng }),
        });
        await this.renderSettingsContent();
      } catch (e) {
        console.error("Failed to set TTS engine:", e);
      }
    };

    optPiper?.addEventListener("click", () => setEngineChoice("piper"));
    optDeepgram?.addEventListener("click", () => setEngineChoice("deepgram"));

    // Active Piper Voice Dropdown
    const piperVoiceSelect = this.artifactContentBody.querySelector("#settingPiperVoice");
    piperVoiceSelect?.addEventListener("change", async (e) => {
      try {
        await fetch("/api/tts/voice/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ engine: "piper", voice_id: e.target.value }),
        });
        await this.renderSettingsContent();
      } catch (err) {
        console.error("Failed to select Piper voice:", err);
      }
    });

    // Piper Catalog Downloads
    this.artifactContentBody.querySelectorAll(".tts-btn-download").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const voiceId = btn.getAttribute("data-voice");
        btn.disabled = true;
        btn.innerText = "Downloading...";
        try {
          await fetch("/api/tts/piper/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ voice_id: voiceId }),
          });
          const itemEl = btn.closest(".tts-voice-item");
          if (itemEl) this.pollPiperDownload(voiceId, itemEl);
        } catch (err) {
          btn.disabled = false;
          btn.innerText = "Download Failed";
        }
      });
    });

    // Voice Audition / Preview Buttons
    this.artifactContentBody.querySelectorAll(".tts-btn-preview").forEach((btn) => {
      btn.addEventListener("click", () => {
        const eng = btn.getAttribute("data-engine");
        const vId = btn.getAttribute("data-voice");
        this.previewVoice(eng, vId, btn);
      });
    });

    // Audition Active Engine Speech Button
    const btnTestActive = this.artifactContentBody.querySelector("#btnTestActiveTTS");
    btnTestActive?.addEventListener("click", () => {
      this.speakTalkback("Talkback voice output is ready and configured.", null, null);
    });

    // Deepgram Voice Dropdown
    const dgVoiceSelect = this.artifactContentBody.querySelector("#settingDeepgramVoice");
    dgVoiceSelect?.addEventListener("change", async (e) => {
      try {
        await fetch("/api/tts/voice/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ engine: "deepgram", voice_id: e.target.value }),
        });
      } catch (err) {
        console.error("Failed to select Deepgram voice:", err);
      }
    });

    // Deepgram Key Save & Validate
    const btnSaveKey = this.artifactContentBody.querySelector("#btnSaveDeepgramKey");
    const inputKey = this.artifactContentBody.querySelector("#inputDeepgramKey");
    const keyNotice = this.artifactContentBody.querySelector("#deepgramKeyNotice");

    btnSaveKey?.addEventListener("click", async () => {
      const keyVal = inputKey ? inputKey.value.trim() : "";
      if (!keyVal) {
        if (keyNotice) keyNotice.innerHTML = `<span style="color:var(--error);">Please enter an API key.</span>`;
        return;
      }
      btnSaveKey.disabled = true;
      btnSaveKey.innerText = "Validating...";
      try {
        const resp = await fetch("/api/tts/deepgram/key", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ api_key: keyVal, do_validate: true }),
        });
        const data = await resp.json();
        if (data.success) {
          await this.renderSettingsContent();
        } else {
          btnSaveKey.disabled = false;
          btnSaveKey.innerText = "Test & Save";
          if (keyNotice) keyNotice.innerHTML = `<span style="color:var(--error);">${this.escapeHtml(data.message)}</span>`;
        }
      } catch (err) {
        btnSaveKey.disabled = false;
        btnSaveKey.innerText = "Test & Save";
        if (keyNotice) keyNotice.innerHTML = `<span style="color:var(--error);">${this.escapeHtml(err.message)}</span>`;
      }
    });

    // Deepgram Key Remove
    const btnRemoveKey = this.artifactContentBody.querySelector("#btnRemoveDeepgramKey");
    btnRemoveKey?.addEventListener("click", async () => {
      try {
        await fetch("/api/tts/deepgram/key", { method: "DELETE" });
        await this.renderSettingsContent();
      } catch (err) {
        console.error("Failed to remove key:", err);
      }
    });

    // Groq Cloud Key Save & Activate
    const btnSaveGroq = this.artifactContentBody.querySelector("#btnSaveGroqKey");
    const inputGroq = this.artifactContentBody.querySelector("#inputGroqKey");
    const groqNotice = this.artifactContentBody.querySelector("#groqKeyNotice");

    btnSaveGroq?.addEventListener("click", async () => {
      const keyVal = inputGroq ? inputGroq.value.trim() : "";
      if (!keyVal) {
        if (groqNotice) groqNotice.innerHTML = `<span style="color:var(--color-danger-dot);">Please enter your Groq API key (starts with gsk_...).</span>`;
        return;
      }
      btnSaveGroq.disabled = true;
      btnSaveGroq.innerText = "Verifying with Groq...";
      try {
        const resp = await fetch("/api/transcription/groq/key", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ api_key: keyVal, do_validate: true }),
        });
        const data = await resp.json();
        if (data.success) {
          this.localOnly = false;
          this.activeEngineId = "groq_whisper";
          if (this.currentEngineLabel) this.currentEngineLabel.innerText = "Engine: Groq Cloud (whisper-large-v3-turbo)";
          if (groqNotice) groqNotice.innerHTML = `<span style="color:var(--color-success);">${this.escapeHtml(data.message)}</span>`;
          setTimeout(() => this.renderSettingsContent(), 800);
        } else {
          btnSaveGroq.disabled = false;
          btnSaveGroq.innerText = "Verify & Activate";
          if (groqNotice) groqNotice.innerHTML = `<span style="color:var(--color-danger-dot);">${this.escapeHtml(data.message)}</span>`;
        }
      } catch (err) {
        btnSaveGroq.disabled = false;
        btnSaveGroq.innerText = "Verify & Activate";
        if (groqNotice) groqNotice.innerHTML = `<span style="color:var(--color-danger-dot);">${this.escapeHtml(err.message)}</span>`;
      }
    });

    const btnRemoveGroq = this.artifactContentBody.querySelector("#btnRemoveGroqKey");
    btnRemoveGroq?.addEventListener("click", async () => {
      try {
        await fetch("/api/transcription/groq/key", { method: "DELETE" });
        await this.renderSettingsContent();
      } catch (err) {
        console.error("Failed to remove Groq key:", err);
      }
    });
  }

  renderDictionaryContent() {
    if (this.activeArtifactMode === "raw") {
      this.artifactContentBody.innerHTML = `
        <h2 class="display-serif">Dictionary Mapping Schema</h2>
        <div class="diff-container" style="background: var(--bg-secondary); border: 1px solid var(--border-subtle); padding: 12px; border-radius: 6px; font-family: var(--font-mono); font-size: 12px;">
          <pre><code>${this.escapeHtml(JSON.stringify(this.dictionaryData, null, 2))}</code></pre>
        </div>
      `;
      return;
    }

    let html = `
      <h2 class="display-serif">Personal Dictionary & Homophones</h2>
      <p style="color: var(--text-secondary); margin-bottom: 16px;">Spoken phrases automatically mapped to technical identifiers before rendering.</p>

      <div class="dict-entries-list">
    `;

    const wordsMap = (this.dictionaryData && this.dictionaryData.words && typeof this.dictionaryData.words === "object")
      ? this.dictionaryData.words
      : this.dictionaryData;

    const entries = Object.entries(wordsMap || {}).filter(([k, v]) => typeof v === "string" || typeof v === "number");

    entries.forEach(([spoken, replacement]) => {
      html += `
        <div class="dict-entry-row">
          <div>
            <span class="dict-from">"${this.escapeHtml(spoken)}"</span>
            <span class="dict-arrow">→</span>
            <span class="dict-to">${this.escapeHtml(String(replacement))}</span>
          </div>
          <button class="artifact-tool-btn icon-only del-term-btn" data-term="${this.escapeHtml(spoken)}" title="Delete term" style="border: none; color: var(--text-tertiary); display: inline-flex; align-items: center; justify-content: center;"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
        </div>
      `;
    });

    html += `
      </div>

      <form class="dict-add-form" id="dictAddForm">
        <input type="text" class="dict-input" id="dictSpokenInput" placeholder="spoken (e.g. fast api)" required autocomplete="off" />
        <input type="text" class="dict-input" id="dictReplaceInput" placeholder="replace (e.g. FastAPI)" required autocomplete="off" />
        <button type="submit" class="dict-add-btn">+ Add Term</button>
      </form>
    `;

    this.artifactContentBody.innerHTML = html;

    // Wire Add Form
    const form = this.artifactContentBody.querySelector("#dictAddForm");
    form?.addEventListener("submit", (e) => {
      e.preventDefault();
      const s = form.querySelector("#dictSpokenInput").value.trim().toLowerCase();
      const r = form.querySelector("#dictReplaceInput").value.trim();
      if (s && r) {
        this.dictionaryData[s] = r;
        this.saveDictionaryTerm(s, r);
        this.renderDictionaryContent();
      }
    });

    // Wire Delete Buttons
    this.artifactContentBody.querySelectorAll(".del-term-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const term = btn.getAttribute("data-term");
        delete this.dictionaryData[term];
        this.renderDictionaryContent();
      });
    });
  }

  async saveDictionaryTerm(spoken, replacement) {
    try {
      const formData = new FormData();
      formData.append("spoken", spoken);
      formData.append("replacement", replacement);
      await fetch("/api/dictionary/add", { method: "POST", body: formData });
    } catch (e) {
      console.warn("Could not save dictionary term:", e);
    }
  }

  copyDictionary() {
    navigator.clipboard.writeText(JSON.stringify(this.dictionaryData, null, 2));
  }

  copyArtifactData() {
    if (this.currentArtifactType === "settings") {
      const settingsPayload = {
        active_engine: this.activeEngineId,
        correction_strength: this.correctionStrength,
        air_gap_local_only: this.localOnly,
        audio_input_device: this.selectedAudioDeviceId,
        bridge_target: "http://localhost:8099"
      };
      navigator.clipboard.writeText(JSON.stringify(settingsPayload, null, 2));
    } else {
      this.copyDictionary();
    }
    const orig = this.btnArtifactCopy.innerHTML;
    this.btnArtifactCopy.innerHTML = `<span style="display: inline-flex; align-items: center; gap: 4px;"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>Copied</span>`;
    setTimeout(() => { this.btnArtifactCopy.innerHTML = orig; }, 1500);
  }

  // ==========================================
  // SIDEBAR RECENT SESSIONS & SUGGESTIONS
  // ==========================================

  loadRecentSessions() {
    const recents = [
      {
        icon: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="12" x="3" y="4" rx="2"/><line x1="2" x2="22" y1="20" y2="20"/></svg>`,
        title: "FastAPI Auth Implementation",
        app: "VS Code",
        time: "10m ago"
      },
      {
        icon: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>`,
        title: "Engineering Swarm Update",
        app: "Slack",
        time: "1h ago"
      },
      {
        icon: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="16" x="2" y="4" rx="2"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/></svg>`,
        title: "Weekly Sprint Status Sign-off",
        app: "Gmail",
        time: "3h ago"
      }
    ];

    if (!this.sidebarRecentList) return;
    this.sidebarRecentList.innerHTML = "";

    recents.forEach((r) => {
      const row = document.createElement("div");
      row.className = "sidebar-row";
      row.innerHTML = `
        <span class="session-app-icon" title="${r.app}" style="display:inline-flex; align-items:center; justify-content:center; width:15px; height:15px; flex-shrink:0; color: var(--text-tertiary);">${r.icon}</span>
        <span class="sidebar-row-label" style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${r.title}</span>
      `;
      this.sidebarRecentList.appendChild(row);
    });
  }

  async loadSuggestions() {
    if (!this.suggestionsChipsRow) return;
    const suggestions = ["FastAPI", "pytest", "Docker", "PostgreSQL"];
    this.suggestionsChipsRow.innerHTML = "";

    suggestions.forEach((term) => {
      const chip = document.createElement("button");
      chip.className = "coral-chip";
      chip.style.border = "none";
      chip.style.cursor = "pointer";
      chip.innerText = `+ ${term}`;
      chip.addEventListener("click", () => {
        this.openDictionaryArtifact();
      });
      this.suggestionsChipsRow.appendChild(chip);
    });
  }

  toggleSwarmBridge() {
    this.swarmArmed = !this.swarmArmed;
    this.bridgeToggleBtn.classList.toggle("active", this.swarmArmed);
    this.bridgeToggleBtn.querySelector("span").innerText = this.swarmArmed ? "Swarm Bridge: Armed" : "Swarm: Disarmed";
  }

  // ==========================================
  // COMMAND PALETTE
  // ==========================================

  openPalette() {
    this.paletteOverlay.classList.add("open");
    this.paletteSearchInput.value = "";
    this.paletteSearchInput.focus();
  }

  closePalette() {
    this.paletteOverlay.classList.remove("open");
  }

  handlePaletteAction(action, val) {
    if (action === "set-tone" && val) {
      this.activeTone = val;
      if (this.currentToneLabel) this.currentToneLabel.innerText = `Tone: ${val.charAt(0).toUpperCase() + val.slice(1)}`;
      this.toneSwitcher?.querySelectorAll(".tone-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-tone") === val);
      });
    } else if (action === "open-dictionary") {
      this.openDictionaryArtifact();
    } else if (action === "insert-snippet") {
      this.commitTranscriptTurn(`Snippet Expansion [${val}]`);
    } else if (action === "toggle-local-only") {
      this.localOnly = !this.localOnly;
      if (this.currentEgressLabel) this.currentEgressLabel.innerText = this.localOnly ? "On device" : "Cloud allowed";
    }
    this.closePalette();
  }

  // ==========================================
  // WISPR FLOW ROUTER & 8 VIEW CONTROLLERS
  // ==========================================

  async loadInitialData() {
    this.loadRecentSessions();
    this.loadSuggestions();
    await this.fetchSnippets();
    await this.fetchNotes();
  }

  switchMainView(viewId) {
    if (!viewId) return;
    this.activeView = viewId;

    // Update active class on sidebar navigation items
    const navButtons = [
      { id: "dictation", el: this.btnNavDictation },
      { id: "notetaker", el: this.btnNavNotetaker },
      { id: "insights", el: this.btnNavInsights },
      { id: "dictionary", el: this.btnNavDictionary },
      { id: "snippets", el: this.btnNavSnippets },
      { id: "style", el: this.btnNavStyle },
      { id: "transforms", el: this.btnNavTransforms },
      { id: "scratchpad", el: this.btnNavScratchpad },
    ];

    navButtons.forEach(({ id, el }) => {
      if (el) el.classList.toggle("active", id === viewId);
    });

    // Toggle view containers visibility
    Object.entries(this.views).forEach(([id, container]) => {
      if (container) {
        if (id === viewId) {
          container.classList.add("active");
          container.style.display = "flex";
        } else {
          container.classList.remove("active");
          container.style.display = "none";
        }
      }
    });

    // Trigger view-specific lifecycle
    if (viewId === "notetaker") this.loadNotetakerView();
    if (viewId === "insights") this.loadInsightsView();
    if (viewId === "dictionary") this.loadDictionaryView();
    if (viewId === "snippets") this.loadSnippetsView();
    if (viewId === "style") this.loadStyleView();
    if (viewId === "transforms") this.loadTransformsView();
    if (viewId === "scratchpad") this.loadScratchpadView();
  }

  // --- NOTETAKER CONTROLLER ---
  async fetchNotes() {
    try {
      const res = await fetch("/api/notetaker/notes");
      if (res.ok) {
        const data = await res.json();
        this.savedNotes = data.notes || [];
      }
    } catch (e) {
      console.warn("Could not fetch notes:", e);
    }
  }

  async loadNotetakerView() {
    await this.fetchNotes();
    this.renderNotesList();
    if (this.savedNotes.length > 0 && !this.activeNote) {
      this.selectNote(this.savedNotes[0].id);
    }
  }

  renderNotesList(filterText = "") {
    if (!this.notetakerNotesList) return;
    document.getElementById("notetakerDetailPane")?.classList.toggle("is-empty", !this.activeNote);
    const filter = filterText.toLowerCase().trim();
    const filtered = this.savedNotes.filter(n => 
      !filter || (n.title && n.title.toLowerCase().includes(filter)) || (n.summary && n.summary.toLowerCase().includes(filter))
    );

    if (filtered.length === 0) {
      this.notetakerNotesList.innerHTML = `<div class="note-list-empty">${filter ? "No matching notes" : "No notes yet"}</div>`;
      return;
    }

    this.notetakerNotesList.innerHTML = filtered.map(n => `
      <div class="note-list-item ${this.activeNote && this.activeNote.id === n.id ? 'active' : ''}" data-id="${n.id}">
        <div class="note-item-title">${this.escapeHtml(n.title || "Untitled Meeting")}</div>
        <div class="note-item-sub">${new Date((n.created_at || Date.now() / 1000) * 1000).toLocaleDateString()} · ${n.duration_sec || 0}s</div>
      </div>
    `).join("");

    this.notetakerNotesList.querySelectorAll(".note-list-item").forEach(item => {
      item.addEventListener("click", () => {
        const id = item.getAttribute("data-id");
        this.selectNote(id);
      });
    });
  }

  selectNote(noteId) {
    const note = this.savedNotes.find(n => n.id === noteId);
    if (!note) return;
    this.activeNote = note;
    this.renderNotesList();

    if (this.noteTitleInput) this.noteTitleInput.value = note.title || "";
    if (this.noteMetaDate) {
      const dateStr = new Date((note.created_at || Date.now() / 1000) * 1000).toLocaleString();
      this.noteMetaDate.innerText = `${dateStr} · ${note.duration_sec || 0}s duration`;
    }
    if (this.noteSummaryText) this.noteSummaryText.innerText = note.summary || "";
    
    if (this.notePointsList) {
      const points = note.points || [];
      this.notePointsList.innerHTML = points.map(p => `<li>${this.escapeHtml(p)}</li>`).join("");
    }

    if (this.noteActionItemsList) {
      const items = note.action_items || [];
      this.noteActionItemsList.innerHTML = items.map((item, idx) => `
        <label class="action-item-row" data-idx="${idx}">
          <input type="checkbox" ${item.done ? 'checked' : ''} />
          <span style="${item.done ? 'text-decoration: line-through; opacity: 0.6;' : ''}">${this.escapeHtml(item.text)}</span>
        </label>
      `).join("");

      this.noteActionItemsList.querySelectorAll("input[type='checkbox']").forEach(cb => {
        cb.addEventListener("change", (e) => {
          const row = cb.closest(".action-item-row");
          const idx = parseInt(row.getAttribute("data-idx"));
          if (this.activeNote && this.activeNote.action_items && this.activeNote.action_items[idx]) {
            this.activeNote.action_items[idx].done = cb.checked;
            this.saveActiveNote();
            this.selectNote(this.activeNote.id);
          }
        });
      });
    }

    if (this.noteTranscriptBody) {
      this.noteTranscriptBody.innerText = note.transcript || "No transcript available.";
    }
  }

  async saveActiveNote() {
    if (!this.activeNote) return;
    try {
      await fetch("/api/notetaker/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(this.activeNote),
      });
    } catch (e) {
      console.error("Failed to save active note:", e);
    }
  }

  createNewBlankNote() {
    const newNote = {
      id: `note_${Date.now()}`,
      title: "New Meeting Session",
      created_at: Math.floor(Date.now() / 1000),
      duration_sec: 0,
      summary: "Add meeting overview...",
      points: ["Discussion agenda point 1"],
      action_items: [{ text: "Action item 1", done: false }],
      transcript: "",
    };
    this.savedNotes.unshift(newNote);
    this.saveActiveNote();
    this.selectNote(newNote.id);
  }

  async deleteCurrentNote() {
    if (!this.activeNote) return;
    const id = this.activeNote.id;
    try {
      await fetch(`/api/notetaker/notes/${id}`, { method: "DELETE" });
      this.savedNotes = this.savedNotes.filter(n => n.id !== id);
      this.activeNote = this.savedNotes[0] || null;
      this.renderNotesList();
      if (this.activeNote) this.selectNote(this.activeNote.id);
    } catch (e) {
      console.error("Failed to delete note:", e);
    }
  }

  copyNoteMarkdown() {
    if (!this.activeNote) return;
    const n = this.activeNote;
    let md = `# ${n.title}\n\n`;
    md += `**Summary**: ${n.summary}\n\n`;
    md += `### Key Discussion Points\n`;
    (n.points || []).forEach(p => md += `- ${p}\n`);
    md += `\n### Action Items\n`;
    (n.action_items || []).forEach(a => md += `- [${a.done ? 'x' : ' '}] ${a.text}\n`);
    md += `\n### Transcript\n${n.transcript}\n`;
    navigator.clipboard.writeText(md);
    if (this.btnNoteCopyMd) {
      const orig = this.btnNoteCopyMd.innerHTML;
      this.btnNoteCopyMd.innerHTML = `<span>Copied Markdown!</span>`;
      setTimeout(() => this.btnNoteCopyMd.innerHTML = orig, 1500);
    }
  }

  promptAddActionItem() {
    const text = prompt("Enter new action item / task:");
    if (text && text.trim() && this.activeNote) {
      if (!this.activeNote.action_items) this.activeNote.action_items = [];
      this.activeNote.action_items.push({ text: text.trim(), done: false });
      this.saveActiveNote();
      this.selectNote(this.activeNote.id);
    }
  }

  filterNotesList(text) {
    this.renderNotesList(text);
  }

  toggleNotetakerRecord() {
    if (this.isNotetakerRecording) {
      this.isNotetakerRecording = false;
      clearInterval(this.notetakerTimerInterval);
      this.stopRecording();
      if (this.btnNotetakerRecord) {
        this.btnNotetakerRecord.classList.remove("recording");
        if (this.notetakerRecordLabel) this.notetakerRecordLabel.innerText = "Record Meeting";
        if (this.notetakerTimer) this.notetakerTimer.style.display = "none";
      }
    } else {
      this.isNotetakerRecording = true;
      this.notetakerDurationSec = 0;
      if (this.btnNotetakerRecord) {
        this.btnNotetakerRecord.classList.add("recording");
        if (this.notetakerRecordLabel) this.notetakerRecordLabel.innerText = "Stop Meeting Recording";
        if (this.notetakerTimer) {
          this.notetakerTimer.style.display = "inline-block";
          this.notetakerTimer.innerText = "00:00";
        }
      }
      this.notetakerTimerInterval = setInterval(() => {
        this.notetakerDurationSec++;
        const mins = String(Math.floor(this.notetakerDurationSec / 60)).padStart(2, '0');
        const secs = String(this.notetakerDurationSec % 60).padStart(2, '0');
        if (this.notetakerTimer) this.notetakerTimer.innerText = `${mins}:${secs}`;
      }, 1000);
      this.startRecording();
    }
  }

  async pasteTranscriptPrompt() {
    const transcript = prompt("Paste your meeting audio transcript to automatically synthesize notes & action items:");
    if (!transcript || !transcript.trim()) return;
    await this.synthesizeNoteFromTranscript(transcript.trim());
  }

  async synthesizeNoteFromTranscript(transcript) {
    if (!transcript) return;
    if (this.noteSummaryText) this.noteSummaryText.innerText = "Synthesizing with AI...";
    try {
      const res = await fetch("/api/notetaker/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript }),
      });
      if (res.ok) {
        const synthesized = await res.json();
        const newNote = {
          id: `note_${Date.now()}`,
          title: synthesized.title || "Meeting Notes",
          created_at: Math.floor(Date.now() / 1000),
          duration_sec: Math.max(30, Math.floor(transcript.split(/\s+/).length / 2.5)),
          summary: synthesized.summary || "",
          points: synthesized.points || [],
          action_items: synthesized.action_items || [],
          transcript: transcript,
        };
        this.savedNotes.unshift(newNote);
        await this.saveActiveNote();
        this.selectNote(newNote.id);
      }
    } catch (e) {
      console.error("Failed to synthesize transcript:", e);
    }
  }

  // --- INSIGHTS CONTROLLER ---
  async loadInsightsView() {
    try {
      const [statsRes, groqRes] = await Promise.all([
        fetch("/api/stats"),
        fetch("/api/transcription/groq/usage")
      ]);

      if (statsRes.ok) {
        const stats = await statsRes.json();
        if (this.statTotalWords) this.statTotalWords.innerText = (stats.total_words || 1250).toLocaleString();
        if (this.statTimeSaved) this.statTimeSaved.innerText = `${stats.time_saved_hours || 2.4} hrs`;
        if (this.statWpm) this.statWpm.innerText = `${stats.wpm || 148} WPM`;
        if (this.statStreak) this.statStreak.innerText = `${stats.streak_days || 3} Days`;
        if (this.milestoneRankBadge && stats.current_tier) {
          this.milestoneRankBadge.innerText = stats.current_tier.toUpperCase();
        }
        if (this.milestonePercent) this.milestonePercent.innerText = `${stats.progress_pct || 12.5}%`;
        if (this.milestoneProgressBar) this.milestoneProgressBar.style.width = `${stats.progress_pct || 12.5}%`;
      }

      if (groqRes.ok) {
        const groq = await groqRes.json();
        if (this.groqRemainingMetric && groq.remaining_audio_seconds !== null) {
          this.groqRemainingMetric.innerText = `${groq.remaining_audio_seconds.toLocaleString()} / 7,200s`;
        }
        if (this.groqLatencyMetric && groq.average_turnaround_ms) {
          this.groqLatencyMetric.innerText = `${Math.round(groq.average_turnaround_ms)} ms`;
        }
      }
    } catch (e) {
      console.warn("Could not load insights:", e);
    }
  }

  // --- DICTIONARY CONTROLLER ---
  // loadDictionaryView called this method, but it was never defined, so the
  // Dictionary page threw before rendering and always showed an empty table.
  async fetchDictionaryData() {
    try {
      const res = await fetch("/api/dictionary/entries");
      if (!res.ok) return;
      const data = await res.json();
      this.dictionaryData = (data && data.words && typeof data.words === "object") ? data.words : {};
    } catch (e) {
      console.warn("Failed to load dictionary:", e);
    }
  }

  async loadDictionaryView() {
    await this.fetchDictionaryData();
    this.renderDictionaryViewTable();
    this.loadLearningSection();
  }

  // --- PHASE B: ADAPTIVE LEARNING REVIEW ---

  async loadLearningSection() {
    try {
      const [rulesRes, candRes, metricsRes] = await Promise.all([
        fetch("/api/learning/rules"),
        fetch("/api/learning/candidates"),
        fetch("/api/learning/metrics?days=30"),
      ]);
      const rules = rulesRes.ok ? await rulesRes.json() : { rules: [] };
      const cands = candRes.ok ? await candRes.json() : { candidates: [], min_observations: 2 };
      const metrics = metricsRes.ok ? await metricsRes.json() : null;
      this.renderLearnedRules(rules.rules || []);
      this.renderLearningCandidates(cands.candidates || [], cands.min_observations || 2);
      this.renderLearningMetrics(metrics);
    } catch (e) {
      console.warn("Failed to load learning section:", e);
    }
  }

  renderLearningMetrics(metrics) {
    const strip = document.getElementById("learningMetricsStrip");
    if (!strip) return;
    if (!metrics || !metrics.totals) {
      strip.innerHTML = `<div class="learning-metric"><span class="lm-value">—</span><span class="lm-label">No data yet</span></div>`;
      return;
    }
    const t = metrics.totals;
    const cell = (value, label, tone = "") =>
      `<div class="learning-metric ${tone}"><span class="lm-value">${this.escapeHtml(String(value))}</span><span class="lm-label">${this.escapeHtml(label)}</span></div>`;
    strip.innerHTML =
      cell(t.corrections_per_100 ?? 0, "corrections / 100 words") +
      cell(t.candidates_promoted ?? 0, "rules learned") +
      cell(t.regressions ?? 0, "regressions", (t.regressions || 0) > 0 ? "warn" : "") +
      cell(t.learned_rule_hits ?? 0, "learned-rule hits");
  }

  renderLearnedRules(rules) {
    const list = document.getElementById("learnedRulesList");
    const count = document.getElementById("learnedRulesCount");
    if (!list) return;
    if (count) count.innerText = String(rules.length);
    if (rules.length === 0) {
      list.innerHTML = `<div class="learning-empty">No learned rules yet. Edits you make to dictation are observed and promoted after repeated, consistent corrections.</div>`;
      return;
    }
    list.innerHTML = rules
      .map((r) => {
        const wrong = this.escapeHtml(r.wrong || "");
        const right = this.escapeHtml(r.right || "");
        const via = this.escapeHtml(r.added_via || "learned");
        const ev = Number(r.evidence || 0);
        return `
        <div class="learning-row" data-wrong="${wrong}">
          <div class="learning-pair">
            <span class="lr-wrong">${wrong}</span>
            <svg class="lr-arrow" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            <span class="lr-right">${right}</span>
          </div>
          <div class="learning-meta">
            <span class="lr-badge">${via}</span>
            <span class="lr-evidence" title="independent observations">${ev} seen</span>
            <button class="mini-btn danger lr-remove" data-wrong="${wrong}" title="Remove this learned rule">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>
            </button>
          </div>
        </div>`;
      })
      .join("");
    list.querySelectorAll(".lr-remove").forEach((btn) => {
      btn.addEventListener("click", () => this.confirmInline(btn, "Remove?", async () => {
        const wrong = btn.getAttribute("data-wrong");
        await fetch(`/api/learning/rules/${encodeURIComponent(wrong)}`, { method: "DELETE" });
        this.loadLearningSection();
      }));
    });
  }

  renderLearningCandidates(candidates, minObs) {
    const list = document.getElementById("learningCandidatesList");
    const count = document.getElementById("learningCandidatesCount");
    if (!list) return;
    if (count) count.innerText = String(candidates.length);
    if (candidates.length === 0) {
      list.innerHTML = `<div class="learning-empty">No pending candidates. A correction is promoted after ${this.escapeHtml(String(minObs))} consistent observations in different contexts.</div>`;
      return;
    }
    list.innerHTML = candidates
      .map((c) => {
        const wrong = this.escapeHtml(c.wrong || "");
        const right = this.escapeHtml(c.right || "");
        const obs = Number(c.observations || 0);
        const conflict = !!c.conflict;
        return `
        <div class="learning-row ${conflict ? "conflict" : ""}" data-wrong="${wrong}" data-right="${right}">
          <div class="learning-pair">
            <span class="lr-wrong">${wrong}</span>
            <svg class="lr-arrow" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            <span class="lr-right">${right}</span>
          </div>
          <div class="learning-meta">
            <span class="lr-progress" title="observations">${obs}/${this.escapeHtml(String(minObs))}</span>
            ${conflict ? `<span class="lr-badge warn" title="Conflicting corrections seen">conflict</span>` : ""}
            <button class="mini-btn lr-accept" data-wrong="${wrong}" data-right="${right}" title="Accept now">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>
            </button>
            <button class="mini-btn danger lr-dismiss" data-wrong="${wrong}" data-right="${right}" title="Dismiss">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>
            </button>
          </div>
        </div>`;
      })
      .join("");
    list.querySelectorAll(".lr-accept").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/api/learning/candidates/accept", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ wrong: btn.getAttribute("data-wrong"), right: btn.getAttribute("data-right") }),
        });
        this.loadLearningSection();
      });
    });
    list.querySelectorAll(".lr-dismiss").forEach((btn) => {
      btn.addEventListener("click", () => this.confirmInline(btn, "Dismiss?", async () => {
        await fetch("/api/learning/candidates/dismiss", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ wrong: btn.getAttribute("data-wrong"), right: btn.getAttribute("data-right") }),
        });
        this.loadLearningSection();
      }));
    });
  }

  // Kelvra-styled inline confirm (no native confirm/alert). Swaps the button
  // for a short confirm/cancel pair; auto-reverts after a few seconds.
  confirmInline(btn, label, onConfirm) {
    const row = btn.closest(".learning-row");
    if (!row || row.querySelector(".inline-confirm")) return;
    const holder = document.createElement("span");
    holder.className = "inline-confirm";
    holder.innerHTML = `<span class="ic-label">${this.escapeHtml(label)}</span><button class="mini-btn danger ic-yes">Yes</button><button class="mini-btn ic-no">No</button>`;
    btn.style.display = "none";
    btn.parentElement.appendChild(holder);
    const cleanup = () => {
      holder.remove();
      btn.style.display = "";
    };
    const timer = setTimeout(cleanup, 5000);
    holder.querySelector(".ic-yes").addEventListener("click", async () => {
      clearTimeout(timer);
      cleanup();
      await onConfirm();
    });
    holder.querySelector(".ic-no").addEventListener("click", () => {
      clearTimeout(timer);
      cleanup();
    });
  }

  renderDictionaryViewTable(filterText = "", category = "all") {
    if (!this.dictTableBody) return;
    const words = Object.entries(this.dictionaryData || {});
    const fText = filterText.toLowerCase().trim();
    const fCat = category.toLowerCase().trim();

    const filtered = words.filter(([spk, rec]) => {
      const repl = typeof rec === "string" ? rec : (rec.replacement || "");
      const cat = typeof rec === "object" ? (rec.category || "custom") : "custom";
      const matchText = !fText || spk.toLowerCase().includes(fText) || repl.toLowerCase().includes(fText);
      const matchCat = fCat === "all" || cat.toLowerCase() === fCat;
      return matchText && matchCat;
    });

    if (filtered.length === 0) {
      this.dictTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-tertiary); padding: 24px;">No dictionary entries match filter</td></tr>`;
      return;
    }

    this.dictTableBody.innerHTML = filtered.map(([spk, rec]) => {
      const repl = typeof rec === "string" ? rec : (rec.replacement || "");
      const cat = typeof rec === "object" ? (rec.category || "tech") : "tech";
      return `
        <tr>
          <td><strong style="color:#F5F1EA;">${this.escapeHtml(spk)}</strong></td>
          <td style="color:var(--accent-coral); width: 24px;"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg></td>
          <td><code style="background: rgba(0,0,0,0.25); padding: 2px 7px; border-radius: 4px; font-family: var(--font-mono); color: #34D399;">${this.escapeHtml(repl)}</code></td>
          <td><span class="cat-badge">${this.escapeHtml(cat)}</span></td>
          <td><button class="mini-btn danger btn-del-word" data-word="${this.escapeHtml(spk)}" title="Delete"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button></td>
        </tr>
      `;
    }).join("");

    this.dictTableBody.querySelectorAll(".btn-del-word").forEach(btn => {
      btn.addEventListener("click", async () => {
        const word = btn.getAttribute("data-word");
        await this.deleteDictionaryWord(word);
        this.renderDictionaryViewTable(filterText, category);
      });
    });
  }

  async saveDictionaryWordPair() {
    const spoken = this.dictInputSpoken?.value.trim();
    const replacement = this.dictInputReplacement?.value.trim();
    const category = this.dictInputCategory?.value || "tech";
    if (!spoken || !replacement) {
      alert("Please enter both spoken phrase and written replacement.");
      return;
    }

    try {
      const formData = new FormData();
      formData.append("spoken", spoken);
      formData.append("replacement", replacement);
      formData.append("category", category);
      await fetch("/api/dictionary/add", { method: "POST", body: formData });
      this.dictionaryData[spoken.toLowerCase()] = { replacement, category };
      if (this.dictInputSpoken) this.dictInputSpoken.value = "";
      if (this.dictInputReplacement) this.dictInputReplacement.value = "";
      if (this.dictAddDrawer) this.dictAddDrawer.style.display = "none";
      this.renderDictionaryViewTable();
    } catch (e) {
      alert("Failed to save word pair: " + e.message);
    }
  }

  async deleteDictionaryWord(phrase) {
    try {
      await fetch(`/api/dictionary/${encodeURIComponent(phrase)}`, { method: "DELETE" });
      delete this.dictionaryData[phrase.toLowerCase()];
    } catch (e) {
      console.error("Failed to delete word:", e);
    }
  }

  filterDictionaryTable(text, category = "all") {
    this.renderDictionaryViewTable(text, category);
  }

  // --- SNIPPETS CONTROLLER ---
  async fetchSnippets() {
    try {
      const res = await fetch("/api/snippets");
      if (res.ok) {
        const data = await res.json();
        // GET /api/snippets returns the bare {trigger: expansion} map (the
        // mobile app reads it that way); older builds wrapped it in {snippets}.
        this.snippetsData = (data && typeof data.snippets === "object" && data.snippets) || data || {};
      }
    } catch (e) {
      console.warn("Failed to fetch snippets:", e);
    }
  }

  async loadSnippetsView() {
    await this.fetchSnippets();
    this.renderSnippetsGrid();
  }

  renderSnippetsGrid() {
    if (!this.snippetsGrid) return;
    const entries = Object.entries(this.snippetsData || {});
    if (entries.length === 0) {
      this.snippetsGrid.innerHTML = `<div style="grid-column: 1/-1; text-align: center; color: var(--text-tertiary); padding: 32px;">No voice snippets configured. Click "+ New Snippet" to add one!</div>`;
      return;
    }

    this.snippetsGrid.innerHTML = entries.map(([cue, content]) => `
      <div class="snippet-card">
        <div class="snippet-card-top">
          <span class="snippet-cue-badge">${this.escapeHtml(cue)}</span>
          <div style="display: flex; gap: 4px;">
            <button class="mini-tool-btn btn-copy-snip" data-cue="${this.escapeHtml(cue)}">Copy</button>
            <button class="mini-btn danger btn-del-snip" data-cue="${this.escapeHtml(cue)}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button>
          </div>
        </div>
        <div class="snippet-preview">${this.escapeHtml(content)}</div>
      </div>
    `).join("");

    this.snippetsGrid.querySelectorAll(".btn-copy-snip").forEach(btn => {
      btn.addEventListener("click", () => {
        const cue = btn.getAttribute("data-cue");
        if (this.snippetsData[cue]) {
          navigator.clipboard.writeText(this.snippetsData[cue]);
          btn.innerText = "Copied!";
          setTimeout(() => btn.innerText = "Copy", 1200);
        }
      });
    });

    this.snippetsGrid.querySelectorAll(".btn-del-snip").forEach(btn => {
      btn.addEventListener("click", async () => {
        const cue = btn.getAttribute("data-cue");
        await this.deleteSnippet(cue);
      });
    });
  }

  async saveSnippetEntry() {
    const cue = this.snippetCueInput?.value.trim();
    const content = this.snippetContentInput?.value.trim();
    if (!cue || !content) {
      alert("Please specify both a spoken trigger cue and template content.");
      return;
    }

    try {
      const res = await fetch("/api/snippets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trigger: cue, expansion: content }),
      });
      if (res.ok) {
        this.snippetsData[cue] = content;
        if (this.snippetCueInput) this.snippetCueInput.value = "";
        if (this.snippetContentInput) this.snippetContentInput.value = "";
        if (this.snippetDrawer) this.snippetDrawer.style.display = "none";
        this.renderSnippetsGrid();
      }
    } catch (e) {
      alert("Failed to save snippet: " + e.message);
    }
  }

  async deleteSnippet(cue) {
    try {
      await fetch(`/api/snippets/${encodeURIComponent(cue)}`, { method: "DELETE" });
      delete this.snippetsData[cue];
      this.renderSnippetsGrid();
    } catch (e) {
      console.error("Failed to delete snippet:", e);
    }
  }

  // --- STYLE CONTROLLER ---
  async loadStyleView() {
    try {
      const res = await fetch("/api/style/settings");
      if (res.ok) {
        const data = await res.json();
        this.activeTone = data.active_tone || "clean";
        this.selectStyleTone(this.activeTone);
        if (this.selectFillerAggressiveness) this.selectFillerAggressiveness.value = data.filler_filter || "full";
        if (this.checkPreserveJargon) this.checkPreserveJargon.checked = data.preserve_jargon !== false;
        if (this.checkAutoPunctuate) this.checkAutoPunctuate.checked = data.auto_punctuate !== false;
      }
    } catch (e) {
      console.warn("Failed to load style settings:", e);
    }
  }

  selectStyleTone(tone) {
    if (!tone) return;
    this.activeTone = tone;
    if (this.currentToneLabel) {
      this.currentToneLabel.innerText = `Tone: ${tone.charAt(0).toUpperCase() + tone.slice(1)}`;
    }
    this.tonesSelectionGrid?.querySelectorAll(".tone-card").forEach(card => {
      card.classList.toggle("active", card.getAttribute("data-tone") === tone);
    });
  }

  async saveStyleSettings() {
    const payload = {
      active_tone: this.activeTone,
      filler_filter: this.selectFillerAggressiveness?.value || "full",
      preserve_jargon: this.checkPreserveJargon ? this.checkPreserveJargon.checked : true,
      auto_punctuate: this.checkAutoPunctuate ? this.checkAutoPunctuate.checked : true,
    };
    try {
      await fetch("/api/style/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (this.btnSaveStyleSettings) {
        const orig = this.btnSaveStyleSettings.innerHTML;
        this.btnSaveStyleSettings.innerHTML = `<span>Saved!</span>`;
        setTimeout(() => this.btnSaveStyleSettings.innerHTML = orig, 1200);
      }
    } catch (e) {
      console.error("Failed to save style settings:", e);
    }
  }

  // --- TRANSFORMS CONTROLLER ---
  loadTransformsView() {
    if (this.transformSourceInput) {
      const words = (this.transformSourceInput.value.trim().match(/\S+/g) || []).length;
      if (this.transformSourceWords) this.transformSourceWords.innerText = `${words} words`;
    }
  }

  async executeTextTransform() {
    const text = this.transformSourceInput?.value.trim();
    if (!text) {
      alert("Please enter or dictate text to transform.");
      return;
    }

    if (this.btnExecuteTransform) {
      this.btnExecuteTransform.disabled = true;
      this.btnExecuteTransform.innerHTML = `<span>Transforming...</span>`;
    }

    try {
      const res = await fetch("/api/transforms/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, transform: this.activeTransform }),
      });

      if (res.ok) {
        const data = await res.json();
        if (this.transformResultBox) {
          this.transformResultBox.innerText = data.transformed;
        }
        const transWords = data.stats?.transformed_words || (data.transformed.match(/\S+/g) || []).length;
        if (this.transformResultWords) this.transformResultWords.innerText = `${transWords} words`;
        if (this.transformReductionBadge) {
          const red = data.stats?.reduction_pct || 0;
          this.transformReductionBadge.innerText = `${red}% reduction`;
        }
      }
    } catch (e) {
      alert("Transformation failed: " + e.message);
    } finally {
      if (this.btnExecuteTransform) {
        this.btnExecuteTransform.disabled = false;
        this.btnExecuteTransform.innerHTML = `<span>Run Transform <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg></span>`;
      }
    }
  }

  copyTransformResult() {
    const text = this.transformResultBox?.innerText;
    if (text) {
      navigator.clipboard.writeText(text);
      if (this.btnCopyTransformResult) {
        const orig = this.btnCopyTransformResult.innerHTML;
        this.btnCopyTransformResult.innerHTML = `<span>Copied!</span>`;
        setTimeout(() => this.btnCopyTransformResult.innerHTML = orig, 1200);
      }
    }
  }

  applyTransformToDictation() {
    const text = this.transformResultBox?.innerText;
    if (text) {
      this.commitTranscriptTurn(text);
      this.switchMainView("dictation");
    }
  }

  dictateIntoTransformInput() {
    this.transformSourceInput?.focus();
    this.toggleRecording();
  }

  // --- SCRATCHPAD CONTROLLER ---
  loadScratchpadView() {
    const saved = localStorage.getItem("kelvra_scratchpad_content") || "";
    if (this.scratchpadTextarea && !this.scratchpadTextarea.value) {
      this.scratchpadTextarea.value = saved;
    }
    this.updateScratchpadStats();
  }

  handleScratchpadInput() {
    const text = this.scratchpadTextarea?.value || "";
    localStorage.setItem("kelvra_scratchpad_content", text);
    this.updateScratchpadStats();
  }

  updateScratchpadStats() {
    const text = this.scratchpadTextarea?.value.trim() || "";
    const words = text ? (text.match(/\S+/g) || []).length : 0;
    const chars = text.length;
    const readMin = Math.ceil(words / 200);

    if (this.spWordsCount) this.spWordsCount.innerText = words.toLocaleString();
    if (this.spCharsCount) this.spCharsCount.innerText = chars.toLocaleString();
    if (this.spReadTime) this.spReadTime.innerText = `${readMin} min`;
  }

  copyScratchpad() {
    const text = this.scratchpadTextarea?.value || "";
    navigator.clipboard.writeText(text);
    if (this.btnScratchpadCopy) {
      const orig = this.btnScratchpadCopy.innerHTML;
      this.btnScratchpadCopy.innerHTML = `<span>Copied All!</span>`;
      setTimeout(() => this.btnScratchpadCopy.innerHTML = orig, 1200);
    }
  }

  exportScratchpadMarkdown() {
    const text = this.scratchpadTextarea?.value || "";
    const blob = new Blob([text], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `scratchpad-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  clearScratchpad() {
    if (confirm("Clear entire scratchpad canvas?")) {
      if (this.scratchpadTextarea) this.scratchpadTextarea.value = "";
      localStorage.removeItem("kelvra_scratchpad_content");
      this.updateScratchpadStats();
    }
  }

  toggleScratchpadDictation() {
    if (this.scratchpadRecording) {
      this.scratchpadRecording = false;
      this.stopRecording();
      if (this.btnScratchpadRecord) {
        this.btnScratchpadRecord.classList.remove("recording");
        if (this.scratchpadRecordLabel) this.scratchpadRecordLabel.innerText = "Voice Dictate";
      }
    } else {
      this.scratchpadRecording = true;
      if (this.btnScratchpadRecord) {
        this.btnScratchpadRecord.classList.add("recording");
        if (this.scratchpadRecordLabel) this.scratchpadRecordLabel.innerText = "Listening...";
      }
      this.startRecording();
    }
  }

  escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  window.echoScribeApp = new EchoScribeApp();
});
