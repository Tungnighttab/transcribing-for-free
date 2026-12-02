import { ModelArch, Transcriber } from "https://cdn.jsdelivr.net/npm/@moonshine-ai/moonshine-wasm@0.1.6/dist/index.js";

const LANGUAGES = {
  "en-US": { code: "en", arch: ModelArch.MediumStreaming },
  "en-GB": { code: "en", arch: ModelArch.MediumStreaming },
  "es-ES": { code: "es", arch: ModelArch.SmallStreaming },
  "de-DE": { code: "de", arch: ModelArch.SmallStreaming },
  "ja-JP": { code: "ja", arch: ModelArch.SmallStreaming, maxTokensPerSecond: "13" },
  "zh-CN": { code: "zh", arch: ModelArch.TinyStreaming, maxTokensPerSecond: "13" }
};

let transcriber;
let stream;
let loadQueue = Promise.resolve();
let loadedLanguage;
let latestLoadRequestId;
let started = false;

function sendStatus(message) {
  self.postMessage({ type: "status", message });
}

function sendLine(line) {
  self.postMessage({
    type: "line",
    line: {
      id: line.id,
      text: line.text,
      startTime: line.startTime,
      isComplete: line.isComplete,
      speakerSpans: line.speakerSpans.map((span) => ({
        speakerIndex: span.speakerIndex,
        startChar: span.startChar,
        endChar: span.endChar
      }))
    }
  });
}

function loadModel(locale, requestId) {
  const config = LANGUAGES[locale];
  const operation = loadQueue.then(async () => {
    if (!config) throw new Error("Live transcription is not available for this language.");
    if (loadedLanguage === locale && transcriber) {
      self.postMessage({ type: "ready", language: locale, requestId });
      return;
    }
    if (transcriber) {
      transcriber.close();
      transcriber = undefined;
      loadedLanguage = undefined;
    }
    sendStatus("Loading the on-device streaming model and speaker detection…");
    const options = { identify_speakers: "true" };
    if (config.maxTokensPerSecond) {
      options.max_tokens_per_second = config.maxTokensPerSecond;
    }
    transcriber = await Transcriber.load({
      language: config.code,
      modelArch: config.arch,
      options,
      onProgress: (loaded, total, file) => {
        const progress = total ? ` (${Math.round(loaded / total * 100)}%)` : "";
        sendStatus(`Downloading ${file}${progress}`);
      }
    });
    loadedLanguage = locale;
    if (requestId === latestLoadRequestId) {
      self.postMessage({ type: "ready", language: locale, requestId });
    }
  });
  loadQueue = operation.catch(() => undefined);
  return operation;
}

function startStream() {
  if (!transcriber || started) return;
  stream = transcriber.createStream();
  stream.addListener({
    onLineStarted: (event) => sendLine(event.line),
    onLineTextChanged: (event) => sendLine(event.line),
    onLineUpdated: (event) => sendLine(event.line),
    onLineSpeakersChanged: (event) => sendLine(event.line),
    onLineCompleted: (event) => sendLine(event.line),
    onError: (event) => self.postMessage({
      type: "error",
      message: `Streaming transcription failed: ${event.error.message}`
    })
  });
  stream.start();
  started = true;
}

function stopStream() {
  if (!stream) {
    started = false;
    return;
  }
  const activeStream = stream;
  stream = undefined;
  started = false;
  try {
    activeStream.stop();
  } finally {
    activeStream.close();
  }
}

self.addEventListener("message", async (event) => {
  const { type, data } = event.data;
  try {
    if (type === "load") {
      latestLoadRequestId = data.requestId;
      await loadModel(data.language, data.requestId);
    } else if (type === "start") {
      startStream();
    } else if (type === "audio" && started) {
      stream.addAudio(data, 16000);
      stream.transcribe();
    } else if (type === "stop" && started) {
      stopStream();
      self.postMessage({ type: "stopped" });
    }
  } catch (error) {
    if (type !== "load") {
      try {
        stopStream();
      } catch {
        stream = undefined;
        started = false;
      }
    }
    self.postMessage({
      type: "error",
      requestId: type === "load" ? data.requestId : undefined,
      message: `Could not ${type === "load" ? "load the streaming model" : "transcribe audio"}: ${error.message}`
    });
  }
});
