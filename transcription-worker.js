import { ModelArch, Transcriber } from "https://cdn.jsdelivr.net/npm/@moonshine-ai/moonshine-wasm@0.1.6/dist/index.js";

const LANGUAGES = {
  "en-US": { code: "en", whisperLanguage: "english", arch: ModelArch.MediumStreaming },
  "en-GB": { code: "en", whisperLanguage: "english", arch: ModelArch.MediumStreaming },
  "es-ES": { code: "es", whisperLanguage: "spanish", arch: ModelArch.SmallStreaming },
  "de-DE": { code: "de", whisperLanguage: "german", arch: ModelArch.SmallStreaming },
  "ja-JP": { code: "ja", whisperLanguage: "japanese", arch: ModelArch.SmallStreaming, maxTokensPerSecond: "13" },
  "zh-CN": { code: "zh", whisperLanguage: "chinese", arch: ModelArch.TinyStreaming, maxTokensPerSecond: "13" }
};

let transcriber;
let stream;
let whisperTranscriber;
let whisperLoading;
let lastWhisperProgressKey = "";
let loadQueue = Promise.resolve();
let loadedLanguage;
let latestLoadRequestId;
let started = false;
let capturedAudio = [];
let capturedSampleCount = 0;

function sendStatus(message) {
  self.postMessage({ type: "status", message });
}

function sendLine(line) {
  const speakerSpans = line.speakerSpans.map((span) => ({
    speakerIndex: span.speakerIndex,
    startChar: span.startChar,
    endChar: span.endChar,
    startTime: span.startTime,
    duration: span.duration
  }));
  self.postMessage({
    type: "line",
    line: {
      id: line.id,
      text: line.text,
      startTime: line.startTime,
      isComplete: line.isComplete,
      duration: line.duration,
      speakerSpans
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
  capturedAudio = [];
  capturedSampleCount = 0;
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

async function loadWhisper() {
  if (whisperTranscriber) return whisperTranscriber;
  if (!whisperLoading) {
    whisperLoading = (async () => {
      sendStatus("Loading the on-device Whisper Small model for final correction…");
      const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
      lastWhisperProgressKey = "";
      whisperTranscriber = await pipeline(
        "automatic-speech-recognition",
        "onnx-community/whisper-small",
        {
          device: "wasm",
          dtype: "q8",
          progress_callback: (progress) => {
            if (progress?.status === "progress" && Number.isFinite(progress.progress)) {
              const file = typeof progress.file === "string"
                ? progress.file.split("/").pop()
                : "model files";
              const percent = Math.round(progress.progress);
              const progressKey = `${file}:${percent}`;
              if (progressKey === lastWhisperProgressKey) return;
              lastWhisperProgressKey = progressKey;
              sendStatus(`Downloading Whisper Small ${file} (${percent}%)…`);
            }
          }
        }
      );
    })();
  }
  try {
    await whisperLoading;
    return whisperTranscriber;
  } finally {
    whisperLoading = undefined;
  }
}

async function refineTranscript() {
  if (capturedSampleCount === 0) {
    self.postMessage({
      type: "refinement-skipped",
      message: "No microphone audio was captured; the live transcript was kept."
    });
    self.postMessage({ type: "stopped" });
    return;
  }

  try {
    const audio = new Float32Array(capturedSampleCount);
    let offset = 0;
    for (const chunk of capturedAudio) {
      audio.set(chunk, offset);
      offset += chunk.length;
    }
    capturedAudio = [];
    capturedSampleCount = 0;

    sendStatus("Correcting the final transcript with Whisper Small…");
    const config = LANGUAGES[loadedLanguage];
    const whisper = await loadWhisper();
    const result = await whisper(audio, {
      language: config.whisperLanguage,
      task: "transcribe",
      return_timestamps: "word",
      chunk_length_s: 30,
      stride_length_s: 5
    });
    const text = result.text.trim();
    if (!text) throw new Error("Whisper returned an empty transcript.");
    const chunks = (result.chunks || []).map((chunk) => ({
      text: chunk.text,
      timestamp: chunk.timestamp
    }));
    self.postMessage({
      type: "final-transcript",
      text,
      chunks
    });
  } catch (error) {
    self.postMessage({
      type: "refinement-error",
      message: `Whisper correction failed; keeping the live transcript. ${error?.message || String(error)}`
    });
  } finally {
    capturedAudio = [];
    capturedSampleCount = 0;
    self.postMessage({ type: "stopped" });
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
      capturedAudio.push(data);
      capturedSampleCount += data.length;
      stream.addAudio(data, 16000);
      stream.transcribe();
    } else if (type === "stop" && started) {
      stopStream();
      await refineTranscript();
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
