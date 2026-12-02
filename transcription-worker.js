import {
  pipeline,
  AutoProcessor,
  AutoModelForAudioFrameClassification
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const SAMPLE_RATE = 16000;
const WINDOW_SAMPLES = SAMPLE_RATE * 1.5;
const OVERLAP_SAMPLES = SAMPLE_RATE / 2;
const MIN_FINAL_SAMPLES = SAMPLE_RATE / 2;
const ASR_MODEL = "onnx-community/whisper-base_timestamped";
const SPEAKER_MODEL = "onnx-community/pyannote-segmentation-3.0";

let models;
let loading;
let started = false;
let stopping = false;
let processing = false;
let language = "english";
let audioBlocks = [];
let bufferedSamples = 0;
let offsetSamples = 0;
let emittedThrough = 0;
let speakerNames = new Map();
let nextSpeakerNumber = 1;

function sendStatus(message) {
  self.postMessage({ type: "status", message });
}

function reportDownload() {
  sendStatus("Downloading Whisper and speaker-detection model files…");
}

async function supportsWebGPU() {
  if (!navigator.gpu) return false;
  try {
    return Boolean(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

async function loadModels() {
  if (loading) return loading;
  loading = (async () => {
    sendStatus("Loading transcription and speaker models…");
    const progress_callback = reportDownload;
    const device = await supportsWebGPU() ? "webgpu" : "wasm";
    let transcriber;

    if (device === "webgpu") {
      try {
        transcriber = await pipeline("automatic-speech-recognition", ASR_MODEL, {
          device,
          dtype: { encoder_model: "fp32", decoder_model_merged: "q4" },
          progress_callback
        });
      } catch {
        sendStatus("GPU acceleration is unavailable; loading Whisper on CPU…");
      }
    }

    if (!transcriber) {
      transcriber = await pipeline("automatic-speech-recognition", ASR_MODEL, {
        device: "wasm",
        dtype: "q8",
        progress_callback
      });
    }

    sendStatus("Loading speaker detection…");
    const processor = await AutoProcessor.from_pretrained(SPEAKER_MODEL, {
      progress_callback
    });
    const speakerModel = await AutoModelForAudioFrameClassification.from_pretrained(
      SPEAKER_MODEL,
      { device: "wasm", dtype: "fp32", progress_callback }
    );

    models = { transcriber, processor, speakerModel };
    self.postMessage({ type: "ready" });
    processAvailable();
  })();
  return loading;
}

function appendAudio(chunk) {
  if (!(chunk instanceof Float32Array) || chunk.length === 0) return;
  audioBlocks.push(chunk);
  bufferedSamples += chunk.length;
  processAvailable();
}

function peekAudio(length) {
  const result = new Float32Array(length);
  let written = 0;
  for (const block of audioBlocks) {
    const take = Math.min(block.length, length - written);
    result.set(block.subarray(0, take), written);
    written += take;
    if (written === length) break;
  }
  return result;
}

function discardAudio(length) {
  let remaining = length;
  while (remaining > 0 && audioBlocks.length > 0) {
    const first = audioBlocks[0];
    if (first.length <= remaining) {
      remaining -= first.length;
      audioBlocks.shift();
    } else {
      audioBlocks[0] = first.subarray(remaining);
      remaining = 0;
    }
  }
  const discarded = length - remaining;
  bufferedSamples -= discarded;
  offsetSamples += discarded;
}

function getSpeakerName(id) {
  if (!speakerNames.has(id)) {
    speakerNames.set(id, `Speaker ${nextSpeakerNumber}`);
    nextSpeakerNumber += 1;
  }
  return speakerNames.get(id);
}

function buildSpeakerSegments(rawSegments) {
  return rawSegments.map((segment) => ({
    start: segment.start,
    end: segment.end,
    name: getSpeakerName(models.speakerModel.config.id2label[segment.id] || segment.id)
  }));
}

function formatTranscriptChunks(chunks, speakerSegments, startSeconds, boundarySeconds, finalChunk) {
  const words = [];
  for (const chunk of chunks || []) {
    if (!Array.isArray(chunk.timestamp) || chunk.timestamp[0] == null || chunk.timestamp[1] == null) {
      continue;
    }
    const start = startSeconds + chunk.timestamp[0];
    const end = startSeconds + chunk.timestamp[1];
    const midpoint = (start + end) / 2;
    if (midpoint < emittedThrough - 0.05 || (!finalChunk && midpoint >= boundarySeconds)) continue;

    const localMidpoint = midpoint - startSeconds;
    const activeSpeakers = speakerSegments
      .filter((segment) => localMidpoint >= segment.start && localMidpoint <= segment.end)
      .map((segment) => segment.name);
    const uniqueSpeakers = [...new Set(activeSpeakers)];
    words.push({
      speaker: uniqueSpeakers.length ? uniqueSpeakers.join(" + ") : "Speaker unknown",
      text: chunk.text.trim(),
      start,
      end
    });
  }

  const grouped = [];
  for (const word of words) {
    const previous = grouped[grouped.length - 1];
    if (previous && previous.speaker === word.speaker) {
      previous.text = `${previous.text} ${word.text}`.trim();
      previous.end = word.end;
    } else {
      grouped.push({ ...word });
    }
  }
  return grouped;
}

function finishStream() {
  started = false;
  stopping = false;
  audioBlocks = [];
  bufferedSamples = 0;
  offsetSamples = 0;
  emittedThrough = 0;
  speakerNames = new Map();
  nextSpeakerNumber = 1;
  self.postMessage({ type: "stopped" });
}

async function processAvailable() {
  if (!started || processing || !models) return;
  if (!stopping && bufferedSamples < WINDOW_SAMPLES) return;
  if (stopping && bufferedSamples < MIN_FINAL_SAMPLES) {
    finishStream();
    return;
  }

  processing = true;
  const sampleCount = Math.min(bufferedSamples, WINDOW_SAMPLES);
  const audio = peekAudio(sampleCount);
  const consumeCount = sampleCount < WINDOW_SAMPLES
    ? sampleCount
    : WINDOW_SAMPLES - OVERLAP_SAMPLES;
  const startSeconds = offsetSamples / SAMPLE_RATE;
  const consumeBoundarySeconds = startSeconds + consumeCount / SAMPLE_RATE;
  const firstWindow = emittedThrough === 0;
  const boundarySeconds = firstWindow
    ? startSeconds + sampleCount / SAMPLE_RATE
    : consumeBoundarySeconds;
  const finalChunk = stopping && sampleCount < WINDOW_SAMPLES;

  self.postMessage({ type: "processing", message: "Transcribing live audio…" });
  try {
    const inputs = await models.processor(audio);
    const [transcription, diarization] = await Promise.all([
      models.transcriber(audio, {
        language,
        task: "transcribe",
        return_timestamps: "word"
      }),
      models.speakerModel(inputs)
    ]);
    const rawSpeakerSegments = models.processor
      .post_process_speaker_diarization(diarization.logits, audio.length)[0];
    const speakerSegments = buildSpeakerSegments(rawSpeakerSegments);
    const segments = formatTranscriptChunks(
      transcription.chunks,
      speakerSegments,
      startSeconds,
      boundarySeconds,
      finalChunk
    );

    if (segments.length > 0) {
      self.postMessage({ type: "transcript", segments });
    }
    emittedThrough = boundarySeconds;
  } catch (error) {
    self.postMessage({ type: "error", message: `Live transcription failed: ${error.message}` });
  } finally {
    discardAudio(consumeCount);
    processing = false;
    if (stopping && bufferedSamples < MIN_FINAL_SAMPLES) {
      finishStream();
    } else {
      processAvailable();
    }
  }
}

self.addEventListener("message", (event) => {
  const { type, data } = event.data;
  if (type === "load") {
    loadModels().catch((error) => {
      self.postMessage({ type: "error", message: `Could not load transcription models: ${error.message}` });
    });
  } else if (type === "start") {
    audioBlocks = [];
    bufferedSamples = 0;
    offsetSamples = 0;
    emittedThrough = 0;
    speakerNames = new Map();
    nextSpeakerNumber = 1;
    language = data.language || "english";
    stopping = false;
    started = true;
    processAvailable();
  } else if (type === "audio") {
    appendAudio(data);
  } else if (type === "stop") {
    stopping = true;
    processAvailable();
  }
});
