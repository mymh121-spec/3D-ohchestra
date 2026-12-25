import type { LayersModel, Tensor } from '@tensorflow/tfjs';
import type { LiteGesture } from './liteGesture';
import {
  GESTURE_FEATURE_SIZE,
  GESTURE_MODEL_LABELS,
  GESTURE_SEQUENCE_LENGTH,
  GestureSequenceBuffer,
  type GestureModelLabel,
  type GestureModelPrediction,
} from './gestureModelFeatures';

export type InferenceEngine = 'tfjs' | 'wasm' | 'webgpu';
export type InferenceReport = {
  engine: InferenceEngine;
  size: number;
  tfMs: number;
  liteMs: number;
  maxDelta: number;
};

export const MIN_GESTURE_SAMPLES_PER_LABEL = 5;
export const GESTURE_MODEL_URL = 'indexeddb://gesture-command-tcn-v2';
const LEGACY_MODEL_URL = 'indexeddb://gesture-command-tcn-v1';

export type GestureSampleCounts = Record<GestureModelLabel, number>;

export type GestureTrainingProgress = {
  epoch: number;
  epochs: number;
  accuracy: number;
  trainAccuracy: number;
  loss: number;
};

export type GestureTrainingResult = {
  accuracy: number;
  trainAccuracy: number;
  loss: number;
  sampleCount: number;
  validationCount: number;
  sessionSeparated: boolean;
};

export type StoredGestureSample = {
  id?: number;
  label: GestureModelLabel;
  values: Float32Array;
  createdAt: number;
  sessionId?: string;
};

export type ExportedGestureDataset = {
  version: 1;
  exportedAt: string;
  sequenceLength: number;
  featureSize: number;
  samples: Array<{
    label: GestureModelLabel;
    frames: number[][];
    createdAt: number;
    sessionId?: string;
  }>;
};

export type TensorFlow = typeof import('@tensorflow/tfjs');

const DATA_DB_NAME = 'gesture-conductor-training-v1';
const DATA_STORE_NAME = 'samples';
const LABEL_SET = new Set<string>(GESTURE_MODEL_LABELS);
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

export function emptyGestureSampleCounts(): GestureSampleCounts {
  return Object.fromEntries(GESTURE_MODEL_LABELS.map((label) => [label, 0])) as GestureSampleCounts;
}

export function validateGestureSequence(sequence: number[][]) {
  return sequence.length === GESTURE_SEQUENCE_LENGTH
    && sequence.every((frame) => frame.length === GESTURE_FEATURE_SIZE && frame.every(Number.isFinite));
}

export function augmentGestureSequence(
  values: Float32Array,
  rng: () => number = Math.random,
): Float32Array {
  const out = new Float32Array(values.length);
  const shift = Math.floor(rng() * 5) - 2; // -2..+2 frames
  const scale = 0.94 + rng() * 0.12;
  const offsetX = (rng() - 0.5) * 0.08;
  const offsetY = (rng() - 0.5) * 0.08;
  const offsetZ = (rng() - 0.5) * 0.06;

  for (let t = 0; t < GESTURE_SEQUENCE_LENGTH; t += 1) {
    const srcT = Math.min(GESTURE_SEQUENCE_LENGTH - 1, Math.max(0, t - shift));
    const srcBase = srcT * GESTURE_FEATURE_SIZE;
    const dstBase = t * GESTURE_FEATURE_SIZE;

    for (let j = 0; j < 63; j += 1) {
      const noise = (rng() + rng() - 1) * 0.015;
      out[dstBase + j] = clamp(values[srcBase + j] * scale + noise, -1, 1);
    }
    out[dstBase + 63] = clamp(values[srcBase + 63] + offsetX, -1, 1);
    out[dstBase + 64] = clamp(values[srcBase + 64] + offsetY, -1, 1);
    out[dstBase + 65] = clamp(values[srcBase + 65] + offsetZ, 0, 1);
  }
  return out;
}

export function splitTrainValidation<T extends { label: GestureModelLabel; sessionId?: string; createdAt: number }>(
  samples: T[],
  valRatio = 0.2,
): { train: T[]; validation: T[]; sessionSeparated: boolean } {
  const train: T[] = [];
  const validation: T[] = [];
  let separatedLabels = 0;
  let activeLabels = 0;

  for (const label of GESTURE_MODEL_LABELS) {
    const group = samples
      .filter((sample) => sample.label === label)
      .sort((a, b) => a.createdAt - b.createdAt);
    if (!group.length) continue;
    activeLabels += 1;

    const targetVal = Math.max(1, Math.min(group.length - 1, Math.round(group.length * valRatio)));
    const bySession = new Map<string, T[]>();
    for (const item of group) {
      const key = item.sessionId ?? 'default';
      const bucket = bySession.get(key) ?? [];
      bucket.push(item);
      bySession.set(key, bucket);
    }

    if (bySession.size >= 2) {
      // Hold out the most recent session(s) first so same-session frames do not leak across splits.
      const sessionBuckets = [...bySession.values()].sort(
        (a, b) => (a.at(-1)?.createdAt ?? 0) - (b.at(-1)?.createdAt ?? 0),
      );
      const labelVal: T[] = [];
      const labelTrain: T[] = [];
      for (let i = sessionBuckets.length - 1; i >= 0; i -= 1) {
        const bucket = sessionBuckets[i];
        if (labelVal.length < targetVal && labelTrain.length + i > 0) {
          labelVal.push(...bucket);
        } else {
          labelTrain.push(...bucket);
        }
      }
      if (labelTrain.length > 0 && labelVal.length > 0) {
        separatedLabels += 1;
        train.push(...labelTrain);
        validation.push(...labelVal);
        continue;
      }
    }

    // Single-session fallback: hold out the contiguous tail block rather than random adjacent frames.
    train.push(...group.slice(0, group.length - targetVal));
    validation.push(...group.slice(group.length - targetVal));
  }

  return {
    train,
    validation,
    sessionSeparated: activeLabels > 0 && separatedLabels === activeLabels,
  };
}

export function createGestureCommandTcn(tf: TensorFlow) {
  const model = tf.sequential();
  model.add(tf.layers.conv1d({
    inputShape: [GESTURE_SEQUENCE_LENGTH, GESTURE_FEATURE_SIZE],
    filters: 24,
    kernelSize: 5,
    padding: 'same',
    activation: 'relu',
  }));
  // Keep the five-frame receptive field without dilated conv2d backprop issues.
  model.add(tf.layers.conv1d({ filters: 32, kernelSize: 5, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.2 }));
  // Preserve 4 ordered temporal quarters instead of collapsing the timeline with GlobalAveragePooling1D.
  model.add(tf.layers.averagePooling1d({ poolSize: 6, strides: 6, padding: 'valid' }));
  model.add(tf.layers.flatten({}));
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.2 }));
  model.add(tf.layers.dense({ units: GESTURE_MODEL_LABELS.length, activation: 'softmax' }));
  model.compile({ optimizer: tf.train.adam(0.001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  return model;
}

function unflattenSequence(values: Float32Array): number[][] {
  const frames: number[][] = [];
  for (let t = 0; t < GESTURE_SEQUENCE_LENGTH; t += 1) {
    const start = t * GESTURE_FEATURE_SIZE;
    frames.push(Array.from(values.subarray(start, start + GESTURE_FEATURE_SIZE)));
  }
  return frames;
}

class GestureDatasetStore {
  private database: IDBDatabase | null = null;

  async add(label: GestureModelLabel, sequence: number[][], sessionId?: string, createdAt = Date.now()) {
    if (!validateGestureSequence(sequence)) throw new Error('제스처 시퀀스 형식이 올바르지 않습니다');
    const values = new Float32Array(GESTURE_SEQUENCE_LENGTH * GESTURE_FEATURE_SIZE);
    sequence.forEach((frame, index) => values.set(frame, index * GESTURE_FEATURE_SIZE));
    const database = await this.open();
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(DATA_STORE_NAME, 'readwrite');
      transaction.objectStore(DATA_STORE_NAME).add({
        label,
        values,
        createdAt,
        sessionId,
      } satisfies StoredGestureSample);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  }

  async deleteLatest(label: GestureModelLabel): Promise<boolean> {
    const samples = (await this.list())
      .filter((sample) => sample.label === label && typeof sample.id === 'number')
      .sort((a, b) => b.createdAt - a.createdAt || (b.id ?? 0) - (a.id ?? 0));
    const latest = samples[0];
    if (!latest || typeof latest.id !== 'number') return false;
    const database = await this.open();
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(DATA_STORE_NAME, 'readwrite');
      transaction.objectStore(DATA_STORE_NAME).delete(latest.id!);
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
    return true;
  }

  async list(): Promise<StoredGestureSample[]> {
    const database = await this.open();
    return new Promise((resolve, reject) => {
      const request = database.transaction(DATA_STORE_NAME).objectStore(DATA_STORE_NAME).getAll();
      request.onsuccess = () => resolve((request.result as StoredGestureSample[]).map((sample) => ({
        ...sample,
        values: Float32Array.from(sample.values),
      })));
      request.onerror = () => reject(request.error);
    });
  }

  async counts() {
    const counts = emptyGestureSampleCounts();
    for (const sample of await this.list()) {
      if (LABEL_SET.has(sample.label)) counts[sample.label] += 1;
    }
    return counts;
  }

  async clear() {
    const database = await this.open();
    await new Promise<void>((resolve, reject) => {
      const transaction = database.transaction(DATA_STORE_NAME, 'readwrite');
      transaction.objectStore(DATA_STORE_NAME).clear();
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  }

  close() {
    this.database?.close();
    this.database = null;
  }

  private async open() {
    if (this.database) return this.database;
    if (!globalThis.indexedDB) throw new Error('이 브라우저는 IndexedDB를 지원하지 않습니다');
    this.database = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open(DATA_DB_NAME, 1);
      request.onupgradeneeded = () => {
        if (!request.result.objectStoreNames.contains(DATA_STORE_NAME)) {
          request.result.createObjectStore(DATA_STORE_NAME, { keyPath: 'id', autoIncrement: true });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    return this.database;
  }
}

export class GestureCommandModel {
  private lite: LiteGesture | null = null;
  private generation = 0;
  private sequenceId = 0;
  private predicting = false;
  private tf: TensorFlow | null = null;
  private model: LayersModel | null = null;
  private readonly sequenceBuffer = new GestureSequenceBuffer();
  private readonly dataset = new GestureDatasetStore();
  private readonly sessionId = `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  private frameIndex = 0;
  private initializing: Promise<boolean> | null = null;

  get hasModel() {
    return this.model !== null;
  }

  get engine(): InferenceEngine {
    return this.lite?.backend ?? 'tfjs';
  }

  private tfPredict(values: Float32Array): Float32Array {
    const tf = this.tf!;
    return tf.tidy(() => {
      const input = tf.tensor3d(values, [1, GESTURE_SEQUENCE_LENGTH, GESTURE_FEATURE_SIZE]);
      const output = this.model!.predict(input);
      const tensor = (Array.isArray(output) ? output[0] : output) as Tensor;
      return Float32Array.from(tensor.dataSync());
    });
  }

  async exportLite() {
    const { exportTcn } = await import('./tcnExport');
    if (!this.model) throw new Error('저장된 학습 모델이 없습니다');
    return exportTcn(this.model);
  }

  selectTf() {
    this.generation += 1;
    this.resetSequence();
    this.lite?.dispose();
    this.lite = null;
  }

  async selectLite(target: 'webgpu' | 'wasm'): Promise<InferenceReport> {
    this.selectTf();
    const id = this.generation;
    const bytes = await this.exportLite();
    const { LiteGesture } = await import('./liteGesture');
    const candidate = await LiteGesture.open(bytes, target);
    try {
      const samples = await this.dataset.list();
      let tfMs = 0;
      let liteMs = 0;
      let maxDelta = 0;
      const probe = Float32Array.from(
        { length: GESTURE_SEQUENCE_LENGTH * GESTURE_FEATURE_SIZE },
        (_, i) => Math.sin(i * 0.19),
      );
      for (let i = -1; i < 8; i += 1) {
        if (id !== this.generation) throw new Error('모델이 변경되었습니다');
        const values = samples[i]?.values ?? probe;
        const start = performance.now();
        const reference = this.tfPredict(values);
        const middle = performance.now();
        const output = await candidate.predict(values);
        if (i >= 0) {
          tfMs += (middle - start) / 8;
          liteMs += (performance.now() - middle) / 8;
        }
        if (output.length !== reference.length) throw new Error('출력 크기 불일치');
        reference.forEach((v, j) => { maxDelta = Math.max(maxDelta, Math.abs(output[j] - v)); });
        if (!Number.isFinite(maxDelta) || maxDelta > 0.001) throw new Error('확률 차이가 커서 전환하지 않았습니다');
      }
      if (id !== this.generation) throw new Error('모델이 변경되었습니다');
      this.lite = candidate;
      this.resetSequence();
      return { engine: this.engine, size: bytes.byteLength, tfMs, liteMs, maxDelta };
    } catch (error) {
      candidate.dispose();
      throw error;
    }
  }

  initialize() {
    if (this.initializing) return this.initializing;
    this.initializing = this.loadTensorFlow();
    return this.initializing;
  }

  async addSample(label: GestureModelLabel, sequence: number[][], sessionId = this.sessionId) {
    await this.dataset.add(label, sequence, sessionId);
    return this.dataset.counts();
  }

  async deleteLatestSample(label: GestureModelLabel) {
    await this.dataset.deleteLatest(label);
    return this.dataset.counts();
  }

  async exportDataset(): Promise<string> {
    const samples = await this.dataset.list();
    const payload: ExportedGestureDataset = {
      version: 1,
      exportedAt: new Date().toISOString(),
      sequenceLength: GESTURE_SEQUENCE_LENGTH,
      featureSize: GESTURE_FEATURE_SIZE,
      samples: samples.map((sample) => ({
        label: sample.label,
        frames: unflattenSequence(sample.values),
        createdAt: sample.createdAt,
        sessionId: sample.sessionId,
      })),
    };
    return JSON.stringify(payload, null, 2);
  }

  async importDataset(jsonText: string, mode: 'merge' | 'replace' = 'merge'): Promise<GestureSampleCounts> {
    let parsed: unknown;
    try {
      parsed = JSON.parse(jsonText);
    } catch {
      throw new Error('올바른 JSON 파일이 아닙니다');
    }
    if (
      !parsed ||
      typeof parsed !== 'object' ||
      !Array.isArray((parsed as Partial<ExportedGestureDataset>).samples)
    ) {
      throw new Error('데이터셋 형식이 올바르지 않습니다');
    }

    const entries = (parsed as ExportedGestureDataset).samples;
    const validEntries: Array<{
      label: GestureModelLabel;
      frames: number[][];
      createdAt: number;
      sessionId?: string;
    }> = [];

    for (const entry of entries) {
      if (
        !entry ||
        typeof entry !== 'object' ||
        typeof entry.label !== 'string' ||
        !LABEL_SET.has(entry.label) ||
        !Array.isArray(entry.frames) ||
        !validateGestureSequence(entry.frames)
      ) {
        throw new Error('손상되었거나 호환되지 않는 샘플이 포함되어 있습니다');
      }
      validEntries.push({
        label: entry.label,
        frames: entry.frames,
        createdAt: typeof entry.createdAt === 'number' && Number.isFinite(entry.createdAt)
          ? entry.createdAt
          : Date.now(),
        sessionId: typeof entry.sessionId === 'string' ? entry.sessionId : 'imported',
      });
    }

    if (mode === 'replace') await this.dataset.clear();
    for (const entry of validEntries) {
      await this.dataset.add(entry.label, entry.frames, entry.sessionId, entry.createdAt);
    }
    return this.dataset.counts();
  }

  getSampleCounts() {
    return this.dataset.counts();
  }

  async clearSamples() {
    await this.dataset.clear();
    return emptyGestureSampleCounts();
  }

  async train(onProgress?: (progress: GestureTrainingProgress) => void): Promise<GestureTrainingResult> {
    const tf = await this.requireTensorFlow();
    const samples = await this.dataset.list();
    const counts = emptyGestureSampleCounts();
    samples.forEach((sample) => {
      if (LABEL_SET.has(sample.label)) counts[sample.label] += 1;
    });
    const missing = GESTURE_MODEL_LABELS.filter((label) => counts[label] < MIN_GESTURE_SAMPLES_PER_LABEL);
    if (missing.length) throw new Error(`학습 샘플 부족: ${missing.join(', ')}`);

    const { train: rawTrain, validation, sessionSeparated } = splitTrainValidation(samples, 0.2);

    // Augment only the training split to improve robustness with small local sample counts.
    const copiesPerSample = rawTrain.length < 120 ? 2 : 1;
    const augmentedTrain: Array<{ label: GestureModelLabel; values: Float32Array }> = [];
    for (const sample of rawTrain) {
      augmentedTrain.push({ label: sample.label, values: sample.values });
      for (let copy = 0; copy < copiesPerSample; copy += 1) {
        augmentedTrain.push({ label: sample.label, values: augmentGestureSequence(sample.values) });
      }
    }

    for (let index = augmentedTrain.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [augmentedTrain[index], augmentedTrain[swapIndex]] = [augmentedTrain[swapIndex], augmentedTrain[index]];
    }

    const pack = (items: Array<{ label: GestureModelLabel; values: Float32Array }>) => {
      const xValues = new Float32Array(items.length * GESTURE_SEQUENCE_LENGTH * GESTURE_FEATURE_SIZE);
      items.forEach((item, index) => xValues.set(item.values, index * item.values.length));
      const xs = tf.tensor3d(xValues, [items.length, GESTURE_SEQUENCE_LENGTH, GESTURE_FEATURE_SIZE]);
      const labelIndices = tf.tensor1d(
        items.map((item) => GESTURE_MODEL_LABELS.indexOf(item.label)),
        'int32',
      );
      const ys = tf.oneHot(labelIndices, GESTURE_MODEL_LABELS.length);
      labelIndices.dispose();
      return { xs, ys };
    };

    const model = createGestureCommandTcn(tf);
    const trainTensors = pack(augmentedTrain);
    const valTensors = pack(validation);
    const epochs = 35;
    let lastValAccuracy = 0;
    let lastTrainAccuracy = 0;
    let lastLoss = Number.POSITIVE_INFINITY;

    try {
      await model.fit(trainTensors.xs, trainTensors.ys, {
        epochs,
        batchSize: Math.min(16, augmentedTrain.length),
        validationData: [valTensors.xs, valTensors.ys],
        shuffle: true,
        yieldEvery: 'epoch',
        callbacks: {
          onEpochEnd: async (epoch, logs = {}) => {
            lastTrainAccuracy = Number(logs.acc ?? logs.accuracy ?? 0);
            lastValAccuracy = Number(logs.val_acc ?? logs.val_accuracy ?? lastTrainAccuracy);
            lastLoss = Number(logs.val_loss ?? logs.loss ?? 0);
            onProgress?.({
              epoch: epoch + 1,
              epochs,
              accuracy: lastValAccuracy,
              trainAccuracy: lastTrainAccuracy,
              loss: lastLoss,
            });
            await tf.nextFrame();
          },
        },
      });
      await model.save(GESTURE_MODEL_URL);
      this.selectTf();
      this.model?.dispose();
      this.model = model;
      this.sequenceBuffer.reset();
      return {
        accuracy: lastValAccuracy,
        trainAccuracy: lastTrainAccuracy,
        loss: lastLoss,
        sampleCount: samples.length,
        validationCount: validation.length,
        sessionSeparated,
      };
    } catch (error) {
      model.dispose();
      throw error;
    } finally {
      trainTensors.xs.dispose();
      trainTensors.ys.dispose();
      valTensors.xs.dispose();
      valTensors.ys.dispose();
    }
  }

  async predictFrame(features: number[]): Promise<GestureModelPrediction | null> {
    if (!this.tf || !this.model || !this.sequenceBuffer.push(features)) return null;
    this.frameIndex += 1;
    // Stride of 2 cuts detection latency while keeping inference load lightweight.
    if (this.predicting || this.frameIndex % 2 !== 0) return null;
    const sequence = this.sequenceBuffer.snapshot();
    if (!sequence) return null;
    const id = this.sequenceId;
    this.predicting = true;
    try {
      const values = new Float32Array(sequence.flat());
      const probabilities = this.lite ? await this.lite.predict(values) : this.tfPredict(values);
      if (id !== this.sequenceId) return null;
      if (probabilities.length !== GESTURE_MODEL_LABELS.length || !probabilities.every(Number.isFinite)) {
        throw new Error('제스처 모델 출력 오류');
      }
      let bestIndex = 0;
      for (let index = 1; index < probabilities.length; index += 1) {
        if (probabilities[index] > probabilities[bestIndex]) bestIndex = index;
      }
      return { label: GESTURE_MODEL_LABELS[bestIndex], confidence: probabilities[bestIndex] };
    } catch (error) {
      if (id !== this.sequenceId) return null;
      this.selectTf();
      throw error;
    } finally {
      this.predicting = false;
    }
  }

  resetSequence() {
    this.sequenceId += 1;
    this.sequenceBuffer.reset();
    this.frameIndex = 0;
  }

  async clearModel() {
    this.selectTf();
    const tf = await this.requireTensorFlow();
    this.model?.dispose();
    this.model = null;
    this.resetSequence();
    for (const url of [GESTURE_MODEL_URL, LEGACY_MODEL_URL]) {
      try {
        await tf.io.removeModel(url);
      } catch {
        // No persisted model exists at this URL.
      }
    }
  }

  dispose() {
    this.selectTf();
    this.model?.dispose();
    this.model = null;
    this.initializing = null;
    this.dataset.close();
    this.resetSequence();
  }

  private async loadTensorFlow() {
    this.tf = await import('@tensorflow/tfjs');
    await this.tf.ready();
    for (const url of [GESTURE_MODEL_URL, LEGACY_MODEL_URL]) {
      try {
        this.model = await this.tf.loadLayersModel(url);
        break;
      } catch {
        this.model = null;
      }
    }
    return this.hasModel;
  }

  private async requireTensorFlow() {
    await this.initialize();
    if (!this.tf) throw new Error('TensorFlow.js 초기화에 실패했습니다');
    return this.tf;
  }
}
