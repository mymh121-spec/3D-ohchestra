import { Builder } from 'flatbuffers';
import type { LayersModel } from '@tensorflow/tfjs';
import { GESTURE_FEATURE_SIZE, GESTURE_MODEL_LABELS, GESTURE_SEQUENCE_LENGTH } from './gestureModelFeatures';

// TFLite FlatBuffers schema constants (tensorflow/compiler/mlir/lite/schema/schema.fbs, TFL3).
const CONV = { code: 3, options: 1 };
const POOL = { code: 1, options: 5 };
const DENSE = { code: 9, options: 8 };
const SOFTMAX = { code: 25, options: 9 };
const RESHAPE = { code: 22, options: 17 };

const TENSOR_FLOAT32 = 0;
const TENSOR_INT32 = 2;

const ACTIVATION_NONE = 0;
const ACTIVATION_RELU = 1;

const PADDING_SAME = 0;
const PADDING_VALID = 1;

type LayerConfig = Record<string, unknown>;

function readScalar(value: unknown, fallback = 1): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (Array.isArray(value) && typeof value[0] === 'number' && Number.isFinite(value[0])) return value[0];
  return fallback;
}

function readString(value: unknown, fallback: string): string {
  return typeof value === 'string' ? value.toLowerCase() : fallback;
}

function readActivation(config: LayerConfig): string {
  return readString(config.activation, 'linear');
}

export function exportTcn(model: LayersModel): Uint8Array {
  const b = new Builder(192 * 1024);
  const vector = (values: number[], offsets = false) => {
    b.startVector(4, values.length, 4);
    for (let i = values.length - 1; i >= 0; i -= 1) {
      if (offsets) b.addOffset(values[i]);
      else b.addInt32(values[i]);
    }
    return b.endVector();
  };
  const field = (slot: number, offset: number) => b.addFieldOffset(slot, offset, 0);
  const tensors: number[] = [];
  const codes: number[] = [];
  const operators: number[] = [];

  b.startObject(1);
  const buffers = [b.endObject()]; // runtime tensors use empty buffer 0

  function tensor(
    name: string,
    dims: number[],
    data?: Float32Array | Int32Array,
    tensorType = TENSOR_FLOAT32,
  ) {
    let buffer = 0;
    if (data) {
      if (data instanceof Float32Array && !data.every(Number.isFinite)) {
        throw new Error('모델에 유효하지 않은 가중치가 있습니다');
      }
      b.prep(16, data.byteLength);
      const bytes = b.createByteVector(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      b.startObject(1);
      field(0, bytes);
      buffer = buffers.push(b.endObject()) - 1;
    }
    const shape = vector(dims);
    const title = b.createString(name);
    b.startObject(4);
    field(0, shape);
    b.addFieldInt8(1, tensorType, TENSOR_FLOAT32);
    b.addFieldInt32(2, buffer, 0);
    field(3, title);
    return tensors.push(b.endObject()) - 1;
  }

  function op(type: typeof CONV, inputs: number[], output: number, options: number, version = 1) {
    b.startObject(4);
    b.addFieldInt8(0, type.code, 0);
    b.addFieldInt32(2, version, 1);
    b.addFieldInt32(3, type.code, 0);
    const index = codes.push(b.endObject()) - 1;
    const src = vector(inputs);
    const dst = vector([output]);
    b.startObject(5);
    b.addFieldInt32(0, index, 0);
    field(1, src);
    field(2, dst);
    b.addFieldInt8(3, type.options, 0);
    field(4, options);
    operators.push(b.endObject());
  }

  let frames = GESTURE_SEQUENCE_LENGTH;
  let channels = GESTURE_FEATURE_SIZE;
  let isSpatial = true;
  const input = tensor('gesture', [1, 1, frames, channels]);
  let previous = input;
  let layerIndex = 0;
  let hasSoftmax = false;

  for (const layer of model.layers) {
    const className = layer.getClassName();
    const config = layer.getConfig() as LayerConfig;

    if (className === 'Dropout' || className === 'InputLayer') {
      continue;
    }

    if (className === 'Conv1D') {
      if (!isSpatial) throw new Error('Conv1D는 평탄화 이전에 위치해야 합니다');
      const weights = layer.getWeights();
      if (weights.length < 2) throw new Error('Conv1D 가중치 형식이 올바르지 않습니다');
      const [kernelTensor, biasTensor] = weights;
      const [width, inChannels, outChannels] = kernelTensor.shape;
      if (inChannels !== channels) {
        throw new Error(`Conv1D 입력 채널 불일치 (${inChannels} !== ${channels})`);
      }
      const stride = readScalar(config.strides, 1);
      const dilation = readScalar(config.dilationRate, 1);
      const paddingMode = readString(config.padding, 'same') === 'valid'
        ? PADDING_VALID
        : PADDING_SAME;
      const activation = readActivation(config);
      const fusedAct = activation === 'relu' ? ACTIVATION_RELU : ACTIVATION_NONE;
      if (activation !== 'relu' && activation !== 'linear') {
        throw new Error(`지원하지 않는 Conv1D 활성화 함수: ${activation}`);
      }

      const raw = kernelTensor.dataSync();
      const packed = new Float32Array(raw.length);
      const inner = width * channels;
      for (let i = 0; i < inner; i += 1) {
        for (let j = 0; j < outChannels; j += 1) {
          packed[j * inner + i] = raw[i * outChannels + j];
        }
      }

      const effectiveKernel = (width - 1) * dilation + 1;
      const outFrames = paddingMode === PADDING_SAME
        ? Math.ceil(frames / stride)
        : Math.floor((frames - effectiveKernel) / stride) + 1;

      const kernel = tensor(`kernel${layerIndex}`, [outChannels, 1, width, channels], packed);
      const bias = tensor(`bias${layerIndex}`, [outChannels], Float32Array.from(biasTensor.dataSync()));
      const out = tensor(`conv${layerIndex}`, [1, 1, outFrames, outChannels]);

      b.startObject(6);
      b.addFieldInt8(0, paddingMode, 0);
      b.addFieldInt32(1, stride, 0);
      b.addFieldInt32(2, 1, 0);
      b.addFieldInt8(3, fusedAct, 0);
      b.addFieldInt32(4, dilation, 1);
      b.addFieldInt32(5, 1, 1);
      const convVersion = dilation > 1 ? 2 : 1;
      op(CONV, [previous, kernel, bias], out, b.endObject(), convVersion);

      frames = outFrames;
      channels = outChannels;
      previous = out;
      layerIndex += 1;
      continue;
    }

    if (className === 'GlobalAveragePooling1D') {
      if (!isSpatial) throw new Error('GlobalAveragePooling1D 위치가 올바르지 않습니다');
      const out = tensor(`gap${layerIndex}`, [1, 1, 1, channels]);
      b.startObject(6);
      b.addFieldInt8(0, PADDING_VALID, 0);
      b.addFieldInt32(1, 1, 0);
      b.addFieldInt32(2, 1, 0);
      b.addFieldInt32(3, frames, 0);
      b.addFieldInt32(4, 1, 0);
      b.addFieldInt8(5, ACTIVATION_NONE, 0);
      op(POOL, [previous], out, b.endObject());
      frames = 1;
      previous = out;
      layerIndex += 1;
      continue;
    }

    if (className === 'AveragePooling1D') {
      if (!isSpatial) throw new Error('AveragePooling1D 위치가 올바르지 않습니다');
      const poolSize = readScalar(config.poolSize, 2);
      const stride = readScalar(config.strides, poolSize);
      const paddingMode = readString(config.padding, 'valid') === 'same'
        ? PADDING_SAME
        : PADDING_VALID;
      const outFrames = paddingMode === PADDING_SAME
        ? Math.ceil(frames / stride)
        : Math.floor((frames - poolSize) / stride) + 1;
      const out = tensor(`pool${layerIndex}`, [1, 1, outFrames, channels]);
      b.startObject(6);
      b.addFieldInt8(0, paddingMode, 0);
      b.addFieldInt32(1, stride, 0);
      b.addFieldInt32(2, 1, 0);
      b.addFieldInt32(3, poolSize, 0);
      b.addFieldInt32(4, 1, 0);
      b.addFieldInt8(5, ACTIVATION_NONE, 0);
      op(POOL, [previous], out, b.endObject());
      frames = outFrames;
      previous = out;
      layerIndex += 1;
      continue;
    }

    if (className === 'Flatten') {
      const flatSize = frames * channels;
      const shapeData = new Int32Array([1, flatSize]);
      const shapeTensor = tensor(`flatten_shape${layerIndex}`, [2], shapeData, TENSOR_INT32);
      const out = tensor(`flatten${layerIndex}`, [1, flatSize]);
      const newShapeVec = vector([1, flatSize]);
      b.startObject(1);
      field(0, newShapeVec);
      op(RESHAPE, [previous, shapeTensor], out, b.endObject());
      frames = 1;
      channels = flatSize;
      isSpatial = false;
      previous = out;
      layerIndex += 1;
      continue;
    }

    if (className === 'Dense') {
      const weights = layer.getWeights();
      if (weights.length < 2) throw new Error('Dense 가중치 형식이 올바르지 않습니다');
      const [kernelTensor, biasTensor] = weights;
      const [inUnits, outUnits] = kernelTensor.shape;
      if (inUnits !== frames * channels) {
        throw new Error(`Dense 입력 크기 불일치 (${inUnits} !== ${frames * channels})`);
      }

      if (isSpatial && frames > 1) {
        const flatSize = frames * channels;
        const shapeTensor = tensor(`dense_shape${layerIndex}`, [2], new Int32Array([1, flatSize]), TENSOR_INT32);
        const flatOut = tensor(`dense_flat${layerIndex}`, [1, flatSize]);
        const newShapeVec = vector([1, flatSize]);
        b.startObject(1);
        field(0, newShapeVec);
        op(RESHAPE, [previous, shapeTensor], flatOut, b.endObject());
        previous = flatOut;
        frames = 1;
        channels = flatSize;
        isSpatial = false;
      }

      const activation = readActivation(config);
      if (activation !== 'relu' && activation !== 'linear' && activation !== 'softmax') {
        throw new Error(`지원하지 않는 Dense 활성화 함수: ${activation}`);
      }
      const fusedAct = activation === 'relu' ? ACTIVATION_RELU : ACTIVATION_NONE;

      const raw = kernelTensor.dataSync();
      const packed = new Float32Array(raw.length);
      for (let i = 0; i < inUnits; i += 1) {
        for (let j = 0; j < outUnits; j += 1) {
          packed[j * inUnits + i] = raw[i * outUnits + j];
        }
      }

      const kernel = tensor(`dense_kernel${layerIndex}`, [outUnits, inUnits], packed);
      const bias = tensor(`dense_bias${layerIndex}`, [outUnits], Float32Array.from(biasTensor.dataSync()));
      const out = tensor(`dense${layerIndex}`, [1, outUnits]);
      b.startObject(1);
      b.addFieldInt8(0, fusedAct, 0);
      op(DENSE, [previous, kernel, bias], out, b.endObject());

      frames = 1;
      channels = outUnits;
      isSpatial = false;
      previous = out;

      if (activation === 'softmax') {
        const probs = tensor('probabilities', [1, outUnits]);
        b.startObject(1);
        b.addFieldFloat32(0, 1, 0);
        op(SOFTMAX, [previous], probs, b.endObject());
        previous = probs;
        hasSoftmax = true;
      }

      layerIndex += 1;
      continue;
    }

    throw new Error(`지원하지 않는 TCN 레이어입니다: ${className}`);
  }

  if (channels !== GESTURE_MODEL_LABELS.length || !hasSoftmax) {
    throw new Error('지원하지 않는 TCN 출력 구조입니다');
  }

  const graph = [
    vector(tensors, true),
    vector([input]),
    vector([previous]),
    vector(operators, true),
    b.createString('main'),
  ];
  b.startObject(5);
  graph.forEach((value, slot) => field(slot, value));
  const subgraphs = vector([b.endObject()], true);
  const opCodes = vector(codes, true);
  const storage = vector(buffers, true);
  const description = b.createString('Gesture Conductor: ' + GESTURE_MODEL_LABELS.join(','));

  b.startObject(5);
  b.addFieldInt32(0, 3, 0);
  field(1, opCodes);
  field(2, subgraphs);
  field(3, description);
  field(4, storage);
  b.finish(b.endObject(), 'TFL3');
  return b.asUint8Array().slice();
}
