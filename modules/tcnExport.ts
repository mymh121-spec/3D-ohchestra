import { Builder } from 'flatbuffers';
import type { LayersModel } from '@tensorflow/tfjs';
import { GESTURE_FEATURE_SIZE, GESTURE_MODEL_LABELS, GESTURE_SEQUENCE_LENGTH } from './gestureModelFeatures';

// Minimal writer for the two supported Gesture Conductor TCNs only.
// Slot and enum numbers: tensorflow/compiler/mlir/lite/schema/schema.fbs (TFL3).
const CONV = { code: 3, options: 1 };
const POOL = { code: 1, options: 5 };
const DENSE = { code: 9, options: 8 };
const SOFTMAX = { code: 25, options: 9 };

export function exportTcn(model: LayersModel): Uint8Array {
  const b = new Builder(128 * 1024);
  const vector = (values: number[], offsets = false) => {
    b.startVector(4, values.length, 4);
    for (let i = values.length - 1; i >= 0; i--) {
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
  function tensor(name: string, dims: number[], data?: Float32Array) {
    let buffer = 0;
    if (data) {
      if (!data.every(Number.isFinite)) throw new Error('모델에 유효하지 않은 가중치가 있습니다');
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
  const frames = GESTURE_SEQUENCE_LENGTH;
  const classes = GESTURE_MODEL_LABELS.length;
  const weights = model.getWeights();
  const shapes = weights.map((w) => w.shape.join('x')).join(',');
  const legacy = shapes === '5x66x48,48,3x48x64,64,64x64,64,64x9,9';
  if (!legacy && shapes !== '5x66x24,24,5x24x32,32,32x32,32,32x9,9') {
    throw new Error('지원하지 않는 TCN 구조입니다');
  }
  // A temporal kernel [time,in,out] is a spatial filter [out,1,time,in].
  // Dense kernels [in,out] undergo the same last-axis to first-axis move.
  let channels = GESTURE_FEATURE_SIZE;
  const input = tensor('gesture', [1, 1, frames, channels]);
  let previous = input;
  for (let layer = 0; layer < 4; layer++) {
    const conv = layer < 2;
    const width = conv ? weights[2 * layer].shape[0] : 1;
    const units = weights[2 * layer + 1].shape[0];
    const raw = weights[2 * layer].dataSync();
    const packed = new Float32Array(raw.length);
    const inner = width * channels;
    for (let i = 0; i < inner; i++) {
      for (let j = 0; j < units; j++) packed[j * inner + i] = raw[i * units + j];
    }
    const kernel = tensor('kernel' + layer, conv ? [units, 1, width, channels] : [units, channels], packed);
    const bias = tensor('bias' + layer, [units], Float32Array.from(weights[2 * layer + 1].dataSync()));
    const out = tensor('layer' + layer, conv ? [1, 1, frames, units] : [1, units]);
    if (conv) {
      const dilation = legacy && layer === 1 ? 2 : 1;
      b.startObject(6); // SAME padding, unit stride, fused ReLU
      b.addFieldInt32(1, 1, 0);
      b.addFieldInt32(2, 1, 0);
      b.addFieldInt8(3, 1, 0);
      b.addFieldInt32(4, dilation, 1);
      op(CONV, [previous, kernel, bias], out, b.endObject(), dilation);
    } else {
      b.startObject(1);
      b.addFieldInt8(0, layer === 2 ? 1 : 0, 0);
      op(DENSE, [previous, kernel, bias], out, b.endObject());
    }
    channels = units;
    previous = out;
    if (layer === 1) {
      previous = tensor('average', [1, 1, 1, units]);
      b.startObject(6);
      b.addFieldInt8(0, 1, 0); // VALID
      b.addFieldInt32(1, 1, 0);
      b.addFieldInt32(2, 1, 0);
      b.addFieldInt32(3, frames, 0);
      b.addFieldInt32(4, 1, 0);
      op(POOL, [out], previous, b.endObject());
    }
  }
  const output = tensor('probabilities', [1, classes]);
  b.startObject(1);
  b.addFieldFloat32(0, 1, 0);
  op(SOFTMAX, [previous], output, b.endObject());
  const graph = [vector(tensors, true), vector([input]), vector([output]), vector(operators, true), b.createString('main')];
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
