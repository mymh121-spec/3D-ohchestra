import type { CompiledModel } from '@litertjs/core';
import { GESTURE_FEATURE_SIZE, GESTURE_SEQUENCE_LENGTH } from './gestureModelFeatures';

type Runtime = typeof import('@litertjs/core');
let ready: Promise<Runtime> | undefined;

async function runtime() {
  const api = await import('@litertjs/core');
  await api.loadLiteRt(new URL('/litert/', location.href).href);
  return api;
}

export class LiteGesture {
  private busy = false;
  private closed = false;

  private constructor(private api: Runtime, private model: CompiledModel, readonly backend: 'webgpu' | 'wasm') {}

  static async open(bytes: Uint8Array, target: 'webgpu' | 'wasm') {
    ready ??= runtime().catch((error) => { ready = undefined; throw error; });
    const api = await ready;
    if (target === 'webgpu' && !api.getWebGpuDevice()) {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error('WebGPU 장치를 사용할 수 없습니다');
      api.setWebGpuDevice(await adapter.requestDevice());
    }
    const model = await api.loadAndCompile(bytes, { accelerator: target });
    if (target === 'webgpu' && !model.isFullyAccelerated) {
      model.delete();
      throw new Error('전체 모델의 WebGPU 가속을 사용할 수 없습니다');
    }
    return new LiteGesture(api, model, target);
  }

  async predict(features: Float32Array) {
    if (this.closed || this.busy) throw new Error('LiteRT 사용 중단');
    const input = new this.api.Tensor(features, [1, 1, GESTURE_SEQUENCE_LENGTH, GESTURE_FEATURE_SIZE]);
    this.busy = true;
    try {
      const outputs = await this.model.run(input);
      try {
        const output = outputs[0];
        const cpu = output.accelerator === 'wasm' ? output : await output.copyTo('wasm');
        try {
          const values = cpu.toTypedArray();
          if (!(values instanceof Float32Array)) throw new Error('LiteRT 출력 형식 오류');
          return values.slice();
        } finally {
          if (cpu !== output) cpu.delete();
        }
      } finally {
        for (const output of outputs) output.delete();
      }
    } finally {
      input.delete();
      this.busy = false;
      if (this.closed) this.model.delete();
    }
  }

  dispose() {
    if (this.closed) return;
    this.closed = true;
    if (!this.busy) this.model.delete();
  }
}
