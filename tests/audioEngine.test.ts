import { afterEach, describe, expect, it, vi } from 'vitest';
import { AudioEngine } from '../modules/audioEngine';

class FakeAudioParam {
  value = 0;
  cancelled = 0;
  ramps: Array<{ value: number; now: number; tau: number }> = [];

  cancelScheduledValues() {
    this.cancelled += 1;
  }

  setTargetAtTime(value: number, now: number, tau: number) {
    this.value = value;
    this.ramps.push({ value, now, tau });
  }
}

class FakeNode {
  connect(dest: FakeNode) {
    return dest;
  }
  disconnect() {}
}

class FakeGainNode extends FakeNode {
  gain = new FakeAudioParam();
}

class FakeFilterNode extends FakeNode {
  type = 'lowshelf';
  frequency = new FakeAudioParam();
  Q = new FakeAudioParam();
  gain = new FakeAudioParam();
}

class FakePannerNode extends FakeNode {
  pan = new FakeAudioParam();
}

class FakeCompressorNode extends FakeNode {
  threshold = new FakeAudioParam();
  knee = new FakeAudioParam();
  ratio = new FakeAudioParam();
}

class FakeAnalyserNode extends FakeNode {
  fftSize = 512;
  getByteTimeDomainData(target: Uint8Array) {
    target.fill(128);
  }
}

class FakeOscillatorNode extends FakeNode {
  type: OscillatorType = 'sine';
  frequency = new FakeAudioParam();
  start() {}
  stop() {}
}

class FakeBufferSourceNode extends FakeNode {
  buffer: { duration: number } | null = null;
  loop = false;
  playbackRate = new FakeAudioParam();
  onended: (() => void) | null = null;
  start() {}
  stop() {}
}

class FakeAudioContext {
  state: AudioContextState = 'running';
  currentTime = 1;
  destination = new FakeNode();
  gains: FakeGainNode[] = [];
  oscillators: FakeOscillatorNode[] = [];
  bufferSources: FakeBufferSourceNode[] = [];
  decodeShouldFail = false;

  async resume() {
    this.state = 'running';
  }
  async close() {
    this.state = 'closed';
  }
  createGain() {
    const node = new FakeGainNode();
    this.gains.push(node);
    return node;
  }
  createBiquadFilter() {
    return new FakeFilterNode();
  }
  createStereoPanner() {
    return new FakePannerNode();
  }
  createDynamicsCompressor() {
    return new FakeCompressorNode();
  }
  createAnalyser() {
    return new FakeAnalyserNode();
  }
  createOscillator() {
    const node = new FakeOscillatorNode();
    this.oscillators.push(node);
    return node;
  }
  createBufferSource() {
    const node = new FakeBufferSourceNode();
    this.bufferSources.push(node);
    return node;
  }
  async decodeAudioData() {
    if (this.decodeShouldFail) throw new Error('corrupt audio');
    return { duration: 10 };
  }
}

const originalAudioContext = globalThis.AudioContext;
const originalOscillatorNode = globalThis.OscillatorNode;
const originalBufferSourceNode = globalThis.AudioBufferSourceNode;

afterEach(() => {
  globalThis.AudioContext = originalAudioContext;
  globalThis.OscillatorNode = originalOscillatorNode;
  globalThis.AudioBufferSourceNode = originalBufferSourceNode;
});

function installMockAudio() {
  const created: FakeAudioContext[] = [];
  globalThis.AudioContext = class extends FakeAudioContext {
    constructor() {
      super();
      created.push(this);
    }
  } as unknown as typeof AudioContext;
  globalThis.OscillatorNode = FakeOscillatorNode as unknown as typeof OscillatorNode;
  globalThis.AudioBufferSourceNode = FakeBufferSourceNode as unknown as typeof AudioBufferSourceNode;
  return () => created.at(-1)!;
}

describe('AudioEngine controls and DSP safety', () => {
  it('clamps dynamics, tempo, base BPM, and balance to safe ranges', () => {
    const audio = new AudioEngine();

    audio.setDynamicsLevel(-1);
    expect(audio.dynamics).toBe(0);
    audio.setDynamicsLevel(2);
    expect(audio.dynamics).toBe(1);

    audio.setTempoBpm(20);
    expect(audio.tempo).toBe(60);
    audio.setTempoBpm(250);
    expect(audio.tempo).toBe(180);

    audio.setBaseBpm(40);
    expect(audio.referenceBpm).toBe(60);
    audio.setBaseBpm(220);
    expect(audio.referenceBpm).toBe(180);

    audio.setManualPan(-2);
    expect(audio.balance).toBe(-1);
    audio.setManualPan(2);
    expect(audio.balance).toBe(1);
  });

  it('stores mute and pitch-preservation flags before initialization', () => {
    const audio = new AudioEngine();
    audio.setMuted(true);
    expect(audio.isMuted).toBe(true);
    audio.setMuted(false);
    expect(audio.isMuted).toBe(false);
    expect(audio.pitchPreserved).toBe(true);
    audio.setPreservesPitch(false);
    expect(audio.pitchPreserved).toBe(false);
  });

  it('preserves the 0.8s dynamics ramp across 60fps applyMapping updates and uses sine LFO', async () => {
    const getCtx = installMockAudio();
    const audio = new AudioEngine();
    await audio.play();

    const ctx = getCtx();
    const gestureGain = ctx.gains[0];
    const dynamicsGain = ctx.gains[1];
    // Last oscillator created is the tempo LFO
    const lfo = ctx.oscillators.at(-1)!;
    expect(lfo.type).toBe('sine');

    audio.setDynamicsLevel(0.9);
    const dynamicsRampsBefore = dynamicsGain.gain.ramps.length;
    expect(dynamicsGain.gain.ramps.at(-1)?.tau).toBeCloseTo(0.27);

    // Simulate 60fps mapping calls — must only touch gestureGain, never cancel dynamicsGain
    audio.applyMapping({
      masterGain: 0.6,
      pan: 0.2,
      lowEq: 2,
      midEq: 0,
      highEq: -2,
      intensity: 1,
      suddenStop: false,
    }, 0.08);

    expect(gestureGain.gain.ramps.length).toBeGreaterThan(0);
    expect(dynamicsGain.gain.ramps.length).toBe(dynamicsRampsBefore);
    audio.dispose();
  });

  it('preserves playback if file decoding fails and notifies stopped when non-looping buffers end', async () => {
    const getCtx = installMockAudio();
    const audio = new AudioEngine();
    const onState = vi.fn();
    audio.onStateChange(onState);

    await audio.play();
    const ctx = getCtx();
    ctx.decodeShouldFail = true;

    const fakeFile = {
      name: 'bad.wav',
      arrayBuffer: async () => new ArrayBuffer(8),
    } as unknown as File;
    await expect(audio.loadFiles([fakeFile])).rejects.toThrow('bad.wav');
    expect(audio.state).toBe('playing');

    ctx.decodeShouldFail = false;
    const goodFile = {
      name: 'stem.wav',
      arrayBuffer: async () => new ArrayBuffer(16),
    } as unknown as File;
    audio.setLoop(false);
    await audio.loadFiles([goodFile, goodFile, goodFile]);
    expect(audio.getTrackInfo().every((track) => track.hasFile)).toBe(true);

    // Trigger natural end on all 3 buffer sources
    ctx.bufferSources.forEach((source) => source.onended?.());
    expect(audio.state).toBe('stopped');
    expect(onState).toHaveBeenCalledWith('stopped');
    audio.dispose();
  });
});
