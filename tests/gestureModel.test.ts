import { describe, expect, it } from 'vitest';
import * as tf from '@tensorflow/tfjs';
import {
  GESTURE_FEATURE_SIZE,
  GESTURE_SEQUENCE_LENGTH,
  GestureSequenceBuffer,
  LearnedCommandGate,
  encodeGestureModelFrame,
} from '../modules/gestureModelFeatures';
import {
  augmentGestureSequence,
  createGestureCommandTcn,
  splitTrainValidation,
  validateGestureSequence,
} from '../modules/gestureModel';
import { exportTcn } from '../modules/tcnExport';
import type { HandLandmarkPoint } from '../modules/gestureFeatures';

function makeHand(): HandLandmarkPoint[] {
  const landmarks = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  landmarks[0] = { x: 0.5, y: 0.7, z: 0 };
  landmarks[5] = { x: 0.38, y: 0.5, z: -0.03 };
  landmarks[9] = { x: 0.5, y: 0.43, z: -0.05 };
  landmarks[13] = { x: 0.56, y: 0.5, z: -0.04 };
  landmarks[17] = { x: 0.62, y: 0.5, z: -0.02 };
  return landmarks;
}

describe('gesture model features', () => {
  it('encodes normalized landmarks and relative hand position', () => {
    const right = encodeGestureModelFrame(makeHand(), 'Right');
    const left = encodeGestureModelFrame(makeHand(), 'Left');

    expect(right).toHaveLength(GESTURE_FEATURE_SIZE);
    expect(right?.every(Number.isFinite)).toBe(true);
    expect(right?.[15]).toBeCloseTo(-left![15]);
    expect(right?.slice(-3)).toEqual(left?.slice(-3));
    expect(right?.at(-1)).toBeGreaterThan(0);
  });

  it('applies aspectRatio and mirror consistently in encoded features', () => {
    const hand = makeHand();
    hand[0].x = 0.25;
    hand[5].x = 0.15;
    hand[9].x = 0.25;
    hand[13].x = 0.3;
    hand[17].x = 0.35;

    const unmirrored = encodeGestureModelFrame(hand, 'Right', { aspectRatio: 16 / 9, mirror: false });
    const mirrored = encodeGestureModelFrame(hand, 'Right', { aspectRatio: 16 / 9, mirror: true });
    expect(mirrored![63]).toBeCloseTo(-unmirrored![63], 5);
  });

  it('rejects incomplete or degenerate hands', () => {
    expect(encodeGestureModelFrame(makeHand().slice(0, 10), 'Right')).toBeNull();
    const collapsed = makeHand().map(() => ({ x: 0.5, y: 0.5, z: 0 }));
    expect(encodeGestureModelFrame(collapsed, 'Right')).toBeNull();
  });
});

describe('gesture sequences, augmentation and stratified splitting', () => {
  it('becomes ready only after a complete fixed-length window', () => {
    const buffer = new GestureSequenceBuffer();
    const frame = Array(GESTURE_FEATURE_SIZE).fill(0.25);
    for (let index = 0; index < GESTURE_SEQUENCE_LENGTH - 1; index += 1) buffer.push(frame);
    expect(buffer.snapshot()).toBeNull();
    expect(buffer.push(frame)).toBe(true);
    expect(buffer.snapshot()).toHaveLength(GESTURE_SEQUENCE_LENGTH);
    expect(validateGestureSequence(buffer.snapshot()!)).toBe(true);
    expect(buffer.push(frame.slice(1))).toBe(false);
  });

  it('rejects malformed training samples', () => {
    const valid = Array.from(
      { length: GESTURE_SEQUENCE_LENGTH },
      () => Array(GESTURE_FEATURE_SIZE).fill(0),
    );
    expect(validateGestureSequence(valid)).toBe(true);
    valid[0][0] = Number.NaN;
    expect(validateGestureSequence(valid)).toBe(false);
  });

  it('augments training sequences within valid feature bounds', () => {
    const base = Float32Array.from({ length: GESTURE_SEQUENCE_LENGTH * GESTURE_FEATURE_SIZE }, (_, i) =>
      i % GESTURE_FEATURE_SIZE === 65 ? 0.5 : Math.sin(i * 0.1) * 0.5,
    );
    let seed = 42;
    const rng = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    const augmented = augmentGestureSequence(base, rng);
    expect(augmented.length).toBe(base.length);
    expect(augmented.every(Number.isFinite)).toBe(true);
    expect(Array.from(augmented).some((value, index) => Math.abs(value - base[index]) > 1e-4)).toBe(true);
  });

  it('performs stratified session-separated splitting when multiple sessions exist', () => {
    const samples = [
      { label: 'mute' as const, sessionId: 's1', createdAt: 1 },
      { label: 'mute' as const, sessionId: 's1', createdAt: 2 },
      { label: 'mute' as const, sessionId: 's1', createdAt: 3 },
      { label: 'mute' as const, sessionId: 's2', createdAt: 4 },
      { label: 'unmute' as const, sessionId: 's1', createdAt: 5 },
      { label: 'unmute' as const, sessionId: 's1', createdAt: 6 },
      { label: 'unmute' as const, sessionId: 's1', createdAt: 7 },
      { label: 'unmute' as const, sessionId: 's2', createdAt: 8 },
    ];
    const split = splitTrainValidation(samples, 0.25);
    expect(split.sessionSeparated).toBe(true);
    expect(split.validation.every((item) => item.sessionId === 's2')).toBe(true);
    expect(split.train.every((item) => item.sessionId === 's1')).toBe(true);
  });
});

describe('learned command safety gate', () => {
  it('requires confidence, hold time, release and cooldown', () => {
    const gate = new LearnedCommandGate(0.9, 200, 800);
    const mute = { label: 'mute' as const, confidence: 0.95 };
    const unmute = { label: 'unmute' as const, confidence: 0.96 };

    expect(gate.update(mute, 0)).toBeNull();
    expect(gate.update(mute, 150)).toBeNull();
    expect(gate.update(mute, 220)).toBe('mute');
    expect(gate.update(mute, 500)).toBeNull();
    expect(gate.update({ label: 'unknown', confidence: 0.99 }, 550)).toBeNull();
    expect(gate.update(unmute, 600)).toBeNull();
    expect(gate.update(unmute, 820)).toBeNull();
    expect(gate.update({ label: 'unknown', confidence: 0.99 }, 900)).toBeNull();
    expect(gate.update(unmute, 1100)).toBeNull();
    expect(gate.update(unmute, 1320)).toBe('unmute');
  });
});

describe('gesture command TCN and dynamic TFLite export', () => {
  it('preserves temporal ordering, stays compact, and exports valid TFL3 binaries', () => {
    const model = createGestureCommandTcn(tf);
    const forward = Array.from({ length: GESTURE_SEQUENCE_LENGTH }, (_, t) =>
      Array.from({ length: GESTURE_FEATURE_SIZE }, (_, j) => (j === 64 ? -1 + (2 * t) / 23 : 0)),
    );
    const reversed = [...forward].reverse();

    const input = tf.tensor3d([forward, reversed]);
    const output = model.predict(input);
    const tensor = (Array.isArray(output) ? output[0] : output) as tf.Tensor;
    const probs = tensor.dataSync();

    expect(tensor.shape).toEqual([2, 9]);
    expect(model.countParams()).toBeLessThan(30_000);
    // Forward vs time-reversed inputs must yield distinct probability distributions
    const maxDiff = Math.max(...Array.from({ length: 9 }, (_, i) => Math.abs(probs[i] - probs[9 + i])));
    expect(maxDiff).toBeGreaterThan(1e-5);

    const bytes = exportTcn(model);
    expect(bytes.byteLength).toBeGreaterThan(40_000);
    // TFLite FlatBuffer file identifier 'TFL3' sits at bytes 4..7
    expect(String.fromCharCode(bytes[4], bytes[5], bytes[6], bytes[7])).toBe('TFL3');

    tensor.dispose();
    input.dispose();
    model.dispose();
  });
});
