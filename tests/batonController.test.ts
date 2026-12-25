import { describe, expect, it } from 'vitest';
import { BatonController } from '../modules/batonController';
import type { BatonPose } from '../modules/types';

const pose = (x: number, timestamp: number): BatonPose => ({
  position: { x, y: 0, z: 0.5 },
  quaternion: { x: 0, y: 0, z: 0, w: 1 },
  rotation: { x: 0, y: 0, z: 0 },
  timestamp,
  confidence: 1,
});

describe('BatonController', () => {
  it('holds the last pose briefly before entering the safe idle state', () => {
    const controller = new BatonController();
    controller.reset(pose(0.4, 1_000));

    const holding = controller.update(null, 1_400);
    const idle = controller.update(null, 1_451);

    expect(holding.tracking).toBe('holding');
    expect(holding.position.x).toBeCloseTo(0.4);
    expect(idle.tracking).toBe('idle');
    expect(idle.confidence).toBe(0);
  });

  it('uses the configured low-pass rate when interpolating a new pose', () => {
    const slow = new BatonController();
    const fast = new BatonController();
    slow.reset(pose(0, 1_000));
    fast.reset(pose(0, 1_000));
    slow.setSmoothing(0.5);
    fast.setSmoothing(12);

    const slowFrame = slow.update(pose(1, 1_016), 1_016);
    const fastFrame = fast.update(pose(1, 1_016), 1_016);

    expect(slowFrame.tracking).toBe('active');
    expect(slowFrame.position.x).toBeGreaterThan(0);
    expect(fastFrame.position.x).toBeGreaterThan(slowFrame.position.x);
    expect(fastFrame.position.x).toBeLessThan(1);
  });

  it('triggers suddenStop at default 5Hz and 60fps after fast motion stops abruptly', () => {
    const controller = new BatonController();
    controller.reset(pose(-0.6, 0));
    let time = 0;
    let x = -0.6;
    // Fast swipe across 200ms (~12 frames at 60fps)
    for (let i = 0; i < 12; i += 1) {
      time += 16.67;
      x += 0.1;
      controller.update(pose(x, time), time);
    }
    // Abrupt halt at final x over next 200ms
    let triggered = false;
    for (let i = 0; i < 12; i += 1) {
      time += 16.67;
      const frame = controller.update(pose(x, time), time);
      if (frame.suddenStop) triggered = true;
    }
    expect(triggered).toBe(true);
  });

  it('decays speed consistently across 60Hz and 120Hz frame rates during holding', () => {
    const c60 = new BatonController();
    const c120 = new BatonController();
    c60.reset(pose(0, 0));
    c120.reset(pose(0, 0));
    c60.update(pose(0.8, 16), 16);
    c120.update(pose(0.8, 16), 16);

    let f60 = c60.update(null, 32);
    for (let t = 48; t <= 160; t += 16) f60 = c60.update(null, t);

    let f120 = c120.update(null, 24);
    for (let t = 32; t <= 160; t += 8) f120 = c120.update(null, t);

    expect(f60.speed).toBeCloseTo(f120.speed, 1);
    expect(f60.confidence).toBeCloseTo(f120.confidence, 2);
  });
});
