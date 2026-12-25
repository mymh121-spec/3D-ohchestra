import { describe, it, expect, vi } from 'vitest';
import { PREP_MS, SLOT_MS, TEST_MS, newAttempts, summarize, trialAt } from '../modules/gestureEvaluation';
import { LabSession } from '../modules/labSession';
import { calibrate, motionCsv } from '../modules/motionCalibration';

function sample() {
  return Array.from({ length: 180 }, (_, i) => ({
    ms: i * 66, x: Math.sin(i / 4), y: Math.cos(i / 6), z: 0.5 + 0.2 * Math.sin(i / 7),
  }));
}

describe('calibration and AutoSim export', () => {
  it('selects on validation only, reports test separately', () => {
    const points = sample();
    const original = calibrate(points, 5);
    const changed = calibrate(points.map((p) => (p.ms < 8000 ? p : { ...p, x: Math.sin(p.ms) })), 5);
    expect(changed.selected).toEqual(original.selected);
    expect(changed.testError).not.toEqual(original.testError);
    expect(original.selected.validation).toBeLessThanOrEqual(original.candidates[0].validation);
  });

  it('prefers smoother cutoff frequencies when measurements contain high-frequency hand jitter', () => {
    const noisy = sample().map((p, i) => ({
      ...p,
      x: p.x + (i % 2 === 0 ? 0.06 : -0.06),
      y: p.y + (i % 2 === 0 ? -0.05 : 0.05),
    }));
    const result = calibrate(noisy, 12);
    expect(result.selected.hz).toBeLessThan(12);
    expect(result.testError).toBeLessThan(result.baselineError);
  });

  it('keeps observations on their side of the split and avoids bridging a dropout', () => {
    const points = sample();
    const rows = motionCsv(points).trim().split('\n').slice(1);
    expect(rows).toHaveLength(174);
    expect(rows[0].split(',').map(Number).slice(3, 6)).toEqual([0, 1, 0.5]);
    expect(rows.filter((r) => r.startsWith('test,'))).toHaveLength(56);
    const withGap = motionCsv(points.filter((_, i) => i < 8 || i > 12));
    expect(withGap.trim().split('\n').slice(1)).toHaveLength(167);
  });

  it('rejects insufficient, still or corrupt measurements', () => {
    expect(() => calibrate([], 5)).toThrow();
    expect(() => calibrate(sample().map((p) => ({ ...p, x: 0, y: 0, z: 0 })), 5)).toThrow();
    const data = sample();
    data[4].y = Number.NaN;
    expect(() => calibrate(data, 5)).toThrow();
  });
});

describe('command tasks', () => {
  it('never gives credit for missing tracking, duplicate or unrelated commands', () => {
    const attempts = newAttempts();
    for (const a of attempts) {
      a.frames = a.tracked = 30;
      if (a.expected !== 'unknown') a.detections.push({ command: a.expected, afterCueMs: 500 });
    }
    expect(summarize(attempts)).toMatchObject({ success: 9, missed: 0, falseTriggers: 0, medianMs: 500 });
    attempts[0].tracked = 0;
    attempts[1].detections.push({ command: 'mute', afterCueMs: 900 });
    attempts[2].detections = [{ command: 'mute', afterCueMs: 30 }];
    expect(summarize(attempts)).toMatchObject({ success: 6, missed: 1, falseTriggers: 2 });
    expect(summarize(newAttempts()).medianMs).toBeNull();
  });

  it('excludes preparation frames, stale results, and resets before each active cue', () => {
    expect(trialAt(-1)).toBeNull();
    expect(trialAt(TEST_MS)).toBeNull();
    const reset = vi.fn();
    const lab = new LabSession('commands', 0, vi.fn(), vi.fn());
    for (let now = 0; now <= SLOT_MS + PREP_MS; now += 250) {
      lab.tick(now, reset);
      lab.observe(null, now);
    }
    expect(reset).toHaveBeenCalledTimes(3);
    expect(lab.attempts[0].frames).toBe(14);
    expect(lab.attempts[1].frames).toBe(1);
    lab.record('mute', SLOT_MS + PREP_MS + 420);
    lab.record('mute', 2 * SLOT_MS + PREP_MS + 100);
    expect(lab.attempts[1].detections).toEqual([{ command: 'mute', afterCueMs: 420 }]);
    expect(lab.attempts[2].detections).toHaveLength(0);
  });

  it('cancels an interrupted trial and records motion at bounded rates', () => {
    const end = vi.fn();
    const lab = new LabSession('motion', 1000, vi.fn(), end);
    lab.tick(900, vi.fn());
    lab.observe(null, 1050);
    lab.tick(1800, vi.fn());
    expect(lab.points).toEqual([]);
    expect(end).toHaveBeenCalledWith(false);
  });
});
