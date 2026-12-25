import type { Vec3 } from './types';

export type MotionPoint = Vec3 & { ms: number };
export const SEGMENT_MS = 4000;
export const CALIBRATION_MS = 3 * SEGMENT_MS;
export const smoothingAlpha = (hz: number, seconds: number) => 1 - Math.exp(-2 * Math.PI * hz * seconds);

const axes = ['x', 'y', 'z'] as const;
const splits = ['train', 'val', 'test'] as const;
const MAX_GAP = 240;
const JITTER_WEIGHT = 0.35;

// Each segment starts a new trajectory. Do not extrapolate through hand loss.
function segments(points: MotionPoint[]) {
  return splits.map((_, i) => points.filter((p) =>
    p.ms >= i * SEGMENT_MS && p.ms < (i + 1) * SEGMENT_MS));
}

function validGap(a: MotionPoint, b: MotionPoint) {
  return b.ms > a.ms && b.ms - a.ms <= MAX_GAP;
}

export function motionCsv(points: MotionPoint[]) {
  const lines = ['split,elapsed_ms,horizon_ms,prev_x,prev_y,prev_z,hand_x,hand_y,hand_z,next_x,next_y,next_z'];
  segments(points).forEach((part, i) => {
    for (let j = 1; j + 1 < part.length; j += 1) {
      const [a, b, c] = [part[j - 1], part[j], part[j + 1]];
      if (!validGap(a, b) || !validGap(b, c)) continue;
      lines.push([splits[i], b.ms - a.ms, c.ms - b.ms, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z].join(','));
    }
  });
  return lines.join('\n') + '\n';
}

// Evaluates both the actual causal low-pass filter used by BatonController (tracking RMSE +
// second-order jitter penalty) and the optional constant-velocity forecast baseline for AutoSim.
function evaluate(points: MotionPoint[], hz: number, multiplier?: number) {
  let dot = 0;
  let norm = 0;
  let forecastResidual = 0;
  let filterResidual = 0;
  let jitterSum = 0;
  let jitterCount = 0;
  let count = 0;
  let filtered = { ...points[0] };
  let prevDelta: Record<(typeof axes)[number], number> | null = null;

  for (let i = 1; i + 1 < points.length; i += 1) {
    const prev = points[i - 1];
    const step = points[i];
    const next = points[i + 1];
    if (!validGap(prev, step)) {
      filtered = { ...step };
      prevDelta = null;
      continue;
    }
    const dt = step.ms - prev.ms;
    const alpha = smoothingAlpha(hz, Math.min(dt, 100) / 1000);
    const currentDelta = { x: 0, y: 0, z: 0 };

    for (const axis of axes) {
      const delta = alpha * (step[axis] - filtered[axis]);
      filtered[axis] += delta;
      currentDelta[axis] = delta;

      if (prevDelta) {
        const accel = delta - prevDelta[axis];
        jitterSum += accel * accel;
        jitterCount += 1;
      }

      if (!validGap(step, next)) continue;
      const forecast = delta * (next.ms - step.ms) / dt;
      const error = next[axis] - filtered[axis];
      dot += error * forecast;
      norm += forecast ** 2;
      filterResidual += error * error;
      forecastResidual += (error - forecast * (multiplier ?? 0)) ** 2;
      count += 1;
    }
    prevDelta = currentDelta;
  }
  if (count < 45) throw new Error('연속 좌표가 부족합니다. 손을 화면 안에 두고 다시 시도하세요.');

  const filterRmse = Math.sqrt(filterResidual / count);
  const jitterRms = jitterCount ? Math.sqrt(jitterSum / jitterCount) : 0;
  const objective = filterRmse + JITTER_WEIGHT * jitterRms;

  return {
    rmse: Math.sqrt(forecastResidual / count),
    filterRmse,
    jitterRms,
    objective,
    multiplier: norm ? Math.max(0, Math.min(1.5, dot / norm)) : 0,
  };
}

export function calibrate(points: MotionPoint[], currentHz: number) {
  const [train, val, test] = segments(points);
  for (const part of [train, val, test]) {
    if (
      part.length < 18 ||
      part.at(-1)!.ms - part[0].ms < 3000 ||
      part.some((p, i) => !axes.every((axis) => Number.isFinite(p[axis])) || (i > 0 && p.ms <= part[i - 1].ms))
    ) {
      throw new Error('각 구간에서 3초 이상 손을 추적해야 합니다.');
    }
    if (!axes.some((axis) => {
      const values = part.map((p) => p[axis]);
      return Math.max(...values) - Math.min(...values) >= 0.18;
    })) {
      throw new Error('각 구간에서 손을 조금 더 크게 움직여 주세요.');
    }
  }

  const candidates = [...new Set([currentHz, 1, 2, 3, 4, 5, 6, 8, 10, 12])].map((hz) => {
    const fit = evaluate(train, hz);
    const valStats = evaluate(val, hz, fit.multiplier);
    return {
      hz,
      multiplier: fit.multiplier,
      validation: valStats.objective,
      validationRmse: valStats.filterRmse,
      jitterRms: valStats.jitterRms,
    };
  });

  const baseline = candidates[0];
  const selected = candidates.reduce((a, b) => (a.validation <= b.validation ? a : b));
  const baselineTest = evaluate(test, currentHz, baseline.multiplier);
  const selectedTest = evaluate(test, selected.hz, selected.multiplier);

  return {
    currentHz,
    selected,
    candidates,
    baselineError: baselineTest.objective,
    testError: selectedTest.objective,
    baselineRmse: baselineTest.filterRmse,
    testRmse: selectedTest.filterRmse,
  };
}
