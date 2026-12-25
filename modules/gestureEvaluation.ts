import type { ConductorCommand } from './gestureCommands';
import { GESTURE_MODEL_LABELS, type GestureModelLabel } from './gestureModelFeatures';

export const TASKS = GESTURE_MODEL_LABELS;
export const PREP_MS = 1000;
export const TRIAL_MS = 3500;
export const SLOT_MS = PREP_MS + TRIAL_MS;
export const TEST_MS = TASKS.length * SLOT_MS;

export type Attempt = {
  expected: GestureModelLabel;
  detections: { command: ConductorCommand; afterCueMs: number }[];
  frames: number;
  tracked: number;
};
export const newAttempts = (): Attempt[] => TASKS.map((expected) => ({
  expected, detections: [], frames: 0, tracked: 0,
}));

export function trialAt(ms: number) {
  if (ms < 0 || ms >= TEST_MS) return null;
  const index = Math.floor(ms / SLOT_MS);
  const offset = ms % SLOT_MS - PREP_MS;
  return { index, expected: TASKS[index], offset };
}

export function summarize(attempts: Attempt[]) {
  let success = 0;
  let missed = 0;
  let falseTriggers = 0;
  const delays: number[] = [];
  const rows = attempts.map((attempt) => {
    const { detections, expected, tracked, frames } = attempt;
    const first = detections.find((item) => item.command === expected);
    const extras = detections.length - (first ? 1 : 0);
    falseTriggers += extras;
    // A lost hand cannot count as correctly recognizing an idle gesture.
    const sufficient = tracked >= 8 && tracked >= frames * 0.5;
    const correct = sufficient && !extras && (expected === 'unknown' || Boolean(first));
    if (correct) success++;
    if (!first && expected !== 'unknown') missed++;
    if (first && sufficient) delays.push(first.afterCueMs);
    return { ...attempt, sufficient, correct, extras, firstMs: first?.afterCueMs ?? null };
  });
  delays.sort((a, b) => a - b);
  return {
    rows, success, missed, falseTriggers,
    falsePerMinute: falseTriggers * 60000 / (attempts.length * TRIAL_MS),
    successRate: success / attempts.length,
    medianMs: delays.length ? (delays[Math.floor((delays.length - 1) / 2)] + delays[Math.floor(delays.length / 2)]) / 2 : null,
    p95Ms: delays[Math.ceil(delays.length * 0.95) - 1] ?? null,
  };
}
