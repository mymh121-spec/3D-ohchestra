import { newAttempts, TEST_MS, trialAt } from './gestureEvaluation';
import { CALIBRATION_MS, type MotionPoint } from './motionCalibration';
import type { ConductorCommand } from './gestureCommands';
import type { BatonPose } from './types';

export type Experiment = 'motion' | 'commands';

export class LabSession {
  readonly attempts = newAttempts();
  readonly points: MotionPoint[] = [];
  private lastRefresh = -Infinity;
  private currentTrial: number | null = null;
  private lastTick: number;
  readonly duration: number;

  constructor(
    readonly kind: Experiment,
    readonly start: number,
    private progress: (ms: number) => void,
    readonly finish: (completed: boolean) => void,
  ) {
    this.lastTick = start;
    this.duration = kind === 'motion' ? CALIBRATION_MS : TEST_MS;
  }

  // Called from the same animation clock as the detectors. Discard backgrounded runs.
  tick(now: number, reset: () => void) {
    const elapsed = now - this.start;
    if (now - this.lastTick > 750) return this.finish(false);
    this.lastTick = now;
    if (elapsed >= this.duration) return this.finish(true);
    const trial = this.kind === 'commands' ? trialAt(elapsed) : null;
    const index = trial && trial.offset >= 0 ? trial.index : null;
    if (index !== this.currentTrial) {
      reset();
      this.currentTrial = index;
      this.lastRefresh = -Infinity;
    }
    if (elapsed - this.lastRefresh >= 75) {
      this.lastRefresh = elapsed;
      this.progress(elapsed);
    }
  }

  get evaluating() {
    return this.currentTrial !== null;
  }

  observe(pose: BatonPose | null, now: number) {
    const ms = now - this.start;
    if (ms < 0 || ms >= this.duration) return;
    if (this.kind === 'motion') {
      if (pose && ms - (this.points.at(-1)?.ms ?? -Infinity) >= 50) this.points.push({ ms, ...pose.position });
    } else if (this.currentTrial !== null) {
      const attempt = this.attempts[this.currentTrial];
      attempt.frames++;
      if (pose) attempt.tracked++;
    }
  }

  record(command: ConductorCommand, now: number) {
    const trial = trialAt(now - this.start);
    if (trial && trial.offset >= 0 && trial.index === this.currentTrial) {
      this.attempts[trial.index].detections.push({ command, afterCueMs: Math.round(trial.offset) });
    }
  }
}
