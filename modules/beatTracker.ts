import { smoothingAlpha } from './motionCalibration';
import type { BatonPose } from './types';

export type BeatEvent = {
  index: number;
  beatsPerBar: number;
  bpm: number | null;
  confidence: number;
  timestamp: number;
};

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

const VELOCITY_SMOOTH_HZ = 6.2;

export class BeatTracker {
  private previousPose: BatonPose | null = null;
  private smoothedVelocityX = 0;
  private smoothedVelocityY = 0;
  private apexY = 0;
  private strokeStartY = 0;
  private troughY = 0;
  private strokeStartedAt = 0;
  private downwardArmed = false;
  private lateralDirection: -1 | 0 | 1 = 0;
  private lateralStartX = 0;
  private lateralExtremeX = 0;
  private lateralStartedAt = 0;
  private lastBeatAt = -Infinity;
  private intervals: number[] = [];
  private beatIndex = 0;
  private beatsPerBar = 4;

  setBeatsPerBar(value: number) {
    this.beatsPerBar = Math.min(4, Math.max(2, Math.round(value)));
    this.beatIndex = 0;
  }

  update(pose: BatonPose | null): BeatEvent | null {
    if (!pose) {
      this.previousPose = null;
      this.smoothedVelocityX = 0;
      this.smoothedVelocityY = 0;
      this.downwardArmed = false;
      this.lateralDirection = 0;
      return null;
    }

    if (!this.previousPose) {
      this.previousPose = pose;
      this.apexY = pose.position.y;
      return null;
    }

    const elapsedMs = pose.timestamp - this.previousPose.timestamp;
    if (elapsedMs <= 0) return null;
    const dt = Math.min(0.12, Math.max(1 / 240, elapsedMs / 1000));
    const prevX = this.previousPose.position.x;
    const velocityX = (pose.position.x - prevX) / dt;
    const velocityY = (pose.position.y - this.previousPose.position.y) / dt;
    const alpha = smoothingAlpha(VELOCITY_SMOOTH_HZ, dt);
    this.smoothedVelocityX += (velocityX - this.smoothedVelocityX) * alpha;
    this.smoothedVelocityY += (velocityY - this.smoothedVelocityY) * alpha;
    this.previousPose = pose;

    // Primary beat detector: downward conducting stroke followed by upward rebound.
    if (!this.downwardArmed) {
      this.apexY = Math.max(pose.position.y, this.apexY - dt * 0.35);
      if (this.smoothedVelocityY < -0.32) {
        this.downwardArmed = true;
        this.strokeStartY = this.apexY;
        this.troughY = pose.position.y;
        this.strokeStartedAt = pose.timestamp;
        this.lateralDirection = 0;
        return null;
      }
    } else {
      this.troughY = Math.min(this.troughY, pose.position.y);
      const amplitude = this.strokeStartY - this.troughY;
      if (pose.timestamp - this.strokeStartedAt > 1_200) {
        this.downwardArmed = false;
        this.apexY = pose.position.y;
        return null;
      }
      if (this.smoothedVelocityY > 0.12) {
        this.downwardArmed = false;
        this.apexY = pose.position.y;
        if (amplitude >= 0.08) return this.emitBeat(pose.timestamp, amplitude / 0.28);
      }
      return null;
    }

    // Secondary detector for 3/4-beat lateral strokes (e.g. beat 2 left / beat 3 right).
    if (this.beatsPerBar >= 3) {
      const speedX = Math.abs(this.smoothedVelocityX);
      const speedY = Math.abs(this.smoothedVelocityY);
      if (this.lateralDirection === 0) {
        if (pose.timestamp - this.lastBeatAt >= 180 && speedX > 0.65 && speedX > speedY * 1.35) {
          this.lateralDirection = this.smoothedVelocityX > 0 ? 1 : -1;
          this.lateralStartX = prevX;
          this.lateralExtremeX = pose.position.x;
          this.lateralStartedAt = pose.timestamp;
        }
      } else {
        this.lateralExtremeX = this.lateralDirection > 0
          ? Math.max(this.lateralExtremeX, pose.position.x)
          : Math.min(this.lateralExtremeX, pose.position.x);
        if (pose.timestamp - this.lateralStartedAt > 1_000) {
          this.lateralDirection = 0;
          return null;
        }
        const reversed = this.lateralDirection > 0
          ? this.smoothedVelocityX < -0.18
          : this.smoothedVelocityX > 0.18;
        if (reversed) {
          const lateralAmplitude = Math.abs(this.lateralExtremeX - this.lateralStartX);
          this.lateralDirection = 0;
          if (lateralAmplitude >= 0.22) {
            return this.emitBeat(pose.timestamp, lateralAmplitude / 0.45);
          }
        }
      }
    }

    return null;
  }

  reset() {
    this.previousPose = null;
    this.smoothedVelocityX = 0;
    this.smoothedVelocityY = 0;
    this.downwardArmed = false;
    this.lateralDirection = 0;
    this.lastBeatAt = -Infinity;
    this.intervals = [];
    this.beatIndex = 0;
  }

  private emitBeat(timestamp: number, rawConfidence: number): BeatEvent | null {
    if (timestamp - this.lastBeatAt < 250) return null;
    const interval = timestamp - this.lastBeatAt;
    if (Number.isFinite(this.lastBeatAt) && interval <= 1_500) {
      this.intervals.push(interval);
      if (this.intervals.length > 8) this.intervals.shift();
    } else if (interval > 1_500) {
      this.intervals = [];
      this.beatIndex = 0;
    }
    this.lastBeatAt = timestamp;
    this.beatIndex = (this.beatIndex % this.beatsPerBar) + 1;
    const bpm = this.intervals.length >= 2
      ? Math.round(Math.min(180, Math.max(40, 60_000 / median(this.intervals))))
      : null;

    return {
      index: this.beatIndex,
      beatsPerBar: this.beatsPerBar,
      bpm,
      confidence: Math.min(1, Math.max(0.35, rawConfidence)),
      timestamp,
    };
  }
}
