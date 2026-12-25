import { Euler, Quaternion } from 'three';
import { smoothingAlpha } from './motionCalibration';
import type { BatonFrame, BatonPose } from './types';

const distance = (a: BatonPose['position'], b: BatonPose['position']) =>
  Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

const defaultPose = (timestamp: number): BatonPose => ({
  position: { x: 0, y: 0, z: 0.5 },
  quaternion: { x: 0, y: 0, z: 0, w: 1 },
  rotation: { x: 0, y: 0, z: 0 },
  timestamp,
  confidence: 0,
});

const HIGH_SPEED_THRESHOLD = 0.85;
const STOP_SPEED_THRESHOLD = 0.22;
const STOP_WINDOW_MS = 220;
const STOP_COOLDOWN_MS = 700;

export class BatonController {
  private frame: BatonFrame;
  private lastUpdate = 0;
  private lastSeen = -Infinity;
  private lastStop = -Infinity;
  private lastHighSpeedAt = -Infinity;
  private smoothingHz = 5;
  private holdMs = 450;
  private readonly currentQuat = new Quaternion();
  private readonly targetQuat = new Quaternion();
  private readonly scratchEuler = new Euler();

  constructor() {
    this.frame = { ...defaultPose(0), speed: 0, suddenStop: false, tracking: 'idle' };
  }

  setSmoothing(value: number) {
    this.smoothingHz = Math.max(0.5, value);
  }

  update(measurement: BatonPose | null, now = performance.now()): BatonFrame {
    const dt = this.lastUpdate
      ? Math.min(0.1, Math.max(1 / 240, (now - this.lastUpdate) / 1000))
      : 1 / 60;
    this.lastUpdate = now;
    let tracking: BatonFrame['tracking'] = 'active';

    if (measurement) {
      this.lastSeen = now;
      const alpha = smoothingAlpha(this.smoothingHz, dt);
      const prevX = this.frame.position.x;
      const prevY = this.frame.position.y;
      const prevZ = this.frame.position.z;
      const nextX = prevX + (measurement.position.x - prevX) * alpha;
      const nextY = prevY + (measurement.position.y - prevY) * alpha;
      const nextZ = prevZ + (measurement.position.z - prevZ) * alpha;

      this.currentQuat.set(
        this.frame.quaternion.x,
        this.frame.quaternion.y,
        this.frame.quaternion.z,
        this.frame.quaternion.w,
      );
      this.targetQuat.set(
        measurement.quaternion.x,
        measurement.quaternion.y,
        measurement.quaternion.z,
        measurement.quaternion.w,
      );
      this.currentQuat.slerp(this.targetQuat, alpha);
      this.scratchEuler.setFromQuaternion(this.currentQuat, 'XYZ');

      const instantaneousSpeed = distance(
        { x: prevX, y: prevY, z: prevZ },
        { x: nextX, y: nextY, z: nextZ },
      ) / dt;
      const speedAlpha = Math.min(1, alpha * 1.4);
      const nextSpeed = this.frame.speed + (instantaneousSpeed - this.frame.speed) * speedAlpha;

      if (nextSpeed > HIGH_SPEED_THRESHOLD) {
        this.lastHighSpeedAt = now;
      }
      const suddenStop =
        nextSpeed < STOP_SPEED_THRESHOLD &&
        now - this.lastHighSpeedAt <= STOP_WINDOW_MS &&
        now - this.lastStop > STOP_COOLDOWN_MS;
      if (suddenStop) {
        this.lastStop = now;
        this.lastHighSpeedAt = -Infinity;
      }

      this.frame = {
        position: { x: nextX, y: nextY, z: nextZ },
        quaternion: {
          x: this.currentQuat.x,
          y: this.currentQuat.y,
          z: this.currentQuat.z,
          w: this.currentQuat.w,
        },
        rotation: {
          x: this.scratchEuler.x,
          y: this.scratchEuler.y,
          z: this.scratchEuler.z,
        },
        timestamp: now,
        confidence: measurement.confidence,
        speed: nextSpeed,
        suddenStop,
        tracking,
      };
    } else {
      tracking = now - this.lastSeen <= this.holdMs ? 'holding' : 'idle';
      // Frame-rate independent exponential decay (~0.90 / ~0.72 / ~0.96 per 60Hz tick).
      const speedDecay = Math.exp(-dt * (tracking === 'holding' ? 6.32 : 19.71));
      const confDecay = Math.exp(-dt * 2.45);
      const nextSpeed = this.frame.speed * speedDecay;
      if (tracking === 'idle') this.lastHighSpeedAt = -Infinity;
      this.frame = {
        position: { ...this.frame.position },
        quaternion: { ...this.frame.quaternion },
        rotation: { ...this.frame.rotation },
        timestamp: now,
        confidence: tracking === 'holding' ? this.frame.confidence * confDecay : 0,
        speed: nextSpeed,
        suddenStop: false,
        tracking,
      };
    }

    return {
      position: { ...this.frame.position },
      quaternion: { ...this.frame.quaternion },
      rotation: { ...this.frame.rotation },
      timestamp: this.frame.timestamp,
      confidence: this.frame.confidence,
      speed: this.frame.speed,
      suddenStop: this.frame.suddenStop,
      tracking: this.frame.tracking,
    };
  }

  reset(pose = defaultPose(performance.now())) {
    this.frame = {
      position: { ...pose.position },
      quaternion: { ...pose.quaternion },
      rotation: { ...pose.rotation },
      timestamp: pose.timestamp,
      confidence: pose.confidence,
      speed: 0,
      suddenStop: false,
      tracking: 'active',
    };
    this.lastSeen = pose.timestamp;
    this.lastUpdate = pose.timestamp;
    this.lastHighSpeedAt = -Infinity;
    this.lastStop = -Infinity;
  }
}
