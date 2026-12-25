import type { HandLandmarker, HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';
import { Euler, Quaternion } from 'three';
import { CameraBatonRenderer } from './cameraBatonOverlay';
import { extractGestureFeatures, type StaticHandGesture } from './gestureFeatures';
import { encodeGestureModelFrame } from './gestureModelFeatures';
import type { BatonPose } from './types';

export type HandDetectorState = 'idle' | 'loading' | 'ready' | 'error';

export type HandDetectionFrame = {
  pose: BatonPose | null;
  handCount: number;
  handedness: string | null;
  gesture: StaticHandGesture;
  gestureConfidence: number;
  modelFeatures: number[] | null;
  durationMs: number;
};

export type HandLandmarkLike = Pick<NormalizedLandmark, 'x' | 'y' | 'z'>;

export type MeasureHandOptions = {
  aspectRatio?: number;
  mirror?: boolean;
};

export type HandMeasurement = {
  pose: BatonPose;
  anchor: { x: number; y: number };
  direction: { x: number; y: number };
  palmSpan: number;
};

type HandConnection = { start: number; end: number };

const PALM_INDICES = [0, 5, 9, 13, 17];
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const scratchEuler = new Euler();
const scratchQuat = new Quaternion();

function safeAspect(aspectRatio?: number) {
  return aspectRatio && Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
}

export function resolveHandedness(raw: string | null, mirror: boolean): string | null {
  if (!raw || !mirror) return raw;
  if (raw === 'Left') return 'Right';
  if (raw === 'Right') return 'Left';
  return raw;
}

export function measureHandLandmarks(
  landmarks: HandLandmarkLike[],
  timestamp = performance.now(),
  confidence = 0.8,
  options: MeasureHandOptions = {},
): HandMeasurement | null {
  if (landmarks.length < 21) return null;

  const aspectRatio = safeAspect(options.aspectRatio);
  const mirror = options.mirror ?? false;
  const xSign = mirror ? -1 : 1;

  const rawAnchor = PALM_INDICES.reduce(
    (sum, index) => ({
      x: sum.x + landmarks[index].x / PALM_INDICES.length,
      y: sum.y + landmarks[index].y / PALM_INDICES.length,
    }),
    { x: 0, y: 0 },
  );
  const anchor = {
    x: mirror ? 1 - rawAnchor.x : rawAnchor.x,
    y: rawAnchor.y,
  };

  const wrist = landmarks[0];
  const middleKnuckle = landmarks[9];
  const rawDirection = {
    x: (middleKnuckle.x - wrist.x) * xSign,
    y: (middleKnuckle.y - wrist.y) / aspectRatio,
  };
  const directionLength = Math.hypot(rawDirection.x, rawDirection.y) || 1;
  const direction = {
    x: rawDirection.x / directionLength,
    y: rawDirection.y / directionLength,
  };

  const indexKnuckle = landmarks[5];
  const pinkyKnuckle = landmarks[17];
  const knuckleDx = (pinkyKnuckle.x - indexKnuckle.x) * xSign;
  const knuckleDy = (pinkyKnuckle.y - indexKnuckle.y) / aspectRatio;
  const knuckleDz = pinkyKnuckle.z - indexKnuckle.z;
  const palmSpan = Math.hypot(knuckleDx, knuckleDy);

  const pitch = clamp((wrist.z - middleKnuckle.z) * 5, -0.9, 0.9);
  const yaw = clamp(Math.atan2(knuckleDz, Math.max(palmSpan, 0.02)), -0.9, 0.9);
  const roll = Math.atan2(direction.x, -direction.y);
  scratchEuler.set(pitch, yaw, roll, 'XYZ');
  scratchQuat.setFromEuler(scratchEuler).normalize();

  return {
    pose: {
      position: {
        x: clamp((anchor.x - 0.5) * 2.2, -1, 1),
        y: clamp((0.5 - anchor.y) * 2.2, -1, 1),
        z: clamp((palmSpan - 0.07) / 0.22, 0, 1),
      },
      rotation: { x: pitch, y: yaw, z: roll },
      quaternion: { x: scratchQuat.x, y: scratchQuat.y, z: scratchQuat.z, w: scratchQuat.w },
      timestamp,
      confidence: clamp(confidence, 0, 1),
    },
    anchor,
    direction,
    palmSpan,
  };
}

export class HandDetection {
  constructor(
    readonly delegate: 'CPU' | 'GPU' = 'CPU',
    private mirror = true,
  ) {}

  private landmarker: HandLandmarker | null = null;
  private connections: HandConnection[] = [];
  private initializePromise: Promise<void> | null = null;
  private lastVideoTime = -1;
  private lastTimestamp = -1;
  private readonly batonRenderer = new CameraBatonRenderer();
  state: HandDetectorState = 'idle';
  errorMessage = '';

  setMirror(enabled: boolean) {
    if (this.mirror === enabled) return;
    this.mirror = enabled;
    this.batonRenderer.reset();
  }

  get isMirrored() {
    return this.mirror;
  }

  initialize(): Promise<void> {
    if (this.initializePromise) return this.initializePromise;
    this.state = 'loading';
    this.initializePromise = this.loadModel();
    return this.initializePromise;
  }

  detect(
    video: HTMLVideoElement,
    preview: HTMLCanvasElement | undefined,
    timestamp = performance.now(),
  ): HandDetectionFrame | null {
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return null;
    if (video.currentTime === this.lastVideoTime) return null;
    this.lastVideoTime = video.currentTime;

    const startedAt = performance.now();
    const aspectRatio = video.videoWidth / Math.max(1, video.videoHeight);
    let result: HandLandmarkerResult | null = null;
    if (this.landmarker) {
      const monotonicTimestamp = Math.max(timestamp, this.lastTimestamp + 1);
      this.lastTimestamp = monotonicTimestamp;
      result = this.landmarker.detectForVideo(video, monotonicTimestamp);
    }

    const landmarks = result?.landmarks[0] ?? null;
    const confidence = result?.handedness[0]?.[0]?.score ?? 0;
    const rawHandedness = result?.handedness[0]?.[0]?.categoryName ?? null;
    const handedness = resolveHandedness(rawHandedness, this.mirror);
    const measurement = landmarks
      ? measureHandLandmarks(landmarks, timestamp, confidence, { aspectRatio, mirror: this.mirror })
      : null;
    const gestureFeatures = landmarks ? extractGestureFeatures(landmarks, aspectRatio) : null;
    const modelFeatures = landmarks
      ? encodeGestureModelFrame(landmarks, handedness, { aspectRatio, mirror: this.mirror })
      : null;
    if (preview) this.drawPreview(video, preview, landmarks, measurement);
    return {
      pose: measurement?.pose ?? null,
      handCount: result?.landmarks.length ?? 0,
      handedness,
      gesture: gestureFeatures?.gesture ?? 'unknown',
      gestureConfidence: gestureFeatures ? gestureFeatures.confidence * confidence : 0,
      modelFeatures,
      durationMs: performance.now() - startedAt,
    };
  }

  close() {
    this.landmarker?.close();
    this.landmarker = null;
    this.initializePromise = null;
    this.state = 'idle';
    this.batonRenderer.reset();
  }

  private async loadModel() {
    try {
      const { FilesetResolver, HandLandmarker: HandLandmarkerClass } = await import('@mediapipe/tasks-vision');
      const fileset = await FilesetResolver.forVisionTasks('/mediapipe/wasm', false);
      this.landmarker = await HandLandmarkerClass.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: '/mediapipe/models/hand_landmarker.task',
          delegate: this.delegate,
        },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
      this.connections = HandLandmarkerClass.HAND_CONNECTIONS;
      this.state = 'ready';
    } catch (error) {
      this.state = 'error';
      this.errorMessage = error instanceof Error ? error.message : 'Hand tracking initialization failed';
      this.initializePromise = null;
      throw error;
    }
  }

  private drawPreview(
    video: HTMLVideoElement,
    canvas: HTMLCanvasElement,
    landmarks: NormalizedLandmark[] | null,
    measurement: HandMeasurement | null,
  ) {
    const scale = Math.min(1, 640 / video.videoWidth);
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      this.batonRenderer.reset();
    }
    const context = canvas.getContext('2d');
    if (!context) return;

    context.save();
    if (this.mirror) {
      context.translate(width, 0);
      context.scale(-1, 1);
    }
    context.drawImage(video, 0, 0, width, height);
    context.restore();

    const mapX = (normalizedX: number) => (this.mirror ? 1 - normalizedX : normalizedX) * width;

    if (landmarks) {
      context.save();
      context.lineCap = 'round';
      context.lineJoin = 'round';
      context.strokeStyle = '#62d39ccc';
      context.lineWidth = 2;
      for (const connection of this.connections) {
        const start = landmarks[connection.start];
        const end = landmarks[connection.end];
        if (!start || !end) continue;
        context.beginPath();
        context.moveTo(mapX(start.x), start.y * height);
        context.lineTo(mapX(end.x), end.y * height);
        context.stroke();
      }
      landmarks.forEach((landmark, index) => {
        context.fillStyle = index === 0 ? '#e7563b' : '#eaf8f1';
        context.beginPath();
        context.arc(mapX(landmark.x), landmark.y * height, index === 0 ? 5 : 3, 0, Math.PI * 2);
        context.fill();
      });
      context.restore();
    }

    if (!measurement || !landmarks) {
      this.batonRenderer.draw(context, canvas, null);
      return;
    }

    const indexKnuckle = landmarks[5];
    const pinkyKnuckle = landmarks[17];
    const gripScale = Math.hypot(
      (indexKnuckle.x - pinkyKnuckle.x) * width,
      (indexKnuckle.y - pinkyKnuckle.y) * height,
    );
    this.batonRenderer.draw(context, canvas, {
      anchor: { x: measurement.anchor.x * width, y: measurement.anchor.y * height },
      direction: measurement.direction,
      gripScale,
    });
  }
}
