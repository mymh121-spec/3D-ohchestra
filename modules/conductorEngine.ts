import { AudioEngine, type AudioPlaybackState, type SynthWaveform } from './audioEngine';
import { BatonController } from './batonController';
import { BeatTracker, type BeatEvent } from './beatTracker';
import { CameraInput, type CameraState } from './cameraInput';
import { GestureCommandDetector, type ConductorCommand } from './gestureCommands';
import type { StaticHandGesture } from './gestureFeatures';
import { mapGesture, type MappingSettings } from './gestureMapping';
import {
  GestureCommandModel,
  emptyGestureSampleCounts,
  type GestureSampleCounts,
  type GestureTrainingProgress,
  type InferenceEngine,
} from './gestureModel';
import {
  GESTURE_SEQUENCE_LENGTH,
  LearnedCommandGate,
  type GestureModelLabel,
  type GestureModelPrediction,
} from './gestureModelFeatures';
import { HandDetection, type HandDetectorState } from './handDetection';
import type { LabSession } from './labSession';
import { loadSettings, resetSettings, saveSettings } from './settingsStorage';
import type { BatonFrame, BatonPose, MappingOutput } from './types';

export type InputMode = 'simulation' | 'camera';
export type GestureModelStatus = 'loading' | 'missing' | 'ready' | 'training' | 'error';

export type TrackDisplay = {
  name: string;
  level: number;
  hasFile: boolean;
};

export type FrameSnapshot = {
  frame: BatonFrame;
  mapped: MappingOutput;
  audioMeter: number;
};

export type TrackingSnapshot = {
  mode: InputMode;
  cameraState: CameraState;
  handState: HandDetectorState;
  handDetected: boolean;
  handedness: string | null;
  handGesture: StaticHandGesture;
  gestureConfidence: number;
  gestureCommandsEnabled: boolean;
  lastCommand: string;
  beatSync: boolean;
  beatsPerBar: number;
  beatInfo: BeatEvent;
  detectionMs: number;
  handDevice: 'CPU' | 'GPU';
  handSwitching: boolean;
  mirrorCamera: boolean;
};

export type AudioSnapshot = {
  playback: AudioPlaybackState;
  waveform: SynthWaveform;
  dynamicsLevel: number;
  muted: boolean;
  tempoBpm: number;
  baseBpm: number;
  preservesPitch: boolean;
  manualPan: number;
  loop: boolean;
  trackInfo: TrackDisplay[];
  errorMessage: string;
};

export type LearningSnapshot = {
  status: GestureModelStatus;
  enabled: boolean;
  engine: InferenceEngine;
  counts: GestureSampleCounts;
  captureLabel: GestureModelLabel | null;
  captureProgress: number;
  trainingProgress: GestureTrainingProgress | null;
  prediction: GestureModelPrediction | null;
  message: string;
};

const INITIAL_FRAME: BatonFrame = {
  position: { x: 0, y: 0, z: 0.5 },
  rotation: { x: 0, y: 0, z: 0 },
  quaternion: { x: 0, y: 0, z: 0, w: 1 },
  timestamp: 0,
  confidence: 0,
  speed: 0,
  suddenStop: false,
  tracking: 'idle',
};

const INITIAL_MAPPING: MappingOutput = {
  masterGain: 0.5,
  pan: 0,
  lowEq: 0,
  midEq: 0,
  highEq: 0,
  intensity: 1,
  suddenStop: false,
};

const INITIAL_BEAT: BeatEvent = {
  index: 0,
  beatsPerBar: 4,
  bpm: null,
  confidence: 0,
  timestamp: 0,
};

export const COMMAND_LABELS: Record<ConductorCommand, string> = {
  mute: '음소거',
  unmute: '음소거 해제',
  'tempo-up': '템포 +10',
  'tempo-down': '템포 -10',
  crescendo: '크레센도',
  decrescendo: '디크레센도',
  'balance-left': '밸런스 왼쪽',
  'balance-right': '밸런스 오른쪽',
};

class StoreSlice<T> {
  private value: T;
  private readonly listeners = new Set<() => void>();

  constructor(initial: T) {
    this.value = initial;
  }

  get = (): T => this.value;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  set(next: T) {
    this.value = next;
    this.listeners.forEach((listener) => listener());
  }

  patch(partial: Partial<T>) {
    this.set({ ...this.value, ...partial });
  }
}

export class ConductorEngine {
  readonly frameStore: StoreSlice<FrameSnapshot>;
  readonly trackingStore: StoreSlice<TrackingSnapshot>;
  readonly audioStore: StoreSlice<AudioSnapshot>;
  readonly learningStore: StoreSlice<LearningSnapshot>;
  readonly mappingStore: StoreSlice<MappingSettings>;

  readonly gestureModel = new GestureCommandModel();
  labSession: LabSession | null = null;

  private readonly camera = new CameraInput();
  private handDetector: HandDetection;
  private readonly controller = new BatonController();
  private readonly audio = new AudioEngine();
  private readonly beatTracker = new BeatTracker();
  private readonly gestureCommand = new GestureCommandDetector();
  private readonly learnedCommandGate = new LearnedCommandGate();

  private videoElement: HTMLVideoElement | null = null;
  private previewCanvas: HTMLCanvasElement | null = null;
  private simulationPose: BatonPose | null = null;
  private cameraPose: BatonPose | null = null;
  private trainingCapture: { label: GestureModelLabel; frames: number[][] } | null = null;
  private captureTimer: ReturnType<typeof setTimeout> | null = null;
  private lastDetectionAt = 0;
  private lastFramePublishAt = 0;
  private animationFrame = 0;
  private runToken = 0;
  private disposed = false;

  constructor() {
    const persisted = loadSettings();
    this.handDetector = new HandDetection('CPU', persisted.mirrorCamera);
    this.controller.setSmoothing(persisted.mapping.smoothingHz);
    this.beatTracker.setBeatsPerBar(persisted.beatsPerBar);
    this.audio.setPreservesPitch(persisted.preservesPitch);
    this.audio.setBaseBpm(persisted.baseBpm);

    this.frameStore = new StoreSlice<FrameSnapshot>({
      frame: INITIAL_FRAME,
      mapped: INITIAL_MAPPING,
      audioMeter: 0,
    });
    this.mappingStore = new StoreSlice<MappingSettings>({ ...persisted.mapping });
    this.trackingStore = new StoreSlice<TrackingSnapshot>({
      mode: 'simulation',
      cameraState: 'off',
      handState: 'idle',
      handDetected: false,
      handedness: null,
      handGesture: 'unknown',
      gestureConfidence: 0,
      gestureCommandsEnabled: false,
      lastCommand: '대기',
      beatSync: false,
      beatsPerBar: persisted.beatsPerBar,
      beatInfo: { ...INITIAL_BEAT, beatsPerBar: persisted.beatsPerBar },
      detectionMs: 0,
      handDevice: 'CPU',
      handSwitching: false,
      mirrorCamera: persisted.mirrorCamera,
    });
    this.audioStore = new StoreSlice<AudioSnapshot>({
      playback: 'stopped',
      waveform: 'sine',
      dynamicsLevel: 0.7,
      muted: false,
      tempoBpm: 100,
      baseBpm: persisted.baseBpm,
      preservesPitch: persisted.preservesPitch,
      manualPan: 0,
      loop: true,
      trackInfo: this.audio.getTrackInfo(),
      errorMessage: '',
    });
    this.learningStore = new StoreSlice<LearningSnapshot>({
      status: 'loading',
      enabled: false,
      engine: 'tfjs',
      counts: emptyGestureSampleCounts(),
      captureLabel: null,
      captureProgress: 0,
      trainingProgress: null,
      prediction: null,
      message: '로컬 엔진 준비 중',
    });

    this.audio.onStateChange((state) => {
      if (!this.disposed) this.audioStore.patch({ playback: state });
    });
  }

  attachMedia(video: HTMLVideoElement | null, preview: HTMLCanvasElement | null) {
    this.videoElement = video;
    this.previewCanvas = preview;
  }

  start() {
    const token = ++this.runToken;
    this.disposed = false;
    this.audio.onStateChange((state) => {
      if (token === this.runToken && !this.disposed) this.audioStore.patch({ playback: state });
    });

    void this.gestureModel.getSampleCounts().then((counts) => {
      if (token === this.runToken && !this.disposed) this.learningStore.patch({ counts });
    }).catch(() => {
      if (token === this.runToken && !this.disposed) {
        this.learningStore.patch({ message: '학습 데이터 저장소 오류' });
      }
    });

    void this.gestureModel.initialize().then((hasModel) => {
      if (token !== this.runToken || this.disposed) return;
      this.learningStore.patch({
        status: hasModel ? 'ready' : 'missing',
        message: hasModel ? '저장된 모델 로드 완료' : '명령별 샘플을 수집하세요',
      });
    }).catch(() => {
      if (token !== this.runToken || this.disposed) return;
      this.learningStore.patch({
        status: 'error',
        message: 'TensorFlow.js 초기화 실패',
      });
    });

    cancelAnimationFrame(this.animationFrame);
    this.animationFrame = requestAnimationFrame(this.tick);
  }

  dispose() {
    this.runToken += 1;
    this.disposed = true;
    cancelAnimationFrame(this.animationFrame);
    this.animationFrame = 0;
    if (this.captureTimer) clearTimeout(this.captureTimer);
    this.captureTimer = null;
    this.labSession?.finish(false);
    this.labSession = null;
    this.camera.stop();
    this.handDetector.close();
    this.gestureModel.dispose();
    this.audio.dispose();
  }

  setSimulationPose = (pose: BatonPose) => {
    this.simulationPose = pose;
  };

  setLabSession = (session: LabSession | null) => {
    this.labSession = session;
  };

  setEngine = (engine: InferenceEngine) => {
    this.learningStore.patch({ engine });
  };

  resetRecognition = () => {
    this.gestureCommand.reset();
    this.learnedCommandGate.reset();
    this.gestureModel.resetSequence();
    this.beatTracker.reset();
  };

  changeMode = (next: InputMode) => {
    this.labSession?.finish(false);
    this.resetRecognition();
    this.trackingStore.patch({ mode: next });
  };

  setMirrorCamera = (enabled: boolean) => {
    this.handDetector.setMirror(enabled);
    this.resetRecognition();
    this.trackingStore.patch({ mirrorCamera: enabled });
    this.persistCurrentSettings();
  };

  setGestureCommandsEnabled = (enabled: boolean) => {
    this.gestureCommand.reset();
    this.learnedCommandGate.reset();
    this.gestureModel.resetSequence();
    this.trackingStore.patch({
      gestureCommandsEnabled: enabled,
      lastCommand: enabled ? '명령 대기' : '안전 잠금',
    });
  };

  setBeatSync = (enabled: boolean) => {
    this.trackingStore.patch({ beatSync: enabled });
  };

  setBeatsPerBar = (value: number) => {
    const next = Math.min(4, Math.max(2, Math.round(value)));
    this.beatTracker.setBeatsPerBar(next);
    this.trackingStore.patch({
      beatsPerBar: next,
      beatInfo: { ...INITIAL_BEAT, beatsPerBar: next },
    });
    this.persistCurrentSettings();
  };

  updateMapping = <K extends keyof MappingSettings>(key: K, value: MappingSettings[K]) => {
    const next = { ...this.mappingStore.get(), [key]: value };
    this.controller.setSmoothing(next.smoothingHz);
    this.mappingStore.set(next);
    this.persistCurrentSettings();
  };

  resetAllSettings = () => {
    const defaults = resetSettings();
    this.controller.setSmoothing(defaults.mapping.smoothingHz);
    this.beatTracker.setBeatsPerBar(defaults.beatsPerBar);
    this.handDetector.setMirror(defaults.mirrorCamera);
    this.audio.setPreservesPitch(defaults.preservesPitch);
    this.audio.setBaseBpm(defaults.baseBpm);
    this.mappingStore.set({ ...defaults.mapping });
    this.trackingStore.patch({
      mirrorCamera: defaults.mirrorCamera,
      beatsPerBar: defaults.beatsPerBar,
      beatInfo: { ...INITIAL_BEAT, beatsPerBar: defaults.beatsPerBar },
    });
    this.audioStore.patch({
      preservesPitch: defaults.preservesPitch,
      baseBpm: defaults.baseBpm,
    });
  };

  toggleCamera = async () => {
    const video = this.videoElement;
    if (!video) return;
    if (this.trackingStore.get().cameraState === 'ready') {
      this.camera.stop();
      this.cameraPose = null;
      this.resetRecognition();
      this.cancelGestureCapture('카메라가 꺼져 수집을 중단했습니다');
      this.labSession?.finish(false);
      this.trackingStore.patch({
        cameraState: 'off',
        mode: 'simulation',
        handDetected: false,
        handedness: null,
        handGesture: 'unknown',
        gestureConfidence: 0,
      });
      return;
    }

    this.trackingStore.patch({ cameraState: 'requesting' });
    const next = await this.camera.start(video);
    if (this.disposed) return;
    this.trackingStore.patch({ cameraState: next });
    if (next === 'ready') {
      this.changeMode('camera');
      void this.prepareHandDetector();
    }
  };

  prepareHandDetector = async () => {
    const detector = this.handDetector;
    if (detector.state === 'ready') {
      this.trackingStore.patch({ handState: 'ready' });
      return;
    }
    this.trackingStore.patch({ handState: 'loading' });
    try {
      await detector.initialize();
      if (!this.disposed) this.trackingStore.patch({ handState: detector.state });
    } catch {
      if (!this.disposed) this.trackingStore.patch({ handState: 'error' });
    }
  };

  switchHandDevice = async (device: 'CPU' | 'GPU') => {
    const previous = this.handDetector;
    const tracking = this.trackingStore.get();
    if (previous.state !== 'ready' || tracking.handSwitching || previous.delegate === device) return;
    this.trackingStore.patch({ handSwitching: true });
    const candidate = new HandDetection(device, tracking.mirrorCamera);
    try {
      await candidate.initialize();
      const video = this.videoElement;
      if (
        !video ||
        this.trackingStore.get().cameraState !== 'ready' ||
        this.handDetector !== previous ||
        !candidate.detect(video, undefined, performance.now())
      ) {
        throw new Error('카메라 프레임 확인 실패');
      }
      this.resetRecognition();
      this.handDetector = candidate;
      previous.close();
      this.trackingStore.patch({ handDevice: device });
    } catch {
      candidate.close();
      throw new Error('손 추적 장치 변경 실패 · 기존 장치 유지');
    } finally {
      if (!this.disposed) this.trackingStore.patch({ handSwitching: false });
    }
  };

  // Audio controls
  play = async () => {
    try {
      this.audioStore.patch({ errorMessage: '' });
      await this.audio.play();
      this.audioStore.patch({
        playback: this.audio.state,
        trackInfo: this.audio.getTrackInfo(),
      });
    } catch (error) {
      this.audioStore.patch({
        playback: this.audio.state,
        errorMessage: error instanceof Error ? error.message : '오디오 재생 실패',
      });
    }
  };

  pause = () => {
    this.audio.pause();
    this.audioStore.patch({ playback: this.audio.state });
  };

  stop = () => {
    this.audio.stop();
    this.audioStore.patch({ playback: 'stopped' });
  };

  setLoop = (enabled: boolean) => {
    this.audio.setLoop(enabled);
    this.audioStore.patch({ loop: enabled });
  };

  setPreservesPitch = (enabled: boolean) => {
    this.audio.setPreservesPitch(enabled);
    this.audioStore.patch({ preservesPitch: enabled });
    this.persistCurrentSettings();
  };

  setBaseBpm = (bpm: number) => {
    const next = Math.min(180, Math.max(60, Math.round(bpm)));
    this.audio.setBaseBpm(next);
    this.audioStore.patch({ baseBpm: next });
    this.persistCurrentSettings();
  };

  loadFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    this.audioStore.patch({ errorMessage: '' });
    try {
      await this.audio.loadFiles([...files]);
      this.audioStore.patch({
        trackInfo: this.audio.getTrackInfo(),
        playback: this.audio.state,
      });
    } catch (error) {
      this.audioStore.patch({
        playback: this.audio.state,
        errorMessage: error instanceof Error ? error.message : '오디오 파일을 불러올 수 없습니다',
      });
    }
  };

  setTrackGain = (index: number, value: number) => {
    const current = this.audioStore.get().trackInfo;
    const next = current.map((track, idx) => (idx === index ? { ...track, level: value } : track));
    this.audioStore.patch({ trackInfo: next });
    void this.audio.ensureReady().then(() => this.audio.setTrackGain(index, value));
  };

  selectWaveform = async (waveform: SynthWaveform) => {
    this.audioStore.patch({ errorMessage: '' });
    this.audio.useTestTones(waveform);
    await this.audio.play();
    this.audioStore.patch({
      waveform,
      playback: this.audio.state,
      trackInfo: this.audio.getTrackInfo(),
    });
  };

  adjustDynamics = (delta: number) => {
    const current = this.audioStore.get().dynamicsLevel;
    const next = Math.min(1, Math.max(0, Number((current + delta).toFixed(1))));
    this.audio.setDynamicsLevel(next);
    this.audioStore.patch({ dynamicsLevel: next });
  };

  toggleMute = () => {
    const next = !this.audioStore.get().muted;
    this.audio.setMuted(next);
    this.audioStore.patch({ muted: next });
  };

  adjustTempo = (delta: number) => {
    const current = this.audioStore.get().tempoBpm;
    const next = Math.min(180, Math.max(60, current + delta));
    this.audio.setTempoBpm(next);
    this.audioStore.patch({ tempoBpm: next });
  };

  adjustBalance = (delta: number) => {
    const current = this.audioStore.get().manualPan;
    const next = Math.min(1, Math.max(-1, Number((current + delta).toFixed(1))));
    this.audio.setManualPan(next);
    this.audioStore.patch({ manualPan: next });
  };

  // Learning & dataset controls
  cancelGestureCapture = (message?: string) => {
    if (this.captureTimer) clearTimeout(this.captureTimer);
    this.captureTimer = null;
    this.trainingCapture = null;
    this.learningStore.patch({
      captureLabel: null,
      captureProgress: 0,
      ...(message ? { message } : {}),
    });
  };

  startGestureCapture = (label: GestureModelLabel) => {
    const tracking = this.trackingStore.get();
    const learning = this.learningStore.get();
    if (tracking.cameraState !== 'ready' || !tracking.handDetected || learning.status === 'training') {
      this.learningStore.patch({ message: '카메라에서 손을 먼저 인식하세요' });
      return;
    }
    this.cancelGestureCapture();
    this.learningStore.patch({ captureLabel: label });
    let remaining = 2;
    const countdown = () => {
      if (this.disposed) return;
      if (remaining > 0) {
        this.learningStore.patch({ message: `${remaining}초 후 수집` });
        remaining -= 1;
        this.captureTimer = setTimeout(countdown, 1000);
        return;
      }
      this.captureTimer = null;
      this.trainingCapture = { label, frames: [] };
      this.learningStore.patch({ message: `시퀀스 수집 0/${GESTURE_SEQUENCE_LENGTH}` });
    };
    countdown();
  };

  deleteLatestSample = async (label: GestureModelLabel) => {
    try {
      const counts = await this.gestureModel.deleteLatestSample(label);
      if (this.disposed) return;
      this.learningStore.patch({
        counts,
        message: `${label === 'unknown' ? '기타 / 대기' : COMMAND_LABELS[label]} 최근 샘플 삭제 완료`,
      });
    } catch {
      if (!this.disposed) this.learningStore.patch({ message: '샘플 삭제 실패' });
    }
  };

  exportDataset = () => this.gestureModel.exportDataset();

  importDataset = async (jsonText: string) => {
    try {
      const counts = await this.gestureModel.importDataset(jsonText, 'merge');
      if (this.disposed) return;
      const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
      this.learningStore.patch({
        counts,
        message: `데이터셋 불러오기 완료 · 총 ${total}개`,
      });
    } catch (error) {
      if (!this.disposed) {
        this.learningStore.patch({
          message: error instanceof Error ? error.message : '데이터셋 불러오기 실패',
        });
      }
    }
  };

  setGestureModelEnabled = (enabled: boolean) => {
    const next = enabled && this.gestureModel.hasModel;
    this.gestureCommand.reset();
    this.learnedCommandGate.reset();
    this.gestureModel.resetSequence();
    this.learningStore.patch({
      enabled: next,
      prediction: null,
      message: next ? '학습 모델 명령 대기' : '규칙 기반 명령 사용',
    });
  };

  trainGestureModel = async () => {
    this.cancelGestureCapture();
    this.setGestureModelEnabled(false);
    this.gestureModel.selectTf();
    this.learningStore.patch({
      engine: 'tfjs',
      status: 'training',
      trainingProgress: null,
      message: 'TCN 모델 학습 준비 중',
    });
    try {
      const result = await this.gestureModel.train((progress) => {
        if (this.disposed) return;
        this.learningStore.patch({
          trainingProgress: progress,
          message: `학습 ${progress.epoch}/${progress.epochs} · 학습 ${Math.round(progress.trainAccuracy * 100)}% / 검증 ${Math.round(progress.accuracy * 100)}%`,
        });
      });
      if (this.disposed) return;
      const splitTag = result.sessionSeparated ? '세션 분리 검증' : '단일 세션 검증';
      this.learningStore.patch({
        status: 'ready',
        message: `학습 완료 · ${result.sampleCount}개 · ${splitTag} ${Math.round(result.accuracy * 100)}%`,
      });
    } catch (error) {
      if (this.disposed) return;
      this.learningStore.patch({
        status: this.gestureModel.hasModel ? 'ready' : 'error',
        message: error instanceof Error ? error.message : '모델 학습 실패',
      });
    }
  };

  clearGestureLearning = async () => {
    if (typeof window !== 'undefined' && !window.confirm('저장된 학습 데이터와 모델을 모두 삭제할까요?')) {
      return;
    }
    this.cancelGestureCapture();
    this.setGestureModelEnabled(false);
    this.learningStore.patch({ engine: 'tfjs', message: '로컬 학습 데이터 삭제 중' });
    try {
      await this.gestureModel.clearModel();
      const counts = await this.gestureModel.clearSamples();
      if (this.disposed) return;
      this.learningStore.patch({
        counts,
        trainingProgress: null,
        prediction: null,
        status: 'missing',
        message: '로컬 학습 데이터 초기화 완료',
      });
    } catch {
      if (!this.disposed) {
        this.learningStore.patch({
          status: 'error',
          message: '로컬 학습 데이터 초기화 실패',
        });
      }
    }
  };

  private persistCurrentSettings() {
    const tracking = this.trackingStore.get();
    const audio = this.audioStore.get();
    saveSettings({
      mapping: this.mappingStore.get(),
      mirrorCamera: tracking.mirrorCamera,
      beatsPerBar: tracking.beatsPerBar,
      preservesPitch: audio.preservesPitch,
      baseBpm: audio.baseBpm,
    });
  }

  private executeGestureCommand(command: ConductorCommand) {
    if (this.labSession) {
      this.labSession.record(command, performance.now());
      return;
    }
    const tracking = this.trackingStore.get();
    if (!tracking.gestureCommandsEnabled || tracking.mode !== 'camera') return;
    this.trackingStore.patch({ lastCommand: COMMAND_LABELS[command] });
    switch (command) {
      case 'mute':
        this.audio.setMuted(true);
        this.audioStore.patch({ muted: true });
        break;
      case 'unmute':
        this.audio.setMuted(false);
        this.audioStore.patch({ muted: false });
        break;
      case 'tempo-up':
        this.adjustTempo(10);
        break;
      case 'tempo-down':
        this.adjustTempo(-10);
        break;
      case 'crescendo':
        this.adjustDynamics(0.1);
        break;
      case 'decrescendo':
        this.adjustDynamics(-0.1);
        break;
      case 'balance-left':
        this.adjustBalance(-0.2);
        break;
      case 'balance-right':
        this.adjustBalance(0.2);
        break;
    }
  }

  private tick = (now: number) => {
    if (this.disposed) return;
    const tracking = this.trackingStore.get();
    const activeMode = tracking.mode;

    this.labSession?.tick(now, this.resetRecognition);
    if (activeMode === 'simulation') {
      this.labSession?.observe(this.simulationPose, now);
    }

    // 33ms (~30fps) cadence cuts tracking & command latency while HandDetection skips duplicate video frames.
    if (
      tracking.cameraState === 'ready' &&
      this.videoElement &&
      now - this.lastDetectionAt >= 33
    ) {
      this.lastDetectionAt = now;
      const detection = this.handDetector.detect(this.videoElement, this.previewCanvas ?? undefined, now);
      if (detection) {
        if (activeMode === 'camera') this.labSession?.observe(detection.pose, now);

        const detected = detection.handCount > 0;
        if (
          tracking.handDetected !== detected ||
          tracking.handedness !== detection.handedness ||
          tracking.handGesture !== detection.gesture ||
          Math.abs(tracking.gestureConfidence - detection.gestureConfidence) > 0.02 ||
          Math.abs(tracking.detectionMs - detection.durationMs) > 0.4
        ) {
          this.trackingStore.patch({
            handDetected: detected,
            handedness: detection.handedness,
            handGesture: detection.gesture,
            gestureConfidence: detection.gestureConfidence,
            detectionMs: detection.durationMs,
          });
        }

        const activeCapture = this.trainingCapture;
        const collecting = activeCapture !== null;
        if (activeCapture && detection.modelFeatures) {
          activeCapture.frames.push([...detection.modelFeatures]);
          const captured = activeCapture.frames.length;
          this.learningStore.patch({
            captureProgress: captured / GESTURE_SEQUENCE_LENGTH,
            message: `시퀀스 수집 ${captured}/${GESTURE_SEQUENCE_LENGTH}`,
          });
          if (captured >= GESTURE_SEQUENCE_LENGTH) {
            const completed = {
              label: activeCapture.label,
              frames: activeCapture.frames.slice(0, GESTURE_SEQUENCE_LENGTH),
            };
            this.trainingCapture = null;
            this.learningStore.patch({ captureLabel: null, captureProgress: 0 });
            void this.gestureModel.addSample(completed.label, completed.frames).then((counts) => {
              if (this.disposed) return;
              this.learningStore.patch({
                counts,
                message: `${completed.label === 'unknown' ? '기타 / 대기' : COMMAND_LABELS[completed.label]} 샘플 저장 완료`,
              });
            }).catch(() => {
              if (!this.disposed) this.learningStore.patch({ message: '샘플 저장 실패' });
            });
          }
        }

        const learning = this.learningStore.get();
        if (detection.pose) {
          this.cameraPose = detection.pose;
          if (collecting) {
            this.gestureCommand.reset();
            this.learnedCommandGate.release();
          } else if (
            activeMode === 'camera' &&
            (this.labSession?.evaluating ?? tracking.gestureCommandsEnabled)
          ) {
            let command: ConductorCommand | null = null;
            if (learning.enabled && this.gestureModel.hasModel) {
              this.gestureCommand.reset();
              if (detection.modelFeatures) {
                const capturedAt = now;
                void this.gestureModel.predictFrame(detection.modelFeatures).then((prediction) => {
                  if (!prediction || this.disposed) return;
                  const completedAt = performance.now();
                  if (completedAt - capturedAt > 400) {
                    this.learnedCommandGate.release();
                    return;
                  }
                  this.learningStore.patch({ prediction });
                  const action = this.learnedCommandGate.update(prediction, completedAt);
                  if (action) this.executeGestureCommand(action);
                }).catch(() => {
                  if (this.disposed) return;
                  this.labSession?.finish(false);
                  this.resetRecognition();
                  this.learningStore.patch({
                    engine: 'tfjs',
                    message: '추론 오류 · TensorFlow.js로 복귀',
                  });
                });
              } else {
                this.gestureModel.resetSequence();
                this.learnedCommandGate.release();
              }
            } else {
              this.gestureModel.resetSequence();
              this.learnedCommandGate.release();
              command = this.gestureCommand.update({
                gesture: detection.gesture,
                confidence: detection.gestureConfidence,
                position: detection.pose.position,
                timestamp: now,
              });
            }
            if (command) this.executeGestureCommand(command);
          } else {
            this.gestureCommand.reset();
            this.gestureModel.resetSequence();
            this.learnedCommandGate.release();
          }
        } else {
          this.gestureCommand.update(null);
          this.gestureModel.resetSequence();
          this.learnedCommandGate.release();
        }
      }
    }

    const mappingSettings = this.mappingStore.get();
    const measurement = activeMode === 'simulation'
      ? this.simulationPose
      : this.cameraPose && now - this.cameraPose.timestamp < 420
        ? this.cameraPose
        : null;
    const nextFrame = this.controller.update(measurement, now);
    const nextMapping = mapGesture(nextFrame, mappingSettings);
    const beat = this.beatTracker.update(nextFrame.tracking === 'idle' ? null : nextFrame);

    if (beat) {
      this.trackingStore.patch({ beatInfo: beat });
      if (!this.labSession && tracking.beatSync && beat.bpm && beat.confidence >= 0.45) {
        this.audio.setTempoBpm(beat.bpm);
        this.audioStore.patch({ tempoBpm: beat.bpm });
      }
    }

    if (!this.labSession) {
      this.audio.applyMapping(nextMapping, mappingSettings.rampSeconds);
      if (nextFrame.suddenStop) {
        this.audio.handleSuddenStop(mappingSettings.suddenStopAction);
      }
    }

    if (now - this.lastFramePublishAt >= 50) {
      this.lastFramePublishAt = now;
      this.frameStore.set({
        frame: nextFrame,
        mapped: nextMapping,
        audioMeter: this.audio.getMeterLevel(),
      });
    }

    this.animationFrame = requestAnimationFrame(this.tick);
  };
}
