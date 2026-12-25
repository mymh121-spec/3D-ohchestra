import type { MappingOutput } from './types';

export type AudioPlaybackState = 'stopped' | 'playing' | 'paused';
export type SynthWaveform = 'sine' | 'triangle' | 'square';

type MediaElementWithPitch = HTMLAudioElement & {
  preservesPitch?: boolean;
  mozPreservesPitch?: boolean;
  webkitPreservesPitch?: boolean;
};

type TrackChain = {
  pulse: GainNode;
  gain: GainNode;
  low: BiquadFilterNode;
  mid: BiquadFilterNode;
  high: BiquadFilterNode;
  pan: StereoPannerNode;
  source: AudioBufferSourceNode | OscillatorNode | null;
  buffer: AudioBuffer | null;
  mediaElement: MediaElementWithPitch | null;
  mediaSource: MediaElementAudioSourceNode | null;
  objectUrl: string | null;
  name: string;
  level: number;
};

const SYNTH_FREQUENCIES = [440, 880, 1320];
const SYNTH_NAMES = ['A4 Base 440', '2nd Harmonic 880', '3rd Harmonic 1320'];
const DEFAULT_LEVELS = [0.34, 0.24, 0.16];
const DYNAMICS_RAMP_TAU = 0.27; // ~0.8s settling time (3 * tau)
const MUTE_RAMP_TAU = 0.025;

function setElementPreservesPitch(element: MediaElementWithPitch, enabled: boolean) {
  element.preservesPitch = enabled;
  if ('mozPreservesPitch' in element) element.mozPreservesPitch = enabled;
  if ('webkitPreservesPitch' in element) element.webkitPreservesPitch = enabled;
}

function loadAudioElement(url: string): Promise<MediaElementWithPitch> {
  return new Promise((resolve, reject) => {
    const element = new Audio() as MediaElementWithPitch;
    element.preload = 'auto';
    element.src = url;
    const cleanup = () => {
      element.removeEventListener('loadedmetadata', onReady);
      element.removeEventListener('error', onError);
    };
    const onReady = () => {
      cleanup();
      resolve(element);
    };
    const onError = () => {
      cleanup();
      reject(new Error('오디오 파일을 디코딩할 수 없습니다'));
    };
    element.addEventListener('loadedmetadata', onReady, { once: true });
    element.addEventListener('error', onError, { once: true });
    element.load();
  });
}

export class AudioEngine {
  private context: AudioContext | null = null;
  private gestureGain: GainNode | null = null;
  private dynamicsGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private analyser: AnalyserNode | null = null;
  private meterBuffer = new Uint8Array(512);
  private tracks: TrackChain[] = [];
  private playbackState: AudioPlaybackState = 'stopped';
  private loop = true;
  private pausedOffset = 0;
  private startedAt = 0;
  private requestedMasterGain = 0.5;
  private duckUntil = 0;
  private synthWaveform: SynthWaveform = 'sine';
  private muted = false;
  private dynamicsLevel = 0.7;
  private tempoBpm = 100;
  private baseBpm = 100;
  private preservesPitch = true;
  private manualPan = 0;
  private gesturePan = 0;
  private tempoLfo: OscillatorNode | null = null;
  private tempoDepth: GainNode | null = null;
  private stateListener: ((state: AudioPlaybackState) => void) | null = null;

  get state() { return this.playbackState; }
  get isLooping() { return this.loop; }
  get waveform() { return this.synthWaveform; }
  get isMuted() { return this.muted; }
  get dynamics() { return this.dynamicsLevel; }
  get tempo() { return this.tempoBpm; }
  get referenceBpm() { return this.baseBpm; }
  get pitchPreserved() { return this.preservesPitch; }
  get balance() { return this.manualPan; }

  onStateChange(listener: ((state: AudioPlaybackState) => void) | null) {
    this.stateListener = listener;
  }

  getTrackInfo() {
    return Array.from({ length: 3 }, (_, index) => ({
      name: this.tracks[index]?.name ?? SYNTH_NAMES[index],
      level: this.tracks[index]?.level ?? DEFAULT_LEVELS[index],
      hasFile: Boolean(this.tracks[index]?.buffer || this.tracks[index]?.mediaElement),
    }));
  }

  async ensureReady() {
    if (!this.context) this.createGraph();
    if (this.context?.state === 'suspended') await this.context.resume();
  }

  async play() {
    await this.ensureReady();
    if (!this.context || this.playbackState === 'playing') return;
    await this.startSources(this.pausedOffset);
    this.startedAt = this.context.currentTime;
    this.setPlaybackState('playing');
  }

  pause() {
    if (!this.context || this.playbackState !== 'playing') return;
    this.pausedOffset = this.getCurrentOffset();
    this.stopSources(false);
    this.setPlaybackState('paused');
  }

  stop() {
    this.stopSources(true);
    this.pausedOffset = 0;
    this.startedAt = 0;
    this.setPlaybackState('stopped');
  }

  setMuted(muted: boolean) {
    this.muted = muted;
    if (!this.context || !this.dynamicsGain) return;
    const target = muted ? 0 : this.dynamicsLevel;
    this.ramp(this.dynamicsGain.gain, target, this.context.currentTime, MUTE_RAMP_TAU);
  }

  setDynamicsLevel(level: number) {
    this.dynamicsLevel = Math.min(1, Math.max(0, level));
    if (!this.context || !this.dynamicsGain || this.muted) return;
    // Separate dynamicsGain guarantees 60fps gesture mapping never cancels the 0.8s ramp.
    this.ramp(this.dynamicsGain.gain, this.dynamicsLevel, this.context.currentTime, DYNAMICS_RAMP_TAU);
  }

  setPreservesPitch(enabled: boolean) {
    this.preservesPitch = enabled;
    this.tracks.forEach((track) => {
      if (track.mediaElement) setElementPreservesPitch(track.mediaElement, enabled);
    });
  }

  setBaseBpm(bpm: number) {
    const nextBase = Math.min(180, Math.max(60, Math.round(bpm)));
    if (this.context && this.playbackState === 'playing') {
      this.pausedOffset = this.getCurrentOffset();
      this.startedAt = this.context.currentTime;
    }
    this.baseBpm = nextBase;
    this.applyPlaybackRate();
  }

  setTempoBpm(bpm: number) {
    const nextTempo = Math.min(180, Math.max(60, Math.round(bpm)));
    if (this.context && this.playbackState === 'playing') {
      this.pausedOffset = this.getCurrentOffset();
      this.startedAt = this.context.currentTime;
    }
    this.tempoBpm = nextTempo;
    if (!this.context) return;
    const now = this.context.currentTime;
    this.tempoLfo?.frequency.setTargetAtTime(nextTempo / 60, now, 0.025);
    this.applyPlaybackRate();
  }

  setManualPan(pan: number) {
    this.manualPan = Math.min(1, Math.max(-1, pan));
    if (!this.context) return;
    const target = Math.min(1, Math.max(-1, this.gesturePan + this.manualPan));
    this.tracks.forEach((track) => this.ramp(track.pan.pan, target, this.context!.currentTime, 0.025));
  }

  setLoop(enabled: boolean) {
    this.loop = enabled;
    this.tracks.forEach((track) => {
      if (track.source instanceof AudioBufferSourceNode) track.source.loop = enabled;
      if (track.mediaElement) track.mediaElement.loop = enabled;
    });
  }

  async loadFiles(files: File[]) {
    await this.ensureReady();
    if (!this.context) return;
    const selected = files.slice(0, 3);
    if (!selected.length) return;

    const useMediaElements =
      typeof Audio !== 'undefined' &&
      typeof URL !== 'undefined' &&
      typeof URL.createObjectURL === 'function' &&
      typeof this.context.createMediaElementSource === 'function';

    // Validate and decode all selected files before mutating active tracks so failures leave audio intact.
    const staged: Array<{
      name: string;
      buffer: AudioBuffer | null;
      mediaElement: MediaElementWithPitch | null;
      objectUrl: string | null;
    }> = [];

    try {
      for (const file of selected) {
        if (useMediaElements) {
          const objectUrl = URL.createObjectURL(file);
          try {
            const mediaElement = await loadAudioElement(objectUrl);
            staged.push({ name: file.name, buffer: null, mediaElement, objectUrl });
          } catch (error) {
            URL.revokeObjectURL(objectUrl);
            throw new Error(`'${file.name}' 로드 실패: ${error instanceof Error ? error.message : '지원하지 않는 형식'}`);
          }
        } else {
          try {
            const buffer = await this.context.decodeAudioData(await file.arrayBuffer());
            staged.push({ name: file.name, buffer, mediaElement: null, objectUrl: null });
          } catch {
            throw new Error(`'${file.name}' 오디오 디코딩 실패`);
          }
        }
      }
    } catch (error) {
      for (const item of staged) {
        if (item.objectUrl) URL.revokeObjectURL(item.objectUrl);
      }
      throw error;
    }

    const wasPlaying = this.playbackState === 'playing';
    if (wasPlaying) this.stopSources(true);
    this.pausedOffset = 0;
    this.startedAt = 0;

    staged.forEach((item, index) => {
      const track = this.tracks[index];
      this.releaseTrackMedia(track);
      track.buffer = item.buffer;
      track.name = item.name;
      if (item.mediaElement) {
        setElementPreservesPitch(item.mediaElement, this.preservesPitch);
        item.mediaElement.loop = this.loop;
        item.mediaElement.playbackRate = this.getPlaybackRate();
        item.mediaElement.onended = () => this.handleTrackEnded();
        const mediaSource = this.context!.createMediaElementSource(item.mediaElement);
        mediaSource.connect(track.pulse);
        track.mediaElement = item.mediaElement;
        track.mediaSource = mediaSource;
        track.objectUrl = item.objectUrl;
      }
    });

    if (wasPlaying) {
      await this.startSources(0);
      this.startedAt = this.context.currentTime;
    }
  }

  useTestTones(waveform: SynthWaveform = this.synthWaveform) {
    this.synthWaveform = waveform;
    const wasPlaying = this.playbackState === 'playing';
    if (wasPlaying) this.stopSources(true);
    this.tracks.forEach((track, index) => {
      this.releaseTrackMedia(track);
      track.buffer = null;
      track.name = SYNTH_NAMES[index];
    });
    this.pausedOffset = 0;
    if (wasPlaying) {
      void this.startSources(0);
      if (this.context) this.startedAt = this.context.currentTime;
    }
  }

  setTrackGain(index: number, gain: number) {
    const track = this.tracks[index];
    if (!track || !this.context) return;
    track.level = Math.min(1, Math.max(0, gain));
    track.gain.gain.setTargetAtTime(track.level, this.context.currentTime, 0.035);
  }

  applyMapping(mapping: MappingOutput, rampSeconds: number) {
    if (!this.context || !this.gestureGain) return;
    const now = this.context.currentTime;
    this.requestedMasterGain = mapping.masterGain;
    this.gesturePan = mapping.pan;
    const gestureTarget = performance.now() < this.duckUntil
      ? mapping.masterGain * 0.12
      : mapping.masterGain;
    const panTarget = Math.min(1, Math.max(-1, mapping.pan + this.manualPan));
    const timeConstant = Math.max(0.012, rampSeconds / 3);
    this.ramp(this.gestureGain.gain, gestureTarget, now, timeConstant);
    this.tracks.forEach((track) => {
      this.ramp(track.pan.pan, panTarget, now, timeConstant);
      this.ramp(track.low.gain, mapping.lowEq, now, timeConstant);
      this.ramp(track.mid.gain, mapping.midEq, now, timeConstant);
      this.ramp(track.high.gain, mapping.highEq, now, timeConstant);
    });
  }

  handleSuddenStop(action: 'off' | 'duck' | 'pause') {
    if (action === 'pause') this.pause();
    if (action === 'duck') this.duckUntil = performance.now() + 320;
  }

  getMeterLevel() {
    if (!this.analyser) return 0;
    if (this.meterBuffer.length !== this.analyser.fftSize) {
      this.meterBuffer = new Uint8Array(this.analyser.fftSize);
    }
    this.analyser.getByteTimeDomainData(this.meterBuffer);
    let sumSquares = 0;
    for (let index = 0; index < this.meterBuffer.length; index += 1) {
      const normalized = (this.meterBuffer[index] - 128) / 128;
      sumSquares += normalized * normalized;
    }
    const rms = Math.sqrt(sumSquares / this.meterBuffer.length);
    return Math.min(1, rms * 3.2);
  }

  dispose() {
    this.stop();
    this.tracks.forEach((track) => this.releaseTrackMedia(track));
    this.tracks = [];
    this.stateListener = null;
    void this.context?.close();
    this.context = null;
    this.gestureGain = null;
    this.dynamicsGain = null;
    this.compressor = null;
    this.analyser = null;
  }

  private createGraph() {
    this.context = new AudioContext({ latencyHint: 'interactive' });
    this.gestureGain = this.context.createGain();
    this.gestureGain.gain.value = this.requestedMasterGain;
    this.dynamicsGain = this.context.createGain();
    this.dynamicsGain.gain.value = this.muted ? 0 : this.dynamicsLevel;
    this.compressor = this.context.createDynamicsCompressor();
    this.compressor.threshold.value = -8;
    this.compressor.knee.value = 8;
    this.compressor.ratio.value = 4;
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 512;
    this.meterBuffer = new Uint8Array(this.analyser.fftSize);
    this.gestureGain
      .connect(this.dynamicsGain)
      .connect(this.compressor)
      .connect(this.analyser)
      .connect(this.context.destination);
    this.tracks = Array.from({ length: 3 }, (_, index) => this.createTrack(index));
  }

  private createTrack(index: number): TrackChain {
    const context = this.context!;
    const pulse = context.createGain();
    const gain = context.createGain();
    const low = context.createBiquadFilter();
    const mid = context.createBiquadFilter();
    const high = context.createBiquadFilter();
    const pan = context.createStereoPanner();
    const level = DEFAULT_LEVELS[index];
    gain.gain.value = level;
    low.type = 'lowshelf';
    low.frequency.value = 250;
    mid.type = 'peaking';
    mid.frequency.value = 1100;
    mid.Q.value = 0.8;
    high.type = 'highshelf';
    high.frequency.value = 4200;
    pulse.connect(gain).connect(low).connect(mid).connect(high).connect(pan).connect(this.gestureGain!);
    return {
      pulse,
      gain,
      low,
      mid,
      high,
      pan,
      source: null,
      buffer: null,
      mediaElement: null,
      mediaSource: null,
      objectUrl: null,
      name: SYNTH_NAMES[index],
      level,
    };
  }

  private async startSources(offset: number) {
    if (!this.context) return;
    this.stopSources(false);
    let hasSynthSource = false;
    const playPromises: Promise<void>[] = [];

    this.tracks.forEach((track, index) => {
      if (track.mediaElement) {
        const duration = track.mediaElement.duration;
        const startPos = Number.isFinite(duration) && duration > 0 ? offset % duration : 0;
        track.mediaElement.loop = this.loop;
        setElementPreservesPitch(track.mediaElement, this.preservesPitch);
        track.mediaElement.playbackRate = this.getPlaybackRate();
        track.mediaElement.currentTime = startPos;
        track.pulse.gain.value = 1;
        playPromises.push(track.mediaElement.play().catch(() => undefined));
      } else if (track.buffer) {
        const source = this.context!.createBufferSource();
        source.buffer = track.buffer;
        source.loop = this.loop;
        source.playbackRate.value = this.getPlaybackRate();
        source.onended = () => {
          if (track.source === source) {
            track.source = null;
            this.handleTrackEnded();
          }
        };
        track.pulse.gain.value = 1;
        source.connect(track.pulse);
        const startPos = track.buffer.duration > 0 ? offset % track.buffer.duration : 0;
        source.start(0, startPos);
        track.source = source;
      } else {
        const oscillator = this.context!.createOscillator();
        oscillator.type = this.synthWaveform;
        oscillator.frequency.value = SYNTH_FREQUENCIES[index];
        track.pulse.gain.value = 0.72;
        oscillator.connect(track.pulse);
        oscillator.start();
        track.source = oscillator;
        hasSynthSource = true;
      }
    });

    if (hasSynthSource) this.startTempoPulse();
    if (playPromises.length) await Promise.all(playPromises);
  }

  private stopSources(resetPosition: boolean) {
    if (this.tempoLfo) {
      try { this.tempoLfo.stop(); } catch { /* already stopped */ }
      this.tempoLfo.disconnect();
      this.tempoDepth?.disconnect();
      this.tempoLfo = null;
      this.tempoDepth = null;
    }
    this.tracks.forEach((track) => {
      if (track.mediaElement) {
        track.mediaElement.pause();
        if (resetPosition) track.mediaElement.currentTime = 0;
      }
      if (!track.source) return;
      const source = track.source;
      track.source = null;
      if ('onended' in source) source.onended = null;
      try { source.stop(); } catch { /* already stopped */ }
      source.disconnect();
    });
  }

  private releaseTrackMedia(track: TrackChain) {
    if (track.mediaElement) {
      track.mediaElement.pause();
      track.mediaElement.onended = null;
      track.mediaElement.removeAttribute('src');
      track.mediaElement.load();
      track.mediaElement = null;
    }
    if (track.mediaSource) {
      track.mediaSource.disconnect();
      track.mediaSource = null;
    }
    if (track.objectUrl) {
      URL.revokeObjectURL(track.objectUrl);
      track.objectUrl = null;
    }
  }

  private startTempoPulse() {
    if (!this.context) return;
    const lfo = this.context.createOscillator();
    const depth = this.context.createGain();
    // Smooth sinusoidal pulse avoids hard click/pop transients caused by square-wave gain steps.
    lfo.type = 'sine';
    lfo.frequency.value = this.tempoBpm / 60;
    depth.gain.value = 0.26;
    lfo.connect(depth);
    this.tracks.forEach((track) => {
      if (track.source instanceof OscillatorNode) depth.connect(track.pulse.gain);
    });
    lfo.start();
    this.tempoLfo = lfo;
    this.tempoDepth = depth;
  }

  private handleTrackEnded() {
    if (this.loop || this.playbackState !== 'playing') return;
    const anyStillPlaying = this.tracks.some((track) => {
      if (track.mediaElement) return !track.mediaElement.ended && !track.mediaElement.paused;
      return track.source !== null;
    });
    if (!anyStillPlaying) {
      this.pausedOffset = 0;
      this.startedAt = 0;
      this.setPlaybackState('stopped');
    }
  }

  private applyPlaybackRate() {
    if (!this.context) return;
    const now = this.context.currentTime;
    const rate = this.getPlaybackRate();
    this.tracks.forEach((track) => {
      if (track.mediaElement) track.mediaElement.playbackRate = rate;
      if (track.source instanceof AudioBufferSourceNode) {
        track.source.playbackRate.setTargetAtTime(rate, now, 0.025);
      }
    });
  }

  private setPlaybackState(next: AudioPlaybackState) {
    if (this.playbackState === next) return;
    this.playbackState = next;
    this.stateListener?.(next);
  }

  private getCurrentOffset() {
    if (!this.context || this.playbackState !== 'playing') return this.pausedOffset;
    const mediaTrack = this.tracks.find((track) => track.mediaElement);
    if (mediaTrack?.mediaElement) return mediaTrack.mediaElement.currentTime;
    return Math.max(0, this.pausedOffset + (this.context.currentTime - this.startedAt) * this.getPlaybackRate());
  }

  private getPlaybackRate() {
    return Math.min(2, Math.max(0.5, this.tempoBpm / this.baseBpm));
  }

  private ramp(parameter: AudioParam, value: number, now: number, timeConstant: number) {
    parameter.cancelScheduledValues(now);
    parameter.setTargetAtTime(value, now, timeConstant);
  }
}
