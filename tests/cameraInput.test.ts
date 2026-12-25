import { afterEach, describe, expect, it, vi } from 'vitest';
import { CameraInput } from '../modules/cameraInput';

const originalMediaDevices = navigator.mediaDevices;

afterEach(() => {
  Object.defineProperty(navigator, 'mediaDevices', {
    value: originalMediaDevices,
    configurable: true,
    writable: true,
  });
});

describe('CameraInput lifecycle', () => {
  it('stops newly granted tracks if stop() is called while getUserMedia is pending', async () => {
    const trackStop = vi.fn();
    let resolveStream!: (stream: MediaStream) => void;
    const pending = new Promise<MediaStream>((resolve) => { resolveStream = resolve; });

    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: () => pending },
      configurable: true,
      writable: true,
    });

    const camera = new CameraInput();
    const video = { srcObject: null, muted: false, playsInline: false, play: vi.fn(async () => {}) } as unknown as HTMLVideoElement;

    const startPromise = camera.start(video);
    camera.stop();
    resolveStream({ getTracks: () => [{ stop: trackStop, readyState: 'live' }] } as unknown as MediaStream);

    const state = await startPromise;
    expect(state).toBe('off');
    expect(trackStop).toHaveBeenCalledTimes(1);
    expect(video.srcObject).toBeNull();
  });

  it('clears video.srcObject and stops tracks on stop()', async () => {
    const trackStop = vi.fn();
    const stream = {
      getTracks: () => [{ stop: trackStop, readyState: 'live' }],
      getVideoTracks: () => [{ stop: trackStop, readyState: 'live' }],
    } as unknown as MediaStream;

    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: async () => stream },
      configurable: true,
      writable: true,
    });

    const camera = new CameraInput();
    const video = { srcObject: null, muted: false, playsInline: false, play: vi.fn(async () => {}) } as unknown as HTMLVideoElement;

    const state = await camera.start(video);
    expect(state).toBe('ready');
    expect(video.srcObject).toBe(stream);

    camera.stop();
    expect(trackStop).toHaveBeenCalledTimes(1);
    expect(video.srcObject).toBeNull();
  });
});
