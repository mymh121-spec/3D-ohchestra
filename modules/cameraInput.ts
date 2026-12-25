export type CameraState = 'off' | 'requesting' | 'ready' | 'denied' | 'unavailable' | 'error';

export class CameraInput {
  private stream: MediaStream | null = null;
  private video: HTMLVideoElement | null = null;
  private requestToken = 0;

  async start(video: HTMLVideoElement): Promise<CameraState> {
    const token = ++this.requestToken;
    this.releaseStream();
    if (!navigator.mediaDevices?.getUserMedia) return 'unavailable';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 60 },
        },
        audio: false,
      });
      if (token !== this.requestToken) {
        stream.getTracks().forEach((track) => track.stop());
        return 'off';
      }
      this.stream = stream;
      this.video = video;
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      if (token !== this.requestToken) {
        this.releaseStream();
        return 'off';
      }
      return 'ready';
    } catch (error) {
      if (token !== this.requestToken) return 'off';
      this.releaseStream();
      const name = error instanceof DOMException ? error.name : '';
      if (name === 'NotAllowedError' || name === 'SecurityError') return 'denied';
      if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'unavailable';
      return 'error';
    }
  }

  stop() {
    this.requestToken += 1;
    this.releaseStream();
  }

  isActive() {
    return Boolean(this.stream?.getVideoTracks().some((track) => track.readyState === 'live'));
  }

  private releaseStream() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
  }
}
