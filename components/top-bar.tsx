import { useSyncExternalStore } from 'react';
import { Camera, MousePointer2, Radio } from 'lucide-react';
import type { CameraState } from '@/modules/cameraInput';
import type { ConductorEngine } from '@/modules/conductorEngine';
import type { HandDetectorState } from '@/modules/handDetection';

export const CAMERA_LABELS: Record<CameraState, string> = {
  off: '카메라 OFF',
  requesting: '권한 요청 중',
  ready: '카메라 준비됨',
  denied: '카메라 권한 거부됨',
  unavailable: '사용 가능한 카메라 없음',
  error: '카메라 연결 오류',
};

export const HAND_STATE_LABELS: Record<HandDetectorState, string> = {
  idle: '손 모델 대기',
  loading: '손 모델 준비 중',
  ready: '손 미검출',
  error: '손 모델 오류',
};

export function TopBar({ engine }: { engine: ConductorEngine }) {
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);

  const handTrackingLabel = tracking.handDetected
    ? `${tracking.handedness === 'Left' ? '왼손' : tracking.handedness === 'Right' ? '오른손' : '손'} 추적 중`
    : HAND_STATE_LABELS[tracking.handState];
  const trackingLabel = tracking.mode === 'simulation'
    ? '시뮬레이션 입력'
    : tracking.cameraState !== 'ready'
      ? CAMERA_LABELS[tracking.cameraState]
      : handTrackingLabel;

  const statusTone = tracking.mode === 'simulation' || tracking.handDetected
    ? 'ok'
    : tracking.cameraState === 'denied' || tracking.cameraState === 'error' || tracking.handState === 'error'
      ? 'error'
      : 'warn';

  return (
    <header className="topbar">
      <div className="brand-lockup">
        <span className="brand-mark" aria-hidden="true"><Radio size={18} /></span>
        <div>
          <h1>GESTURE CONDUCTOR</h1>
          <p>맨손 3D 지휘 · 실시간 오디오 믹싱</p>
        </div>
      </div>
      <div className="topbar-actions">
        <div className="mode-switch" aria-label="입력 모드">
          <button
            type="button"
            className={tracking.mode === 'simulation' ? 'active' : ''}
            onClick={() => engine.changeMode('simulation')}
          >
            <MousePointer2 /> SIM
          </button>
          <button
            type="button"
            className={tracking.mode === 'camera' ? 'active' : ''}
            onClick={() => engine.changeMode('camera')}
            disabled={tracking.cameraState !== 'ready'}
          >
            <Camera /> CAM
          </button>
        </div>
        <div className={`status-strip ${statusTone}`} aria-live="polite">
          <span className="status-dot" />
          {trackingLabel}
        </div>
      </div>
    </header>
  );
}
