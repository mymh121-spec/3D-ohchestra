import { useState, useSyncExternalStore, type RefObject } from 'react';
import { Camera, CameraOff, Eye, EyeOff, FlipHorizontal2 } from 'lucide-react';
import { CAMERA_LABELS, HAND_STATE_LABELS } from '@/components/top-bar';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import type { ConductorEngine } from '@/modules/conductorEngine';
import type { StaticHandGesture } from '@/modules/gestureFeatures';

const GESTURE_LABELS: Record<StaticHandGesture, string> = {
  fist: '주먹',
  'open-palm': '손바닥',
  'thumb-up': '엄지 위',
  'thumb-down': '엄지 아래',
  pinch: '핀치',
  unknown: '대기',
};

function degText(radians: number) {
  const degrees = Math.round((radians * 180) / Math.PI);
  return `${degrees >= 0 ? '+' : ''}${degrees}°`;
}

function OrientationReadout({ engine }: { engine: ConductorEngine }) {
  const { frame } = useSyncExternalStore(engine.frameStore.subscribe, engine.frameStore.get);
  return (
    <div className="orientation-grid">
      <div><span>PITCH</span><b>{degText(frame.rotation.x)}</b></div>
      <div><span>YAW</span><b>{degText(frame.rotation.y)}</b></div>
      <div><span>ROLL</span><b>{degText(frame.rotation.z)}</b></div>
    </div>
  );
}

type Props = {
  engine: ConductorEngine;
  videoRef: RefObject<HTMLVideoElement | null>;
  previewRef: RefObject<HTMLCanvasElement | null>;
};

export function CameraInputPanel({ engine, videoRef, previewRef }: Props) {
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);
  const [previewVisible, setPreviewVisible] = useState(true);

  const handTrackingLabel = tracking.handDetected
    ? `${tracking.handedness === 'Left' ? '왼손' : tracking.handedness === 'Right' ? '오른손' : '손'} 추적 중`
    : HAND_STATE_LABELS[tracking.handState];

  return (
    <>
      <div className="section-title">
        <div>
          <span className="eyebrow">CAMERA</span>
          <h2>맨손 입력</h2>
        </div>
        <Camera size={17} />
      </div>

      <div className="conductor-options">
        <div>
          <span><b>손 명령</b><small>유지·핀치 실행</small></span>
          <Switch
            aria-label="손 명령 사용"
            checked={tracking.gestureCommandsEnabled}
            onCheckedChange={engine.setGestureCommandsEnabled}
          />
        </div>
        <div>
          <span><b>박자 동기화</b><small>BPM 오디오 반영</small></span>
          <Switch
            aria-label="박자 동기화"
            checked={tracking.beatSync}
            onCheckedChange={engine.setBeatSync}
          />
        </div>
        <div className="option-span-full">
          <span>
            <b><FlipHorizontal2 size={12} className="inline-icon" /> 거울 모드</b>
            <small>전면 카메라 좌우 방향 일치</small>
          </span>
          <Switch
            aria-label="카메라 거울 모드"
            checked={tracking.mirrorCamera}
            onCheckedChange={engine.setMirrorCamera}
          />
        </div>
      </div>

      <div className={`camera-preview ${previewVisible ? '' : 'is-hidden'}`}>
        {/* oxlint-disable-next-line jsx-a11y/media-has-caption -- Muted camera frames contain no audio. */}
        <video ref={videoRef} muted playsInline aria-hidden="true" />
        <canvas ref={previewRef} />
        {!previewVisible && (
          <div className="preview-off"><EyeOff size={20} /><span>미리보기 숨김</span></div>
        )}
        {tracking.cameraState !== 'ready' && (
          <div className="preview-off"><CameraOff size={22} /><span>{CAMERA_LABELS[tracking.cameraState]}</span></div>
        )}
      </div>

      <div className="button-row">
        <Button onClick={() => void engine.toggleCamera()} disabled={tracking.cameraState === 'requesting'}>
          {tracking.cameraState === 'ready' ? <CameraOff data-icon="inline-start" /> : <Camera data-icon="inline-start" />}
          {tracking.cameraState === 'ready' ? '카메라 끄기' : '카메라 켜기'}
        </Button>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                aria-label={previewVisible ? '카메라 미리보기 숨기기' : '카메라 미리보기 보이기'}
                size="icon"
                variant="outline"
                onClick={() => setPreviewVisible((value) => !value)}
              />
            }
          >
            {previewVisible ? <Eye /> : <EyeOff />}
          </TooltipTrigger>
          <TooltipContent>{previewVisible ? '카메라 미리보기 숨기기' : '카메라 미리보기 보이기'}</TooltipContent>
        </Tooltip>
        {tracking.handState === 'error' && tracking.cameraState === 'ready' && (
          <Button variant="outline" size="sm" onClick={() => void engine.prepareHandDetector()}>
            손 모델 재시도
          </Button>
        )}
      </div>

      <dl className="status-list">
        <div>
          <dt>장치</dt>
          <dd className={tracking.cameraState === 'ready' ? 'text-ok' : ''}>{CAMERA_LABELS[tracking.cameraState]}</dd>
        </div>
        <div><dt>손 추적</dt><dd>{handTrackingLabel}</dd></div>
        <div>
          <dt>손 모양</dt>
          <dd>
            {GESTURE_LABELS[tracking.handGesture]}{' '}
            {tracking.gestureConfidence ? `${Math.round(tracking.gestureConfidence * 100)}%` : ''}
          </dd>
        </div>
        <div><dt>최근 명령</dt><dd>{tracking.lastCommand}</dd></div>
        <div>
          <dt>박자</dt>
          <dd>{tracking.beatInfo.index || '–'}/{tracking.beatInfo.beatsPerBar} · {tracking.beatInfo.bpm ?? '---'} BPM</dd>
        </div>
        <div>
          <dt>검출 시간</dt>
          <dd>{tracking.detectionMs ? `${tracking.detectionMs.toFixed(1)} ms` : '—'}</dd>
        </div>
      </dl>

      <OrientationReadout engine={engine} />
    </>
  );
}
