import { useRef, useSyncExternalStore } from 'react';
import { BrainCircuit, Database, Download, Trash2, Undo2, Upload } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import type { ConductorEngine, GestureModelStatus } from '@/modules/conductorEngine';
import { MIN_GESTURE_SAMPLES_PER_LABEL } from '@/modules/gestureModel';
import { GESTURE_MODEL_LABELS, type GestureModelLabel } from '@/modules/gestureModelFeatures';

const LABELS: Record<GestureModelLabel, string> = {
  unknown: '기타 / 대기',
  mute: '음소거',
  unmute: '음소거 해제',
  'tempo-up': '템포 +10',
  'tempo-down': '템포 -10',
  crescendo: '크레센도',
  decrescendo: '디크레센도',
  'balance-left': '밸런스 왼쪽',
  'balance-right': '밸런스 오른쪽',
};

const STATUS_LABELS: Record<GestureModelStatus, string> = {
  loading: '엔진 준비 중',
  missing: '학습 모델 없음',
  ready: '학습 모델 준비됨',
  training: '모델 학습 중',
  error: '모델 오류',
};

function downloadJson(name: string, content: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([content], { type: 'application/json' }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export function GestureTrainingPanel({ engine }: { engine: ConductorEngine }) {
  const learning = useSyncExternalStore(engine.learningStore.subscribe, engine.learningStore.get);
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);
  const importRef = useRef<HTMLInputElement>(null);

  const totalSamples = Object.values(learning.counts).reduce((sum, count) => sum + count, 0);
  const canTrain = GESTURE_MODEL_LABELS.every(
    (label) => learning.counts[label] >= MIN_GESTURE_SAMPLES_PER_LABEL,
  );
  const busy = learning.status === 'training' || learning.captureLabel !== null;
  const cameraReady = tracking.cameraState === 'ready';
  const handDetected = tracking.handDetected;
  const progress = learning.status === 'training'
    ? (learning.trainingProgress?.epoch ?? 0) / (learning.trainingProgress?.epochs ?? 35)
    : learning.captureProgress;

  const handleExport = async () => {
    const json = await engine.exportDataset();
    downloadJson('gesture-dataset.json', json);
  };

  const handleImportFile = async (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    const text = await file.text();
    await engine.importDataset(text);
    if (importRef.current) importRef.current.value = '';
  };

  return (
    <div className="gesture-training-body">
      <div className="section-title">
        <div>
          <span className="eyebrow">LOCAL TCN</span>
          <h2>제스처 학습</h2>
        </div>
        <BrainCircuit size={18} />
      </div>

      <div className="model-enable-row">
        <span>
          <b>학습 모델</b>
          <small>{learning.enabled ? '시간순서 보존 TCN 분류' : '규칙 기반 폴백'}</small>
        </span>
        <Switch
          aria-label="학습 모델 사용"
          checked={learning.enabled}
          disabled={learning.status !== 'ready'}
          onCheckedChange={engine.setGestureModelEnabled}
        />
      </div>

      <dl className="status-list model-status-list">
        <div>
          <dt>모델</dt>
          <dd className={learning.status === 'ready' ? 'text-ok' : ''}>
            {STATUS_LABELS[learning.status]}
          </dd>
        </div>
        <div><dt>로컬 데이터</dt><dd>{totalSamples}개</dd></div>
        <div>
          <dt>예측</dt>
          <dd>
            {learning.prediction
              ? `${LABELS[learning.prediction.label]} ${Math.round(learning.prediction.confidence * 100)}%`
              : '대기'}
          </dd>
        </div>
      </dl>

      <div className="training-progress" aria-live="polite">
        <span><b>{learning.message}</b><small>{Math.round(progress * 100)}%</small></span>
        <i><b style={{ width: `${Math.min(1, Math.max(0, progress)) * 100}%` }} /></i>
      </div>

      <div className="gesture-sample-grid">
        {GESTURE_MODEL_LABELS.map((label) => (
          <div className="sample-cell" key={label}>
            <button
              type="button"
              className={`sample-capture-btn ${learning.captureLabel === label ? 'active' : ''}`}
              disabled={!cameraReady || !handDetected || busy}
              onClick={() => engine.startGestureCapture(label)}
            >
              <span>{LABELS[label]}</span>
              <b>{learning.counts[label]}/{MIN_GESTURE_SAMPLES_PER_LABEL}</b>
            </button>
            {learning.counts[label] > 0 && (
              <button
                type="button"
                className="sample-undo-btn"
                aria-label={`${LABELS[label]} 최근 샘플 삭제`}
                title={`${LABELS[label]} 최근 샘플 삭제`}
                disabled={busy}
                onClick={() => void engine.deleteLatestSample(label)}
              >
                <Undo2 size={12} />
              </button>
            )}
          </div>
        ))}
      </div>

      <div className="button-row wrap model-actions">
        <Button disabled={!canTrain || busy || learning.status === 'loading'} onClick={() => void engine.trainGestureModel()}>
          <BrainCircuit data-icon="inline-start" />모델 학습
        </Button>
        <Button
          variant="outline"
          disabled={busy || (!totalSamples && learning.status === 'missing')}
          onClick={() => void engine.clearGestureLearning()}
        >
          <Trash2 data-icon="inline-start" />모두 초기화
        </Button>
      </div>

      <div className="button-row wrap dataset-io-actions">
        <input
          ref={importRef}
          className="visually-hidden"
          type="file"
          accept="application/json,.json"
          onChange={(event) => void handleImportFile(event.target.files)}
        />
        <Button
          variant="outline"
          size="sm"
          disabled={busy || totalSamples === 0}
          onClick={() => void handleExport()}
        >
          <Download size={13} data-icon="inline-start" />데이터 내보내기
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={busy}
          onClick={() => importRef.current?.click()}
        >
          <Upload size={13} data-icon="inline-start" />데이터 불러오기
        </Button>
      </div>

      <div className="local-data-note">
        <Database size={13} />
        <span>INDEXEDDB · LANDMARKS ONLY · AUGMENTED TRAIN</span>
      </div>
    </div>
  );
}
