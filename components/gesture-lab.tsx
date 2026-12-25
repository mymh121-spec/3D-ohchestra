import { useEffect, useState, useSyncExternalStore } from 'react';
import { Activity, Download } from 'lucide-react';
import type { ConductorEngine } from '@/modules/conductorEngine';
import { summarize, trialAt, TASKS, TRIAL_MS } from '@/modules/gestureEvaluation';
import type { InferenceEngine, InferenceReport } from '@/modules/gestureModel';
import type { GestureModelLabel } from '@/modules/gestureModelFeatures';
import { LabSession, type Experiment } from '@/modules/labSession';
import { calibrate, motionCsv, SEGMENT_MS } from '@/modules/motionCalibration';

const labels: Record<GestureModelLabel, string> = {
  unknown: '명령 없이 지휘',
  mute: '주먹',
  unmute: '손바닥 펴기',
  'tempo-up': '엄지 위',
  'tempo-down': '엄지 아래',
  crescendo: '핀치 후 위로',
  decrescendo: '핀치 후 아래로',
  'balance-left': '핀치 후 왼쪽',
  'balance-right': '핀치 후 오른쪽',
};
const names = { tfjs: 'TensorFlow.js', wasm: 'LiteRT CPU', webgpu: 'LiteRT WebGPU' };

function save(name: string, content: BlobPart, type: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

export function GestureLab({ engine }: { engine: ConductorEngine }) {
  const learning = useSyncExternalStore(engine.learningStore.subscribe, engine.learningStore.get);
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);
  const mapping = useSyncExternalStore(engine.mappingStore.subscribe, engine.mappingStore.get);

  const [working, setWorking] = useState(false);
  const [report, setReport] = useState<InferenceReport | null>(null);
  const [message, setMessage] = useState('');
  const [kind, setKind] = useState<Experiment | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [motion, setMotion] = useState<{ data: ReturnType<typeof calibrate>; csv: string; source: string } | null>(null);
  const [result, setResult] = useState<{ data: ReturnType<typeof summarize>; source: string } | null>(null);

  const ready = learning.status === 'ready';
  const blocked = learning.captureLabel !== null || learning.status === 'training' || tracking.handSwitching;
  const handReady = tracking.handState === 'ready' && tracking.cameraState === 'ready';
  const camera = tracking.mode === 'camera';
  const detected = tracking.cameraState === 'ready' && tracking.handDetected;
  const hz = mapping.smoothingHz;

  const disabled = working || blocked || kind !== null;
  const canTrack = !camera || detected;
  const source = `${tracking.handDevice} 추적 · ${learning.enabled ? names[learning.engine] : '규칙 기반'}`;
  const cue = trialAt(elapsed);
  const phase = Math.floor(elapsed / SEGMENT_MS);
  const duration = kind === 'motion' ? SEGMENT_MS : TRIAL_MS;

  useEffect(() => {
    const stop = () => {
      if (document.hidden) engine.labSession?.finish(false);
    };
    document.addEventListener('visibilitychange', stop);
    return () => document.removeEventListener('visibilitychange', stop);
  }, [engine]);

  async function selectEngine(target: InferenceEngine) {
    if (disabled) return;
    engine.resetRecognition();
    setMessage('');
    setReport(null);
    engine.setEngine('tfjs');
    if (target === 'tfjs') {
      engine.gestureModel.selectTf();
      return;
    }
    setWorking(true);
    try {
      const stats = await engine.gestureModel.selectLite(target);
      engine.resetRecognition();
      setReport(stats);
      engine.setEngine(stats.engine);
    } catch (error) {
      setMessage(`${error instanceof Error ? error.message : '전환 실패'} · TensorFlow.js 유지`);
    } finally {
      setWorking(false);
    }
  }

  function begin(experiment: Experiment) {
    if (disabled || engine.labSession) return;
    setMessage('');
    engine.resetRecognition();
    setKind(experiment);
    setElapsed(-1500);
    const run = new LabSession(experiment, performance.now() + 1500, setElapsed, (completed) => {
      if (engine.labSession !== run) return;
      engine.setLabSession(null);
      engine.resetRecognition();
      setKind(null);
      if (!completed) {
        setMessage('측정을 중단했습니다.');
        return;
      }
      try {
        if (experiment === 'motion') {
          setMotion({
            data: calibrate(run.points, hz),
            csv: motionCsv(run.points),
            source: camera ? 'CAM' : 'SIM',
          });
        } else {
          setResult({ data: summarize(run.attempts), source });
        }
      } catch (error) {
        setMessage(error instanceof Error ? error.message : '측정 실패');
      }
    });
    engine.setLabSession(run);
  }

  return (
    <div className="gesture-lab">
      <div className="section-title">
        <div>
          <span className="eyebrow">GESTURE LAB</span>
          <h2>동작 실험실</h2>
        </div>
        <Activity size={16} />
      </div>
      {message && <output className="lab-notice">{message}</output>}
      {kind && (
        <div className="lab-run">
          <span>
            {kind === 'motion' ? '동작 기록' : '명령 평가'} ·{' '}
            {elapsed < 0 ? '준비' : kind === 'motion' ? `${phase + 1} / 3` : `${cue!.index + 1} / ${TASKS.length}`}
          </span>
          <strong>
            {elapsed < 0
              ? '잠시 후 시작'
              : kind === 'motion'
                ? '같은 동작을 반복하세요'
                : cue!.offset < 0
                  ? `준비 · ${labels[cue!.expected]}`
                  : labels[cue!.expected]}
          </strong>
          <progress
            max={duration}
            value={elapsed < 0 ? 0 : kind === 'motion' ? elapsed % duration : Math.max(0, cue!.offset)}
          />
          <p>{camera ? (detected ? '손 추적 중' : '손이 보이지 않습니다') : '무대에서 마우스를 드래그하세요'} · 오디오 제어 잠금</p>
          <button type="button" onClick={() => engine.labSession?.finish(false)}>측정 중단</button>
        </div>
      )}
      {!kind && (
        <>
          <section>
            <h3>추론 엔진 <em>{names[learning.engine]}</em></h3>
            <p>
              {working
                ? '같은 입력으로 두 엔진을 비교하는 중…'
                : !ready
                  ? '학습 탭에서 모델을 먼저 학습하세요.'
                  : '개인 모델의 예측값과 평균 추론 시간을 비교합니다.'}
            </p>
            <div className="lab-actions">
              {(['tfjs', 'wasm', 'webgpu'] as const).map((id) => (
                <button
                  type="button"
                  key={id}
                  aria-pressed={learning.engine === id}
                  disabled={!ready || disabled}
                  onClick={() => void selectEngine(id)}
                >
                  {id === 'tfjs' ? 'TF.js' : names[id]}
                </button>
              ))}
            </div>
            {report && report.engine === learning.engine && (
              <p>
                8회 평균 · TF.js {report.tfMs.toFixed(2)} ms / LiteRT {report.liteMs.toFixed(2)} ms
                <br />
                최대 확률 차이 {report.maxDelta.toExponential(1)} · {(report.size / 1024).toFixed(1)} KiB
              </p>
            )}
            {ready && (
              <button
                type="button"
                disabled={disabled}
                onClick={async () => {
                  try {
                    const bytes = await engine.gestureModel.exportLite();
                    save('gesture.tflite', new Uint8Array(bytes), 'application/octet-stream');
                  } catch {
                    setMessage('모델 내보내기 실패');
                  }
                }}
              >
                <Download size={12} /> .tflite 저장
              </button>
            )}
          </section>

          <section>
            <h3>
              손 추적{' '}
              <em>{handReady ? `${tracking.handDevice} · ${tracking.detectionMs.toFixed(1)} ms` : '카메라 대기'}</em>
            </h3>
            <div className="lab-actions">
              {(['CPU', 'GPU'] as const).map((device) => (
                <button
                  type="button"
                  key={device}
                  aria-pressed={device === tracking.handDevice}
                  disabled={!handReady || disabled}
                  onClick={() => {
                    setMessage('');
                    void engine.switchHandDevice(device).catch((error) => setMessage(error.message));
                  }}
                >
                  MediaPipe {device}
                </button>
              ))}
            </div>
          </section>

          <section>
            <h3>손 떨림 보정 <em>{hz} Hz</em></h3>
            <p>
              {camera ? '카메라에 손을 보이고' : '무대에서 마우스를 누르고'} 4초씩 세 번 같은 크기로 지휘하세요.
              실제 저역통과 필터의 추종 오차와 고주파 떨림을 함께 비교합니다.
            </p>
            <div className="lab-actions">
              <button type="button" disabled={disabled || !canTrack} onClick={() => begin('motion')}>12초 기록</button>
              {motion && (
                <button type="button" disabled={disabled} onClick={() => save('hand-motion.csv', motion.csv, 'text/csv')}>
                  AutoSim CSV
                </button>
              )}
            </div>
            {motion && (
              <>
                <p>
                  {motion.source} · 검증에서 선택한 주파수 {motion.data.selected.hz} Hz
                  <br />
                  필터 지표 {motion.data.baselineError.toFixed(4)} ({motion.data.currentHz} Hz) → {motion.data.testError.toFixed(4)}
                </p>
                <button
                  type="button"
                  disabled={disabled || motion.data.selected.hz === hz}
                  onClick={() => engine.updateMapping('smoothingHz', motion.data.selected.hz)}
                >
                  필터 적용
                </button>
              </>
            )}
          </section>

          <section>
            <h3>명령 평가 <em>{source}</em></h3>
            <p>
              {camera && detected
                ? '준비 표시가 사라지면 동작하세요. 대기와 명령 8종을 소리 조작 없이 평가합니다.'
                : '카메라 모드에서 손을 인식하면 평가할 수 있습니다.'}
            </p>
            <div className="lab-actions">
              <button type="button" disabled={disabled || !camera || !detected} onClick={() => begin('commands')}>
                9개 과제 시작
              </button>
              {result && (
                <button
                  type="button"
                  onClick={() => save('gesture-report.json', JSON.stringify(result, null, 2), 'application/json')}
                >
                  결과 저장
                </button>
              )}
            </div>
            {result && (
              <div className="lab-results">
                <p>
                  {result.source} · 성공 {result.data.success}/9 · 누락 {result.data.missed}회
                  <br />
                  오작동 {result.data.falseTriggers}회 ({result.data.falsePerMinute.toFixed(1)}회/분)
                  <br />
                  신호 → 명령 중앙값 {result.data.medianMs ?? '—'} ms · P95 {result.data.p95Ms ?? '—'} ms
                </p>
                {result.data.rows.map((row) => (
                  <div key={row.expected}>
                    <span>{labels[row.expected]}</span>
                    <b>
                      {!row.sufficient ? '추적 부족' : row.correct ? '성공' : '실패'} ·{' '}
                      {row.firstMs === null ? '—' : `${row.firstMs} ms`}
                    </b>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
