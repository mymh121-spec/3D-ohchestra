import { useSyncExternalStore } from 'react';
import { Crosshair, RotateCcw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import type { ConductorEngine } from '@/modules/conductorEngine';
import type { MappingSettings } from '@/modules/gestureMapping';

function RangeControl({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="range-control">
      <span>
        <b>{label}</b>
        <output>{value.toFixed(step < 0.1 ? 2 : 1)} {unit}</output>
      </span>
      <Slider
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={(next) => onChange(typeof next === 'number' ? next : next[0])}
      />
    </label>
  );
}

export function MappingPanel({ engine }: { engine: ConductorEngine }) {
  const settings = useSyncExternalStore(engine.mappingStore.subscribe, engine.mappingStore.get);
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);

  return (
    <>
      <div className="section-title">
        <div>
          <span className="eyebrow">GESTURE MAP</span>
          <h2>반응 설정</h2>
        </div>
        <Crosshair size={17} />
      </div>
      <RangeControl
        label="좌우 패닝"
        value={settings.panSensitivity}
        min={0}
        max={1.5}
        step={0.05}
        unit="x"
        onChange={(value) => engine.updateMapping('panSensitivity', value)}
      />
      <RangeControl
        label="EQ 범위"
        value={settings.eqRangeDb}
        min={0}
        max={18}
        step={1}
        unit="dB"
        onChange={(value) => engine.updateMapping('eqRangeDb', value)}
      />
      <RangeControl
        label="기울기 반응"
        value={settings.tiltResponse}
        min={0}
        max={1.5}
        step={0.05}
        unit="x"
        onChange={(value) => engine.updateMapping('tiltResponse', value)}
      />
      <RangeControl
        label="속도 반응"
        value={settings.velocityResponse}
        min={0}
        max={1}
        step={0.05}
        unit="x"
        onChange={(value) => engine.updateMapping('velocityResponse', value)}
      />
      <RangeControl
        label="입력 평활화"
        value={settings.smoothingHz}
        min={1}
        max={12}
        step={0.5}
        unit="Hz"
        onChange={(value) => engine.updateMapping('smoothingHz', value)}
      />
      <RangeControl
        label="오디오 램프"
        value={settings.rampSeconds}
        min={0.02}
        max={0.3}
        step={0.01}
        unit="s"
        onChange={(value) => engine.updateMapping('rampSeconds', value)}
      />
      <label className="select-control">
        <span>급정지 동작</span>
        <select
          aria-label="급정지 동작"
          value={settings.suddenStopAction}
          onChange={(event) =>
            engine.updateMapping('suddenStopAction', event.target.value as MappingSettings['suddenStopAction'])
          }
        >
          <option value="off">사용 안 함</option>
          <option value="duck">짧게 감쇠</option>
          <option value="pause">일시정지</option>
        </select>
      </label>
      <label className="select-control">
        <span>박자 패턴</span>
        <select
          aria-label="박자 패턴"
          value={tracking.beatsPerBar}
          onChange={(event) => engine.setBeatsPerBar(Number(event.target.value))}
        >
          <option value="2">2박</option>
          <option value="3">3박</option>
          <option value="4">4박</option>
        </select>
      </label>
      <div className="mapping-footer">
        <span className="settings-note">설정은 브라우저에 자동 저장됩니다</span>
        <Button variant="outline" size="sm" onClick={engine.resetAllSettings}>
          <RotateCcw size={13} data-icon="inline-start" />기본값 복원
        </Button>
      </div>
    </>
  );
}
