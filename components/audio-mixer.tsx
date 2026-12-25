import { useRef, useSyncExternalStore, type ReactNode } from 'react';
import {
  AudioLines, ChevronLeft, ChevronRight, FileAudio, Minus,
  Pause, Play, Plus, Repeat2, Square, TestTube2, Triangle,
  Upload, Volume2, VolumeX, Waves,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import { Switch } from '@/components/ui/switch';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import type { ConductorEngine } from '@/modules/conductorEngine';

function numberText(value: number, digits = 2) {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

function Meter({ value, tone = 'cyan' }: { value: number; tone?: 'cyan' | 'coral' | 'gold' }) {
  return (
    <span className={`meter tone-${tone}`} aria-hidden="true">
      <i style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </span>
  );
}

function IconAction({
  label,
  children,
  ...props
}: { label: string; children: ReactNode } & React.ComponentProps<typeof Button>) {
  return (
    <Tooltip>
      <TooltipTrigger render={<Button aria-label={label} size="icon" variant="outline" {...props} />}>
        {children}
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

function AudioLevelMeter({ engine }: { engine: ConductorEngine }) {
  const { audioMeter } = useSyncExternalStore(engine.frameStore.subscribe, engine.frameStore.get);
  return <Meter value={audioMeter} tone="coral" />;
}

function MasterTelemetry({ engine }: { engine: ConductorEngine }) {
  const { mapped } = useSyncExternalStore(engine.frameStore.subscribe, engine.frameStore.get);
  const audio = useSyncExternalStore(engine.audioStore.subscribe, engine.audioStore.get);
  const effectivePan = Math.min(1, Math.max(-1, mapped.pan + audio.manualPan));

  return (
    <div className="master-values">
      <span>
        <small>MASTER</small>
        <b>{audio.muted ? 'MUTE' : `${Math.round(mapped.masterGain * audio.dynamicsLevel * 100)}%`}</b>
      </span>
      <span>
        <small>PAN</small>
        <b>{numberText(effectivePan)}</b>
      </span>
    </div>
  );
}

function EqBank({ engine }: { engine: ConductorEngine }) {
  const { mapped } = useSyncExternalStore(engine.frameStore.subscribe, engine.frameStore.get);

  return (
    <div className="eq-bank">
      {[
        { label: 'LOW', value: mapped.lowEq, tone: 'gold' as const },
        { label: 'MID', value: mapped.midEq, tone: 'cyan' as const },
        { label: 'HIGH', value: mapped.highEq, tone: 'coral' as const },
      ].map(({ label, value, tone }) => (
        <div className="eq-readout" key={label}>
          <span>{label}</span>
          <b>{numberText(value, 1)} dB</b>
          <Meter value={(value + 18) / 36} tone={tone} />
        </div>
      ))}
    </div>
  );
}

export function AudioMixer({ engine }: { engine: ConductorEngine }) {
  const audio = useSyncExternalStore(engine.audioStore.subscribe, engine.audioStore.get);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const balanceLabel = audio.manualPan === 0
    ? 'CENTER'
    : audio.manualPan < 0
      ? `L ${Math.round(-audio.manualPan * 100)}%`
      : `R ${Math.round(audio.manualPan * 100)}%`;

  const handleFiles = async (files: FileList | null) => {
    await engine.loadFiles(files);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  return (
    <section className="control-panel audio-console">
      <div className="audio-master">
        <div className="section-title">
          <div>
            <span className="eyebrow">WEB AUDIO</span>
            <h2>실시간 믹서</h2>
          </div>
          <AudioLines size={18} />
        </div>

        <div className="transport">
          <IconAction label="재생" onClick={() => void engine.play()} disabled={audio.playback === 'playing'}>
            <Play />
          </IconAction>
          <IconAction label="일시정지" onClick={engine.pause} disabled={audio.playback !== 'playing'}>
            <Pause />
          </IconAction>
          <IconAction label="정지" onClick={engine.stop} disabled={audio.playback === 'stopped'}>
            <Square />
          </IconAction>
          <div className="loop-control">
            <Repeat2 />
            <span>반복</span>
            <Switch aria-label="반복 재생" checked={audio.loop} onCheckedChange={engine.setLoop} />
          </div>
        </div>

        <div className="waveform-tutorial-layout">
          <div className="waveform-control">
            <span className="waveform-label">BASE TONE <b>A4 · 440 Hz</b></span>
            <div className="waveform-buttons" aria-label="테스트 합성음 파형">
              <button
                type="button"
                className={audio.waveform === 'sine' ? 'active' : ''}
                onClick={() => void engine.selectWaveform('sine')}
              >
                <Waves />사인파
              </button>
              <button
                type="button"
                className={audio.waveform === 'triangle' ? 'active' : ''}
                onClick={() => void engine.selectWaveform('triangle')}
              >
                <Triangle />삼각파
              </button>
              <button
                type="button"
                className={audio.waveform === 'square' ? 'active' : ''}
                onClick={() => void engine.selectWaveform('square')}
              >
                <Square />사각파
              </button>
            </div>
            <div className="pitch-control-row">
              <span>피치 보존</span>
              <Switch
                aria-label="피치 보존"
                checked={audio.preservesPitch}
                onCheckedChange={engine.setPreservesPitch}
              />
            </div>
            <div className="pitch-control-row">
              <span>원곡 BPM</span>
              <div className="mini-stepper">
                <button
                  type="button"
                  aria-label="기준 BPM 낮추기"
                  onClick={() => engine.setBaseBpm(audio.baseBpm - 5)}
                  disabled={audio.baseBpm <= 60}
                >
                  <Minus />
                </button>
                <output>{audio.baseBpm}</output>
                <button
                  type="button"
                  aria-label="기준 BPM 높이기"
                  onClick={() => engine.setBaseBpm(audio.baseBpm + 5)}
                  disabled={audio.baseBpm >= 180}
                >
                  <Plus />
                </button>
              </div>
            </div>
          </div>

          <aside className="motion-tutorial" aria-label="수동 오디오 동작">
            <span className="waveform-label">ACTION TUTORIAL <b>{Math.round(audio.dynamicsLevel * 100)}%</b></span>
            <div className="dynamics-actions">
              <button
                type="button"
                aria-label="디크레센도"
                onClick={() => engine.adjustDynamics(-0.1)}
                disabled={audio.dynamicsLevel <= 0}
              >
                <ChevronLeft /><b>&lt;</b><small>DECRESC.</small>
              </button>
              <button
                type="button"
                className={audio.muted ? 'active mute' : ''}
                aria-label={audio.muted ? '음소거 해제' : '음소거'}
                aria-pressed={audio.muted}
                onClick={engine.toggleMute}
              >
                {audio.muted ? <VolumeX /> : <Volume2 />}<b>MUTE</b><small>{audio.muted ? 'ON' : 'OFF'}</small>
              </button>
              <button
                type="button"
                aria-label="크레센도"
                onClick={() => engine.adjustDynamics(0.1)}
                disabled={audio.dynamicsLevel >= 1}
              >
                <ChevronRight /><b>&gt;</b><small>CRESC.</small>
              </button>
            </div>
            <div className="tutorial-adjust-row">
              <span>TEMPO</span>
              <button
                type="button"
                aria-label="템포 낮추기"
                onClick={() => engine.adjustTempo(-10)}
                disabled={audio.tempoBpm <= 60}
              >
                <Minus />
              </button>
              <output>{audio.tempoBpm} BPM</output>
              <button
                type="button"
                aria-label="템포 높이기"
                onClick={() => engine.adjustTempo(10)}
                disabled={audio.tempoBpm >= 180}
              >
                <Plus />
              </button>
            </div>
            <div className="tutorial-adjust-row">
              <span>BALANCE</span>
              <button
                type="button"
                aria-label="왼쪽 소리 가중치 높이기"
                onClick={() => engine.adjustBalance(-0.2)}
                disabled={audio.manualPan <= -1}
              >
                <ChevronLeft />
              </button>
              <output>{balanceLabel}</output>
              <button
                type="button"
                aria-label="오른쪽 소리 가중치 높이기"
                onClick={() => engine.adjustBalance(0.2)}
                disabled={audio.manualPan >= 1}
              >
                <ChevronRight />
              </button>
            </div>
          </aside>
        </div>

        <AudioLevelMeter engine={engine} />

        {audio.errorMessage && (
          <p className="audio-error-banner" role="alert">{audio.errorMessage}</p>
        )}

        <div className="button-row wrap">
          <input
            ref={fileInputRef}
            className="visually-hidden"
            type="file"
            accept="audio/*"
            multiple
            onChange={(event) => void handleFiles(event.target.files)}
          />
          <Button variant="outline" onClick={() => fileInputRef.current?.click()}>
            <Upload data-icon="inline-start" />오디오 불러오기
          </Button>
          <Button variant="outline" onClick={() => void engine.selectWaveform('sine')}>
            <TestTube2 data-icon="inline-start" />테스트톤
          </Button>
        </div>

        <MasterTelemetry engine={engine} />
      </div>

      <div className="track-bank">
        {audio.trackInfo.map((track, index) => (
          <div className="track-strip" key={index}>
            <div className="track-header">
              <span>0{index + 1}</span>
              <FileAudio size={15} />
              <b title={track.name}>{track.name}</b>
              <em>{track.hasFile ? 'FILE' : 'SYNTH'}</em>
            </div>
            <Slider
              aria-label={`트랙 ${index + 1} 음량`}
              value={[track.level]}
              min={0}
              max={1}
              step={0.01}
              onValueChange={(next) => engine.setTrackGain(index, typeof next === 'number' ? next : next[0])}
            />
            <div className="track-value">GAIN {(track.level * 100).toFixed(0)}%</div>
          </div>
        ))}
      </div>

      <EqBank engine={engine} />
    </section>
  );
}
