import { useSyncExternalStore } from 'react';
import { Activity } from 'lucide-react';
import { BatonStage } from '@/components/baton-stage';
import type { ConductorEngine } from '@/modules/conductorEngine';

function numberText(value: number, digits = 2) {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

export function StagePanel({ engine }: { engine: ConductorEngine }) {
  const { frame } = useSyncExternalStore(engine.frameStore.subscribe, engine.frameStore.get);
  const tracking = useSyncExternalStore(engine.trackingStore.subscribe, engine.trackingStore.get);

  return (
    <div className="stage-panel">
      <div className="panel-heading stage-heading">
        <div>
          <span className="eyebrow">3D BATON</span>
          <h2>지휘 공간</h2>
        </div>
        <div className="stage-statuses">
          <span className="signal-badge">
            <Activity size={13} /> {frame.tracking.toUpperCase()}
          </span>
          <span className="signal-badge beat-badge" key={tracking.beatInfo.timestamp}>
            BEAT {tracking.beatInfo.index || '–'}/{tracking.beatInfo.beatsPerBar} · {tracking.beatInfo.bpm ?? '---'} BPM
          </span>
          <span className="signal-badge confidence-badge">
            CONF {Math.round(frame.confidence * 100)}%
          </span>
        </div>
      </div>
      <BatonStage
        frame={frame}
        simulationEnabled={tracking.mode === 'simulation'}
        onSimulationPose={engine.setSimulationPose}
      />
      <div className="stage-readout">
        {[
          ['X', numberText(frame.position.x), 'norm'],
          ['Y', numberText(frame.position.y), 'norm'],
          ['Z', frame.position.z.toFixed(2), 'relative'],
          ['SPD', frame.speed.toFixed(2), 'u/s'],
          ['TILT', `${Math.round((frame.rotation.z * 180) / Math.PI)}°`, 'roll'],
        ].map(([label, value, unit]) => (
          <div className="metric-cell" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
            <small>{unit}</small>
          </div>
        ))}
      </div>
    </div>
  );
}
