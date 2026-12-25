import { DEFAULT_MAPPING, type MappingSettings } from './gestureMapping';

export const SETTINGS_STORAGE_KEY = 'gesture-conductor-settings-v1';

export type PersistedSettings = {
  mapping: MappingSettings;
  mirrorCamera: boolean;
  beatsPerBar: number;
  preservesPitch: boolean;
  baseBpm: number;
};

export const DEFAULT_APP_SETTINGS: PersistedSettings = {
  mapping: { ...DEFAULT_MAPPING },
  mirrorCamera: true,
  beatsPerBar: 4,
  preservesPitch: true,
  baseBpm: 100,
};

type StorageLike = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function finiteInRange(value: unknown, fallback: number, min: number, max: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? clamp(value, min, max) : fallback;
}

function resolveStorage(storage?: StorageLike | null): StorageLike | null {
  if (storage !== undefined) return storage;
  try {
    return typeof globalThis.localStorage !== 'undefined' ? globalThis.localStorage : null;
  } catch {
    return null;
  }
}

export function sanitizeSettings(raw: unknown): PersistedSettings {
  if (!raw || typeof raw !== 'object') {
    return { ...DEFAULT_APP_SETTINGS, mapping: { ...DEFAULT_MAPPING } };
  }
  const data = raw as Partial<Omit<PersistedSettings, 'mapping'>> & {
    mapping?: Partial<MappingSettings>;
  };
  const map: Partial<MappingSettings> = data.mapping && typeof data.mapping === 'object' ? data.mapping : {};
  const suddenStopAction =
    map.suddenStopAction === 'off' || map.suddenStopAction === 'duck' || map.suddenStopAction === 'pause'
      ? map.suddenStopAction
      : DEFAULT_MAPPING.suddenStopAction;

  return {
    mapping: {
      panSensitivity: finiteInRange(map.panSensitivity, DEFAULT_MAPPING.panSensitivity, 0, 1.5),
      eqRangeDb: finiteInRange(map.eqRangeDb, DEFAULT_MAPPING.eqRangeDb, 0, 18),
      depthMinGain: finiteInRange(map.depthMinGain, DEFAULT_MAPPING.depthMinGain, 0, 0.5),
      depthMaxGain: finiteInRange(map.depthMaxGain, DEFAULT_MAPPING.depthMaxGain, 0.3, 1),
      tiltResponse: finiteInRange(map.tiltResponse, DEFAULT_MAPPING.tiltResponse, 0, 1.5),
      velocityResponse: finiteInRange(map.velocityResponse, DEFAULT_MAPPING.velocityResponse, 0, 1),
      smoothingHz: finiteInRange(map.smoothingHz, DEFAULT_MAPPING.smoothingHz, 1, 12),
      rampSeconds: finiteInRange(map.rampSeconds, DEFAULT_MAPPING.rampSeconds, 0.02, 0.3),
      suddenStopAction,
    },
    mirrorCamera: typeof data.mirrorCamera === 'boolean' ? data.mirrorCamera : DEFAULT_APP_SETTINGS.mirrorCamera,
    beatsPerBar: Math.round(finiteInRange(data.beatsPerBar, DEFAULT_APP_SETTINGS.beatsPerBar, 2, 4)),
    preservesPitch: typeof data.preservesPitch === 'boolean' ? data.preservesPitch : DEFAULT_APP_SETTINGS.preservesPitch,
    baseBpm: Math.round(finiteInRange(data.baseBpm, DEFAULT_APP_SETTINGS.baseBpm, 60, 180)),
  };
}

export function loadSettings(storage?: StorageLike | null): PersistedSettings {
  const target = resolveStorage(storage);
  if (!target) return sanitizeSettings(null);
  try {
    const raw = target.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return sanitizeSettings(null);
    return sanitizeSettings(JSON.parse(raw));
  } catch {
    return sanitizeSettings(null);
  }
}

export function saveSettings(settings: PersistedSettings, storage?: StorageLike | null): void {
  const target = resolveStorage(storage);
  if (!target) return;
  try {
    target.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(sanitizeSettings(settings)));
  } catch {
    // Ignore quota or private-mode storage errors.
  }
}

export function resetSettings(storage?: StorageLike | null): PersistedSettings {
  const target = resolveStorage(storage);
  if (target) {
    try {
      target.removeItem(SETTINGS_STORAGE_KEY);
    } catch {
      // Ignore storage errors.
    }
  }
  return sanitizeSettings(null);
}
