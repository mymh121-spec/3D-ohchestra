import { describe, expect, it } from 'vitest';
import {
  DEFAULT_APP_SETTINGS,
  SETTINGS_STORAGE_KEY,
  loadSettings,
  resetSettings,
  saveSettings,
} from '../modules/settingsStorage';

function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, value); },
    removeItem: (key: string) => { store.delete(key); },
  };
}

describe('settingsStorage', () => {
  it('saves, loads, clamps, and resets persisted application settings', () => {
    const storage = createMemoryStorage();
    expect(loadSettings(storage)).toEqual(DEFAULT_APP_SETTINGS);

    saveSettings({
      ...DEFAULT_APP_SETTINGS,
      mirrorCamera: false,
      beatsPerBar: 3,
      preservesPitch: false,
      baseBpm: 125,
      mapping: { ...DEFAULT_APP_SETTINGS.mapping, smoothingHz: 8, suddenStopAction: 'pause' },
    }, storage);

    const loaded = loadSettings(storage);
    expect(loaded.mirrorCamera).toBe(false);
    expect(loaded.beatsPerBar).toBe(3);
    expect(loaded.preservesPitch).toBe(false);
    expect(loaded.baseBpm).toBe(125);
    expect(loaded.mapping.smoothingHz).toBe(8);
    expect(loaded.mapping.suddenStopAction).toBe('pause');

    const cleared = resetSettings(storage);
    expect(cleared).toEqual(DEFAULT_APP_SETTINGS);
    expect(storage.getItem(SETTINGS_STORAGE_KEY)).toBeNull();
  });

  it('recovers gracefully from corrupt or out-of-range JSON', () => {
    const storage = createMemoryStorage();
    storage.setItem(SETTINGS_STORAGE_KEY, '{not valid json');
    expect(loadSettings(storage)).toEqual(DEFAULT_APP_SETTINGS);

    storage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({
      beatsPerBar: 99,
      baseBpm: 10,
      mapping: { smoothingHz: 999, suddenStopAction: 'invalid' },
    }));
    const sanitized = loadSettings(storage);
    expect(sanitized.beatsPerBar).toBe(4);
    expect(sanitized.baseBpm).toBe(60);
    expect(sanitized.mapping.smoothingHz).toBe(12);
    expect(sanitized.mapping.suddenStopAction).toBe(DEFAULT_APP_SETTINGS.mapping.suddenStopAction);
  });
});
