const STORAGE_KEY = 'studio-run-versions-v1';
const LIMIT = 120;

export function runVersionKey(item) {
  return item?.run?.id || item?.full_path || item?.url || '';
}

export function sameRunSource(a, b) {
  if (!a || !b) return false;
  const left = a.run?.input_sha256;
  const right = b.run?.input_sha256;
  if (left && right) return left === right;
  return Boolean(a.original_url && a.original_url === b.original_url);
}

export function runVersionDate(item) {
  if (Number.isFinite(item?.run?.created_at)) return item.run.created_at * 1000;
  return Date.parse(item?.savedAt || '') || 0;
}

export function describeRun(item) {
  const settings = item?.run?.submitted || item?.configSnapshot || {};
  const flux3 = settings.engine === 'flux3pdd' || item?.run?.pipeline === 'flux3pdd';
  const engine = flux3 ? 'FLUX.3' : settings.engine ? 'FLUX.2' : '';
  const steps = settings.f3_steps ?? settings.steps;
  const resolution = Number(settings.megapixels);
  const seed = item?.run?.seed ?? settings.seed;
  return [
    engine,
    steps != null ? steps + ' steps' : '',
    resolution > 0 ? resolution.toFixed(2) + ' MP' : '',
    seed != null && seed !== '' ? 'seed ' + seed : '',
  ].filter(Boolean).join(' · ');
}

export function mergeRunVersions(previous, incoming) {
  const runsByKey = new Map();
  const pathKeys = new Map();
  for (const item of [...previous, ...incoming]) {
    const key = runVersionKey(item);
    if (!key || !item.url) continue;
    const path = item.full_path || item.url;
    const existingKey = pathKeys.get(path);
    const existing = runsByKey.get(existingKey);
    if (existing && existingKey !== key) {
      if (existing.run?.id && !item.run?.id) continue;
      runsByKey.delete(existingKey);
    }
    pathKeys.set(path, key);
    runsByKey.set(key, item);
  }
  return [...runsByKey.values()].sort((a, b) => runVersionDate(b) - runVersionDate(a)).slice(0, LIMIT);
}

export function readRunVersions(storage) {
  try {
    storage ??= globalThis.localStorage;
    const rows = JSON.parse(storage.getItem(STORAGE_KEY));
    return Array.isArray(rows) ? mergeRunVersions([], rows.filter((item) => item?.url?.startsWith?.('/api/media?'))) : [];
  } catch {
    return [];
  }
}

export function writeRunVersions(storage, items) {
  const saved = items.filter((item) => item.url.startsWith('/api/media?')).map((item) => ({
    name: item.name, url: item.url, full_path: item.full_path, original_url: item.original_url,
    reference_url: item.reference_url, reference_path: item.reference_path,
    run: item.run, configSnapshot: item.configSnapshot, savedAt: item.savedAt, batch: item.batch,
  }));
  try {
    storage ??= globalThis.localStorage;
    storage.setItem(STORAGE_KEY, JSON.stringify(saved));
  } catch {
    // Comparison remains available in memory if browser storage is unavailable.
  }
}
