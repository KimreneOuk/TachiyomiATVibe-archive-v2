/**
 * Pure edit operations over a canonical HintSet, mirroring the backend
 * apply_hint_edits semantics so UI-produced states match server-produced ones.
 */
import {
  HINT_SOURCES, UPDATABLE_FIELDS,
  clampUnit, clampRgb, clampPatch,
  normalizeHintDot, normalizeHintSet, dotKey,
} from './hint_contracts.js';

export function makeLocalKeyFactory(prefix = 'local') {
  let n = 0;
  return () => `${prefix}_${++n}`;
}

function applyUpdatePatch(dot, patch, editedFromSource) {
  const next = { ...dot };
  UPDATABLE_FIELDS.forEach((field) => {
    if (!(field in patch)) return;
    if (field === 'x' || field === 'y') next[field] = clampUnit(patch[field]);
    else if (field === 'rgb') next[field] = clampRgb(patch[field]);
    else if (field === 'patch') next[field] = clampPatch(patch[field]);
    else next[field] = patch[field];
  });
  next.source = HINT_SOURCES.includes(patch.source) ? patch.source : 'user_edited';
  if (!('locked' in patch)) next.locked = true;
  next.provenance = { ...dot.provenance, edited_from_source: editedFromSource };
  return next;
}

/**
 * Apply explicit edits and return a new HintSet state.
 * updates/disableKeys/deleteKeys address dots by hint_id or _localKey;
 * additions become user_added + locked dots (empty hint_id lets the backend
 * derive its canonical id).
 */
export function applyHintEdits(state, { updates = [], additions = [], disableKeys = [], deleteKeys = [] } = {}) {
  const prev = normalizeHintSet(state);
  const updateByKey = new Map();
  updates.forEach((u) => { if (u && u.key !== undefined && u.key !== '') updateByKey.set(String(u.key), u.patch || {}); });
  const disableSet = new Set(disableKeys.map(String));
  const deleteSet = new Set(deleteKeys.map(String));

  if (updateByKey.size + disableSet.size + deleteSet.size + additions.length === 0) return prev;

  const points = [];
  for (const dot of prev.points) {
    const key = dotKey(dot);
    if (deleteSet.has(key)) continue;
    const originalSource = dot.source;
    let next = dot;
    if (disableSet.has(key)) {
      next = { ...dot, enabled: false, locked: true, source: 'user_edited' };
    }
    if (updateByKey.has(key)) {
      next = applyUpdatePatch(next, updateByKey.get(key), originalSource);
    }
    points.push(next);
  }

  for (const add of additions) {
    const item = typeof add === 'object' && add !== null ? { ...add } : {};
    if (item.source === undefined) item.source = 'user_added';
    if (item.locked === undefined) item.locked = true;
    if (item.enabled === undefined) item.enabled = true;
    if (item._localKey === undefined) item._localKey = `${item.source}_autokey`;
    points.push(normalizeHintDot(item));
  }

  const source = points.some((p) => p.source !== 'auto') ? 'mixed' : prev.source;
  return { ...prev, points, source, revision: prev.revision + 1 };
}

export function addDot(state, { x, y, rgb, patch, label, character_id, region_id, localKey }) {
  return applyHintEdits(state, {
    additions: [{
      x, y, rgb,
      patch: patch !== undefined ? patch : undefined,
      label: label === undefined ? null : label,
      character_id: character_id === undefined ? null : character_id,
      region_id: region_id === undefined ? null : region_id,
      _localKey: localKey,
    }],
  });
}

export function moveDot(state, key, x, y) {
  return applyHintEdits(state, { updates: [{ key, patch: { x, y } }] });
}

export function updateDot(state, key, patch) {
  return applyHintEdits(state, { updates: [{ key, patch }] });
}

export function deleteDot(state, key) {
  return applyHintEdits(state, { deleteKeys: [key] });
}

export function setDotEnabled(state, key, enabled) {
  return enabled
    ? applyHintEdits(state, { updates: [{ key, patch: { enabled: true, locked: true, source: 'user_edited' } }] })
    : applyHintEdits(state, { disableKeys: [key] });
}

export function summarizeHintSet(state) {
  const s = normalizeHintSet(state);
  const counts = { total: s.points.length, active: 0, disabled: 0, auto: 0, user: 0 };
  for (const p of s.points) {
    if (p.enabled) counts.active += 1; else counts.disabled += 1;
    if (p.source === 'auto' || p.source === 'character_card') counts.auto += 1; else counts.user += 1;
  }
  counts.revision = s.revision;
  counts.canEdit = s.page_w > 0 && s.page_h > 0;
  return counts;
}
