/**
 * Canonical hint-dot contracts shared with the v3 backend (pipeline/cast).
 * Field names and semantics mirror engines' HintDot / HintSet to_dict() exactly;
 * the UI never invents fields the backend would drop.
 */

export const HINT_SOURCES = ['auto', 'user_edited', 'user_added', 'character_card'];

// Fields hashed by the backend hint_fingerprint (mask via mask_ref bytes).
export const OUTPUT_FIELDS = ['x', 'y', 'rgb', 'patch', 'label', 'enabled'];

// Exact patch keys the backend apply_hint_edits accepts on an existing dot.
export const UPDATABLE_FIELDS = [
  'x', 'y', 'rgb', 'patch', 'label',
  'character_id', 'region_id', 'mask_ref', 'enabled', 'locked',
];

export const DEFAULT_PATCH = 32;

export const DOT_KEYS = [
  'hint_id', 'x', 'y', 'rgb', 'patch', 'label', 'source', 'confidence',
  'locked', 'enabled', 'character_id', 'region_id', 'mask_ref', 'provenance',
];

export function clampUnit(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export function clampRgb(rgb) {
  const arr = Array.isArray(rgb) ? rgb : [];
  return [0, 1, 2].map((i) => {
    const n = Math.round(Number(arr[i]));
    if (!Number.isFinite(n)) return 0;
    return Math.min(255, Math.max(0, n));
  });
}

export function clampPatch(patch) {
  const n = Math.round(Number(patch));
  if (!Number.isFinite(n) || n < 1) return 1;
  return n;
}

export function rgbToHex(rgb) {
  const [r, g, b] = clampRgb(rgb);
  return `#${[r, g, b].map((c) => c.toString(16).padStart(2, '0')).join('')}`;
}

export function hexToRgb(hex) {
  if (typeof hex !== 'string') return null;
  const m = hex.trim().match(/^#?([0-9a-f]{6})$/i);
  if (!m) return null;
  const int = parseInt(m[1], 16);
  return [(int >> 16) & 255, (int >> 8) & 255, int & 255];
}

function normalizeProvenance(provenance) {
  return provenance && typeof provenance === 'object' && !Array.isArray(provenance)
    ? { ...provenance }
    : {};
}

/**
 * Coerce any dot-like dict into the canonical shape with UI clamps applied
 * (backend applies the same clamps when converting to runtime HintPoint).
 * `_localKey` is UI-only and must never be serialized to the backend.
 */
export function normalizeHintDot(d = {}) {
  if (d.source !== undefined && !HINT_SOURCES.includes(d.source)) {
    throw new Error(`invalid hint source '${d.source}'`);
  }
  const dot = {
    hint_id: typeof d.hint_id === 'string' ? d.hint_id : '',
    x: clampUnit(d.x),
    y: clampUnit(d.y),
    rgb: clampRgb(d.rgb),
    patch: clampPatch(d.patch !== undefined ? d.patch : DEFAULT_PATCH),
    label: d.label === undefined ? null : d.label,
    source: d.source === undefined ? 'auto' : d.source,
    confidence: d.confidence === undefined || d.confidence === null ? null : Number(d.confidence),
    locked: Boolean(d.locked),
    enabled: d.enabled === undefined ? true : Boolean(d.enabled),
    character_id: d.character_id === undefined ? null : d.character_id,
    region_id: d.region_id === undefined ? null : d.region_id,
    mask_ref: d.mask_ref === undefined ? null : d.mask_ref,
    provenance: normalizeProvenance(d.provenance),
  };
  if (d._localKey !== undefined) dot._localKey = String(d._localKey);
  return dot;
}

/** Strip UI-only keys; emit exactly the backend HintDot.to_dict() key set. */
export function canonicalDotPayload(dot) {
  const normalized = normalizeHintDot(dot);
  const payload = {};
  DOT_KEYS.forEach((k) => { payload[k] = normalized[k]; });
  return payload;
}

export function normalizeHintSet(state = {}) {
  return {
    page_w: Math.max(0, Math.round(Number(state.page_w) || 0)),
    page_h: Math.max(0, Math.round(Number(state.page_h) || 0)),
    source: typeof state.source === 'string' ? state.source : '',
    revision: Math.max(1, Math.round(Number(state.revision) || 1)),
    bank_scope: typeof state.bank_scope === 'string' ? state.bank_scope : '',
    points: Array.isArray(state.points) ? state.points.map(normalizeHintDot) : [],
  };
}

/** Strip UI-only keys; emit exactly the backend HintSet.to_dict() key set. */
export function canonicalHintSetPayload(state) {
  const normalized = normalizeHintSet(state);
  return {
    page_w: normalized.page_w,
    page_h: normalized.page_h,
    source: normalized.source,
    revision: normalized.revision,
    bank_scope: normalized.bank_scope,
    points: normalized.points.map(canonicalDotPayload),
  };
}

export function canAddDots(state) {
  const s = normalizeHintSet(state);
  return s.page_w > 0 && s.page_h > 0;
}

export function dotKey(dot) {
  return dot.hint_id || dot._localKey || '';
}
