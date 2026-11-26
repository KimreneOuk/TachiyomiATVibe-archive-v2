/**
 * Cast v3 intake seam: everything between the studio UI and the mounted
 * CastApi endpoints (api/cast_api.py). Field names, error statuses and merge
 * semantics mirror the backend verbatim; nothing here fabricates detection
 * results or claims generation that cannot run.
 */
import { capabilityIssues } from '../cast/cast_catalog.js';
import {
  canonicalDotPayload, canonicalHintSetPayload, normalizeHintDot, normalizeHintSet, dotKey,
} from '../cast/hint_contracts.js';

export const CAST_ENDPOINTS = {
  capabilities: '/api/cast/capabilities',
  analyze: '/api/cast/analyze',
  hintsEdit: '/api/cast/hints/edit',
  hintsRoute: '/api/cast/hints/route',
  bank: '/api/cast/bank',
};

/** Error carrying the HTTP status so flows can branch (410 cache expiry). */
export function castApiError(message, status = 0) {
  const err = new Error(message);
  err.status = status;
  return err;
}

/**
 * Network layer for cast endpoints: throws castApiError with the honest
 * failure text (castFailureMessage wording) and the real status attached.
 */
export async function requestCastJson(url, options) {
  let resp;
  try {
    resp = await fetch(url, options);
  } catch {
    throw castApiError(castFailureMessage(0, null), 0);
  }
  const body = parseCastBody(await resp.text());
  if (!resp.ok) throw castApiError(castFailureMessage(resp.status, body), resp.status);
  return body;
}

/**
 * Normalize /api/cast/capabilities into availability lines. A missing or
 * non-object payload means the endpoint did not answer truthfully — reported
 * as unreachable, never as "available".
 */
export function normalizeCastCapabilities(payload) {
  if (!payload || typeof payload !== 'object') {
    return {
      reachable: false,
      unavailable: [{ feature: 'cast_runtime', reason: 'capabilities endpoint returned no payload' }],
      warnings: [],
    };
  }
  const report = capabilityIssues(payload);
  return { reachable: true, unavailable: report.unavailable, warnings: report.warnings };
}

/**
 * Honest failure text for a cast API response. Status 410 means the server's
 * bounded analysis cache evicted this analysis_id (4xx family change agreed
 * with the backend); detail text passes through verbatim.
 */
export function castFailureMessage(status, body) {
  const detail = body && typeof body === 'object'
    ? String(body.detail || body.error || '')
    : typeof body === 'string' ? body : '';
  const suffix = detail ? `: ${detail}` : '';
  if (status === 404) return `Cast backend not reachable (404)${suffix || ': endpoint not mounted in this build'}`;
  if (status === 410) return `Server analysis cache expired (410)${suffix}`;
  if (status === 413) return `Cast request exceeds configured limits (413)${suffix}`;
  if (!status) return `Cast backend unreachable${suffix ? ` — ${detail}` : ' (network error)'}`;
  return `Cast API error (${status})${suffix}`;
}

/** Parse a cast API body: JSON object when parseable, else raw text wrapper. */
export function parseCastBody(text) {
  if (text === null || text === undefined || text === '') return null;
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' ? parsed : { detail: String(parsed) };
  } catch {
    return { detail: String(text) };
  }
}

/**
 * FormData for POST /api/cast/analyze with the endpoint's exact field names
 * (image, bank_scope, fallback_palette, include_uncertain). bank_scope is
 * omitted when empty so the server routes without any bank.
 */
export function buildAnalyzeForm({ image, bankScope = '', includeUncertain = false, fallbackPalette = null }) {
  const form = new FormData();
  const name = image && typeof image.name === 'string' && image.name ? image.name : 'page.png';
  form.append('image', image, name);
  if (bankScope) form.append('bank_scope', bankScope);
  form.append('include_uncertain', includeUncertain ? 'true' : 'false');
  if (fallbackPalette !== null && fallbackPalette !== undefined) {
    form.append('fallback_palette', JSON.stringify(fallbackPalette));
  }
  return form;
}

/** Shape of a successful /api/cast/analyze response, honestly flattened. */
export function normalizeAnalyzeResponse(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('Cast analyze returned no payload');
  }
  return {
    analysisId: typeof data.analysis_id === 'string' ? data.analysis_id : '',
    analysis: data.analysis && typeof data.analysis === 'object' ? data.analysis : null,
    hintSet: data.hints && typeof data.hints === 'object' ? data.hints : null,
    fingerprint: typeof data.hints_fingerprint === 'string' && data.hints_fingerprint
      ? data.hints_fingerprint
      : null,
    masksResolved: data.masks_resolved === true,
    provenance: data.v3_provenance && typeof data.v3_provenance === 'object' ? data.v3_provenance : null,
  };
}

/**
 * Shape of a successful /api/cast/hints/route response — same trio as the
 * edit route ({hints, hints_fingerprint, masks_resolved}), honestly
 * flattened; missing pieces stay null/false, never guessed.
 */
export function normalizeRoutedResponse(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('Cast hints/route returned no payload');
  }
  return {
    hintSet: data.hints && typeof data.hints === 'object' ? data.hints : null,
    fingerprint: typeof data.hints_fingerprint === 'string' && data.hints_fingerprint
      ? data.hints_fingerprint
      : null,
    masksResolved: data.masks_resolved === true,
  };
}

/**
 * Body for POST /api/cast/hints/route: the fresh analysis plus the full
 * local hint set (locked/manual edits ride along; the backend is the merge
 * authority). bank_scope is omitted when empty so the server routes bankless.
 */
export function buildRoutePayload({
  hintSet, analysisId = '', bankScope = '', includeUncertain = false, fallbackPalette = null,
}) {
  const payload = {
    analysis_id: analysisId,
    hint_set: canonicalHintSetPayload(hintSet),
    include_uncertain: Boolean(includeUncertain),
  };
  if (bankScope) payload.bank_scope = bankScope;
  if (fallbackPalette !== null && fallbackPalette !== undefined) {
    payload.fallback_palette = fallbackPalette;
  }
  return payload;
}

/**
 * Diff two canonical hint-set states into /api/cast/hints/edit fields.
 * Server-known dots are addressed by hint_id; a dot that never synced has no
 * server identity, so its local-only disable/delete is a no-op server-side
 * and it is submitted as an addition when new. Re-enabling mirrors the
 * backend's explicit update patch (enabled + locked).
 */
export function diffHintEdits(prevState, nextState) {
  const prev = normalizeHintSet(prevState);
  const next = normalizeHintSet(nextState);
  const prevByKey = new Map(prev.points.map((d) => [dotKey(d), d]));
  const nextByKey = new Map(next.points.map((d) => [dotKey(d), d]));
  const updates = [];
  const additions = [];
  const disableIds = [];
  const deleteIds = [];

  for (const [key, dot] of nextByKey) {
    const before = prevByKey.get(key);
    if (!before) {
      if (!dot.hint_id) additions.push(canonicalDotPayload(dot));
      continue;
    }
    if (dot.hint_id) {
      const patch = {};
      if (before.x !== dot.x || before.y !== dot.y) { patch.x = dot.x; patch.y = dot.y; }
      if (JSON.stringify(before.rgb) !== JSON.stringify(dot.rgb)) patch.rgb = dot.rgb;
      if (before.patch !== dot.patch) patch.patch = dot.patch;
      if (before.label !== dot.label) patch.label = dot.label;
      if (before.character_id !== dot.character_id) patch.character_id = dot.character_id;
      if (before.enabled !== dot.enabled) {
        if (dot.enabled) { patch.enabled = true; patch.locked = true; }
      }
      if (Object.keys(patch).length > 0) updates.push({ hint_id: dot.hint_id, patch });
      if (before.enabled && !dot.enabled) disableIds.push(dot.hint_id);
    }
  }
  for (const [key, dot] of prevByKey) {
    if (!nextByKey.has(key) && dot.hint_id) deleteIds.push(dot.hint_id);
  }

  const changed = updates.length + additions.length + disableIds.length + deleteIds.length > 0;
  return { updates, additions, disable_ids: disableIds, delete_ids: deleteIds, changed };
}

/**
 * Body for POST /api/cast/hints/edit: the server applies the diff onto the
 * sent (pre-edit) state. analysis_id is omitted when unknown — the server
 * then returns fingerprint null (masks unresolvable) rather than guessing.
 */
export function buildEditPayload({ hintSet, edits, analysisId = '' }) {
  const payload = {
    hint_set: canonicalHintSetPayload(hintSet),
    updates: edits.updates,
    additions: edits.additions,
    disable_ids: edits.disable_ids,
    delete_ids: edits.delete_ids,
  };
  if (analysisId) payload.analysis_id = analysisId;
  return payload;
}

/**
 * Adopt server-canonical hints after an edit round-trip. The server preserves
 * point order (edits in place, additions appended), so dots zip by position;
 * a locally-added dot inherits the server hint_id at its index and keeps its
 * _localKey so in-progress selection keys survive. Returns a keyMap of
 * oldKey → newId to fold into any live state that drifted during the round
 * trip.
 */
export function adoptServerHints(sentState, serverHints) {
  const sent = normalizeHintSet(sentState);
  const server = normalizeHintSet(serverHints);
  const sentKeys = sent.points.map(dotKey);
  const keyMap = new Map();
  const points = server.points.map((dot, i) => {
    const oldKey = sentKeys[i];
    if (oldKey && dot.hint_id && oldKey !== dot.hint_id) keyMap.set(oldKey, dot.hint_id);
    return oldKey && oldKey !== dot.hint_id ? { ...dot, _localKey: oldKey } : dot;
  });
  return { merged: { ...server, points }, keyMap };
}

/** Fold an adopt keyMap into a live state edited while the round trip ran. */
export function applyKeyMap(state, keyMap) {
  const next = normalizeHintSet(state);
  if (!keyMap || keyMap.size === 0) return next;
  return {
    ...next,
    points: next.points.map((dot) => {
      const newId = keyMap.get(dotKey(dot));
      return newId && !dot.hint_id ? { ...dot, hint_id: newId } : dot;
    }),
  };
}

/**
 * Join key for matching a returned routed dot back to its local origin:
 * backend-agreed (x, y, rgb, patch, label) tuple equality (backend peer
 * 49cafd05). The server's content-hash hint_id derivation is deliberately
 * NOT reimplemented in JS; region_id and mask_ref are provenance and never
 * join keys across re-analyses — spatial reconciliation may reassign them.
 */
export function hintIdentityBasis(dot) {
  const n = normalizeHintDot(dot);
  return JSON.stringify([
    Number(n.x.toFixed(6)), Number(n.y.toFixed(6)), n.rgb, n.patch, n.label,
  ]);
}

/**
 * Adopt a /hints/route response. Merge order is NOT positional-stable
 * (preserved user dots first, fresh auto dots after), so returned dots map
 * back to local state by hint_id first, then by the hint_id content basis
 * for previously-unidentified local additions. Surviving dots keep their
 * _localKey so in-progress selection keys stay valid; keyMap carries
 * oldKey → newId for any key that changed identity.
 */
export function adoptRoutedHints(sentState, serverHints) {
  const sent = normalizeHintSet(sentState);
  const server = normalizeHintSet(serverHints);
  const sentById = new Map();
  const sentByBasis = new Map();
  const addCandidate = (map, key, dot) => {
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(dot);
  };
  for (const dot of sent.points) {
    if (dot.hint_id) addCandidate(sentById, dot.hint_id, dot);
    else addCandidate(sentByBasis, hintIdentityBasis(dot), dot);
  }
  const used = new Set();
  const takeCandidate = (candidates, serverDot) => {
    if (!candidates) return null;
    const available = candidates.filter((candidate) => !used.has(candidate));
    const matchingProvenance = available.find((candidate) => (
      candidate.source === serverDot.source && candidate.locked === serverDot.locked
    ));
    const origin = matchingProvenance || (available.length === 1 ? available[0] : null);
    if (origin) used.add(origin);
    return origin;
  };
  const keyMap = new Map();
  const points = server.points.map((dot) => {
    const origin = takeCandidate(dot.hint_id && sentById.get(dot.hint_id), dot)
      || takeCandidate(sentByBasis.get(hintIdentityBasis(dot)), dot);
    if (!origin) return dot;
    const oldKey = dotKey(origin);
    const newKey = dotKey(dot);
    if (oldKey && newKey && oldKey !== newKey) keyMap.set(oldKey, newKey);
    return origin._localKey ? { ...dot, _localKey: origin._localKey } : dot;
  });
  return { merged: { ...server, points }, keyMap };
}
