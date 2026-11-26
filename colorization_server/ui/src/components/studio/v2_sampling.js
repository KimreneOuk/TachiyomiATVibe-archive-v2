/**
 * Pure helpers for the V2 sampling controls over the backend capability
 * block (pipeline/capabilities.py) and run meta.sampling snapshots. Bounds
 * are always read from the payload — nothing here hardcodes a range.
 */

export const STRENGTH_MODES = ['native', 'native_grid', 'sigma'];

function parseBounds(value) {
  if (Array.isArray(value) && value.length === 2) {
    const lo = Math.round(Number(value[0]));
    const hi = Math.round(Number(value[1]));
    if (Number.isFinite(lo) && Number.isFinite(hi) && lo <= hi) return [lo, hi];
    return null;
  }
  if (typeof value === 'string' && /^\d+\.\.\d+$/.test(value)) {
    const [lo, hi] = value.split('..').map((p) => parseInt(p, 10));
    return lo <= hi ? [lo, hi] : null;
  }
  return null;
}

/**
 * Normalize the sampling_capabilities payload; null when the block is absent
 * or missing the v2 refine envelope (controls must disable, not guess).
 */
export function normalizeCapabilities(caps) {
  if (!caps || typeof caps !== 'object') return null;
  const refine = caps.refine_pass_v2 && typeof caps.refine_pass_v2 === 'object'
    ? caps.refine_pass_v2
    : null;
  const evaluationsBounds = refine ? parseBounds(refine.evaluations_bounds) : null;
  const backboneBounds = refine ? parseBounds(refine.backbone_bounds) : null;
  if (!evaluationsBounds || !backboneBounds) return null;
  return {
    scheduler: caps.scheduler && typeof caps.scheduler === 'object' ? caps.scheduler : {},
    plainPass: caps.plain_pass && typeof caps.plain_pass === 'object' ? caps.plain_pass : {},
    refine: {
      evaluationsBounds,
      backboneBounds,
      strengthModes: refine.strength_modes && typeof refine.strength_modes === 'object'
        ? refine.strength_modes
        : {},
      rejectedControls: refine.rejected_controls && typeof refine.rejected_controls === 'object'
        ? refine.rejected_controls
        : {},
      reportedPerRun: Array.isArray(refine.reported_per_run) ? refine.reported_per_run : [],
      conditioningEvidence: typeof refine.conditioning_evidence === 'string' ? refine.conditioning_evidence : '',
      defaultsNote: typeof refine.defaults === 'string' ? refine.defaults : '',
      evaluationsNote: typeof refine.evaluations === 'string' ? refine.evaluations : '',
      draftWeightNote: typeof refine.draft_weight === 'string' ? refine.draft_weight : '',
    },
    legacyV0: caps.legacy_v0_refine && typeof caps.legacy_v0_refine === 'object'
      ? caps.legacy_v0_refine
      : {},
    integration: caps.integration && typeof caps.integration === 'object' ? caps.integration : {},
  };
}

/** Mirror of backend parse_strength: 'native' | 'native_grid:<N>' | 'sigma:<x>'. */
export function parseStrength(raw) {
  const s = String(raw === undefined || raw === null ? '' : raw).trim().toLowerCase();
  if (s === 'native') return { mode: 'native', payload: null };
  const grid = s.match(/^native_grid:(\d+)$/);
  if (grid) return { mode: 'native_grid', payload: parseInt(grid[1], 10) };
  const sigma = s.match(/^sigma:(\d+(?:\.\d*)?)$/);
  if (sigma) return { mode: 'sigma', payload: parseFloat(sigma[1]) };
  throw new Error(`strength must be 'native', 'native_grid:<N>' or 'sigma:<x>'; got ${JSON.stringify(String(raw))}`);
}

export function strengthToSpec(mode, payload) {
  if (mode === 'native') return 'native';
  if (mode === 'native_grid') return `native_grid:${Math.round(Number(payload))}`;
  if (mode === 'sigma') return `sigma:${Number(payload)}`;
  throw new Error(`unknown strength mode '${mode}'`);
}

/**
 * Serialize a complete spec into the studio endpoint's unprefixed form fields
 * (api/studio_api.py: evaluations/strength/draft_chroma as str Form(""), ""
 * = unset, alongside the existing pipeline field). Bench/phone keep f2_*
 * aliases; the studio UI never sends those. null for incomplete specs —
 * never submit a partial triple.
 */
export function specToFormFields(spec) {
  if (!isSpecComplete(spec)) return null;
  return {
    evaluations: String(Number(spec.evaluations)),
    strength: spec.strength,
    draft_chroma: String(Number(spec.draft_chroma)),
  };
}

/**
 * Submission readiness for the selected pipeline. pipeline_v2 requires a
 * complete spec — incomplete specs block dispatch with actionable errors
 * (no silent field omission). Complete specs always emit the unprefixed
 * studio fields: a closed gate stays the server's 400, never a client
 * omission. When caps are unavailable the format-complete fields still
 * submit; the server stays bounds-authoritative.
 */
export function v2SubmissionReadiness({ pipeline, spec, caps } = {}) {
  if (pipeline !== 'pipeline_v2') return { ok: true, fields: null, errors: [] };
  if (!isSpecComplete(spec)) {
    return {
      ok: false,
      fields: null,
      errors: ['v2 sampling incomplete: set evaluations, strength mode and draft chroma explicitly (v2 ships no defaults)'],
    };
  }
  const fields = specToFormFields(spec);
  if (normalizeCapabilities(caps)) {
    const check = validateSpec(spec, caps);
    if (!check.valid) return { ok: false, fields: null, errors: check.errors };
  }
  return { ok: true, fields, errors: [] };
}

/** Backend strength string -> run taxonomy, with the experimental flag. */
export function classifyStrength(raw) {
  const { mode, payload } = parseStrength(raw);
  if (mode === 'sigma') {
    return { mode, payload, taxonomy: 'experimental_rescaled', isExperimental: true };
  }
  return { mode, payload, taxonomy: mode, isExperimental: false };
}

/** True when all three explicit fields are present (v2 has no defaults). */
export function isSpecComplete(spec) {
  if (!spec || typeof spec !== 'object') return false;
  const evaluations = Number(spec.evaluations);
  if (!Number.isInteger(evaluations)) return false;
  if (typeof spec.strength !== 'string' || spec.strength.trim() === '') return false;
  try {
    parseStrength(spec.strength);
  } catch {
    return false;
  }
  return Number.isFinite(Number(spec.draft_chroma));
}

/**
 * Mirror of backend validate(): bounds come from the capability block only.
 * Missing capabilities produce an error — validation never invents a range.
 */
export function validateSpec(spec, caps) {
  const normalized = normalizeCapabilities(caps);
  if (!normalized) {
    return { valid: false, errors: ['sampling capabilities unavailable; bounds cannot be verified'] };
  }
  const errors = [];
  const { evaluationsBounds: [minEval, maxEval], backboneBounds: [, maxBackbone] } = normalized.refine;
  const evaluations = Number(spec && spec.evaluations);
  if (!Number.isInteger(evaluations) || evaluations < minEval || evaluations > maxEval) {
    errors.push(`evaluations must be ${minEval}..${maxEval} (advertised envelope; exact count honored in every mode)`);
  }
  let parsed = null;
  try {
    parsed = parseStrength(spec && spec.strength);
  } catch (exc) {
    errors.push(exc.message);
    return { valid: false, errors };
  }
  if (parsed.mode === 'native_grid' && !(evaluations < parsed.payload && parsed.payload <= maxBackbone)) {
    errors.push(`native_grid backbone must be ${evaluations + 1}..${maxBackbone} (the tail keeps exactly ${evaluations} evaluations)`);
  }
  if (parsed.mode === 'sigma' && !(0 < parsed.payload && parsed.payload <= 1)) {
    errors.push('sigma strength must be in (0.0, 1.0]');
  }
  const draftChroma = Number(spec && spec.draft_chroma);
  if (!Number.isFinite(draftChroma) || draftChroma < 0 || draftChroma > 1) {
    errors.push('draft_chroma must be 0.0-1.0');
  }
  return { valid: errors.length === 0, errors };
}

/** Gate state from the catalog projection; the unavailable reason passes through verbatim. */
export function pipelineGateState(catalogEntry) {
  if (!catalogEntry || typeof catalogEntry !== 'object') {
    return { available: false, experimental: false, reason: 'catalog entry unavailable', samplingCapabilities: null };
  }
  return {
    available: Boolean(catalogEntry.available),
    experimental: Boolean(catalogEntry.experimental),
    reason: typeof catalogEntry.unavailable_reason === 'string' ? catalogEntry.unavailable_reason : '',
    samplingCapabilities: normalizeCapabilities(catalogEntry.sampling_capabilities),
  };
}

/** Rejected controls verbatim: {name, reason}[] — surfaced, never offered. */
export function rejectedControlList(caps) {
  const normalized = normalizeCapabilities(caps);
  if (!normalized) return [];
  return Object.entries(normalized.refine.rejectedControls).map(([name, reason]) => ({
    name,
    reason: String(reason),
  }));
}

const ROW_ORDER = ['taxonomy', 'evaluations', 'backbone_steps', 'start_sigma', 'draft_weight', 'seq_len', 'walk_sigmas'];

/**
 * Rows for the applied-effective display from run.sampling (meta.sampling
 * surfaced by finalize_snapshot; absent on v0/v1 runs and until the backend
 * delta lands). Requested echo kept separate from recomputed applied values.
 */
export function effectiveRows(effective) {
  if (!effective || typeof effective !== 'object') return null;
  const requested = effective.requested && typeof effective.requested === 'object' ? effective.requested : {};
  const rows = [];
  for (const key of ROW_ORDER) {
    if (effective[key] === undefined) continue;
    rows.push({
      key,
      label: key,
      value: Array.isArray(effective[key])
        ? effective[key].map((v) => String(v)).join(' ')
        : String(effective[key]),
      experimental: key === 'taxonomy' && effective[key] === 'experimental_rescaled',
    });
  }
  const reqEval = Number(requested.evaluations);
  const applied = effective.evaluations !== undefined ? Number(effective.evaluations) : null;
  return {
    rows,
    requestedDraftChroma: requested.draft_chroma,
    requestedStrength: requested.strength,
    evaluationsMismatch: Number.isFinite(reqEval) && applied !== null && reqEval !== applied,
    taxonomy: typeof effective.taxonomy === 'string' ? effective.taxonomy : '',
  };
}
