import test from 'node:test';
import assert from 'node:assert/strict';

import {
  STRENGTH_MODES,
  normalizeCapabilities, parseStrength, strengthToSpec, specToFormFields, classifyStrength,
  isSpecComplete, validateSpec, pipelineGateState, rejectedControlList, effectiveRows,
  v2SubmissionReadiness,
} from '../src/components/studio/v2_sampling.js';

// Shape mirrors pipeline/capabilities.py sampling_capabilities().
const CAPS = {
  scheduler: { node: 'Flux2Scheduler', schema_steps: '1..4096', distilled_steps: '1..4' },
  plain_pass: { steps: '1..4', semantics: 'full native schedule walk' },
  refine_pass_v2: {
    evaluations_bounds: [1, 4],
    backbone_bounds: [2, 8],
    evaluations: 'exact 1..4 in every mode',
    strength_modes: {
      native: 'full walk of the native E-step schedule',
      native_grid: 'exactly E evaluations walking a longer backbone tail',
      experimental_rescaled: 'exactly E evaluations at an arbitrary start sigma',
    },
    defaults: 'pending baseline: no v2 default replaces shipped v0 behavior',
    rejected_controls: {
      start_step_index: 'derives evaluations (N-k) -- breaks exact counts',
      denoise_fraction: 'SplitSigmasDenoise quantizes at N<=4',
    },
    reported_per_run: ['requested', 'taxonomy', 'evaluations'],
    conditioning_evidence: 'only legacy_v0 (8, 5) exercised',
    draft_weight: 'exact per run: 1 - start_sigma',
  },
  legacy_v0_refine: { refine_backbone_steps: 8, refine_tail_steps: 5 },
  integration: { manual_sigmas_node: '92:90', manual_sigmas_requires: 'v2 template variant' },
};

const CATALOG_ENTRY = {
  id: 'pipeline_v2', name: 'Decoupled FLUX', available: false, experimental: true,
  unavailable_reason: 'implemented in this build; experimental — availability gated on baseline approval',
  sampling_capabilities: CAPS,
};

test('capabilities: normalization parses bounds; missing/malformed envelope disables honestly', () => {
  const caps = normalizeCapabilities(CAPS);
  assert.deepEqual(caps.refine.evaluationsBounds, [1, 4]);
  assert.deepEqual(caps.refine.backboneBounds, [2, 8]);
  assert.equal(caps.refine.defaultsNote.includes('pending baseline'), true);
  assert.deepEqual(Object.keys(caps.refine.rejectedControls), ['start_step_index', 'denoise_fraction']);
  assert.equal(normalizeCapabilities(null), null);
  assert.equal(normalizeCapabilities({}), null);
  assert.equal(normalizeCapabilities({ refine_pass_v2: { evaluations_bounds: [1, 4] } }), null);
  assert.equal(normalizeCapabilities({ refine_pass_v2: { evaluations_bounds: [4, 1], backbone_bounds: [2, 8] } }), null);
  assert.equal(normalizeCapabilities({ refine_pass_v2: { evaluations_bounds: 'junk', backbone_bounds: [2, 8] } }), null);
  const strBounds = normalizeCapabilities({
    refine_pass_v2: { evaluations_bounds: '1..4', backbone_bounds: '2..8' },
  });
  assert.deepEqual(strBounds.refine.evaluationsBounds, [1, 4]);
});

test('strength: parse mirrors backend regexes exactly', () => {
  assert.deepEqual(parseStrength('native'), { mode: 'native', payload: null });
  assert.deepEqual(parseStrength(' NATIVE '), { mode: 'native', payload: null });
  assert.deepEqual(parseStrength('native_grid:6'), { mode: 'native_grid', payload: 6 });
  assert.deepEqual(parseStrength('sigma:0.85'), { mode: 'sigma', payload: 0.85 });
  assert.deepEqual(parseStrength('sigma:1'), { mode: 'sigma', payload: 1 });
  assert.throws(() => parseStrength('denoise:0.5'), /strength must be/);
  assert.throws(() => parseStrength('sigma:.5'), /strength must be/);
  assert.throws(() => parseStrength('native_grid:6.5'), /strength must be/);
  assert.throws(() => parseStrength(''), /strength must be/);
  assert.throws(() => parseStrength(null), /strength must be/);
});

test('strength: strengthToSpec formats accepted-by-backend strings', () => {
  assert.equal(strengthToSpec('native'), 'native');
  assert.equal(strengthToSpec('native_grid', 8), 'native_grid:8');
  assert.equal(strengthToSpec('sigma', 0.85), 'sigma:0.85');
  assert.equal(strengthToSpec('sigma', 1), 'sigma:1');
  assert.throws(() => strengthToSpec('denoise', 0.5), /unknown strength mode/);
  assert.deepEqual(STRENGTH_MODES, ['native', 'native_grid', 'sigma']);
});

test('classify: sigma is the only experimental taxonomy; grid stays native_grid', () => {
  assert.deepEqual(classifyStrength('native'), { mode: 'native', payload: null, taxonomy: 'native', isExperimental: false });
  assert.deepEqual(classifyStrength('native_grid:8'), { mode: 'native_grid', payload: 8, taxonomy: 'native_grid', isExperimental: false });
  const sigma = classifyStrength('sigma:0.5');
  assert.equal(sigma.taxonomy, 'experimental_rescaled');
  assert.equal(sigma.isExperimental, true);
});

test('validate: bounds come from the capability block, never literals', () => {
  const ok = { evaluations: 3, strength: 'native_grid:8', draft_chroma: 0.5 };
  assert.deepEqual(validateSpec(ok, CAPS), { valid: true, errors: [] });

  const beyond = validateSpec({ evaluations: 5, strength: 'native', draft_chroma: 0.5 }, CAPS);
  assert.equal(beyond.valid, false);
  assert.match(beyond.errors[0], /evaluations must be 1\.\.4 \(advertised envelope/);

  const zero = validateSpec({ evaluations: 0, strength: 'native', draft_chroma: 0.5 }, CAPS);
  assert.equal(zero.valid, false);

  const badGrid = validateSpec({ evaluations: 4, strength: 'native_grid:4', draft_chroma: 0.5 }, CAPS);
  assert.equal(badGrid.valid, false);
  assert.match(badGrid.errors[0], /native_grid backbone must be 5\.\.8/);

  const badGridHigh = validateSpec({ evaluations: 1, strength: 'native_grid:9', draft_chroma: 0.5 }, CAPS);
  assert.match(badGridHigh.errors[0], /native_grid backbone must be 2\.\.8/);

  const sigmaZero = validateSpec({ evaluations: 2, strength: 'sigma:0', draft_chroma: 0.5 }, CAPS);
  assert.match(sigmaZero.errors[0], /sigma strength must be in \(0\.0, 1\.0\]/);

  const sigmaOne = validateSpec({ evaluations: 2, strength: 'sigma:1', draft_chroma: 0.5 }, CAPS);
  assert.equal(sigmaOne.valid, true);

  const badChroma = validateSpec({ evaluations: 2, strength: 'native', draft_chroma: -0.1 }, CAPS);
  assert.match(badChroma.errors[0], /draft_chroma must be 0\.0-1\.0/);

  const noChroma = validateSpec({ evaluations: 2, strength: 'native' }, CAPS);
  assert.match(noChroma.errors[0], /draft_chroma must be 0\.0-1\.0/);

  // Missing capabilities -> error, never a hardcoded pass.
  assert.deepEqual(validateSpec(ok, null).errors, ['sampling capabilities unavailable; bounds cannot be verified']);
  assert.equal(validateSpec(ok, {}).valid, false);

  const badStrength = validateSpec({ evaluations: 2, strength: 'denoise:0.5', draft_chroma: 0.5 }, CAPS);
  assert.match(badStrength.errors[0], /strength must be/);
});

test('spec completeness: v2 has no defaults, incomplete specs are detectable', () => {  assert.equal(isSpecComplete(null), false);
  assert.equal(isSpecComplete({}), false);
  assert.equal(isSpecComplete({ evaluations: 2, strength: 'native' }), false);
  assert.equal(isSpecComplete({ evaluations: 2, strength: '', draft_chroma: 0.5 }), false);
  assert.equal(isSpecComplete({ evaluations: 2, strength: 'bogus', draft_chroma: 0.5 }), false);
  assert.equal(isSpecComplete({ evaluations: 2.5, strength: 'native', draft_chroma: 0.5 }), false);
  assert.equal(isSpecComplete({ evaluations: 2, strength: 'native', draft_chroma: 0 }), true);
  assert.equal(isSpecComplete({ evaluations: 1, strength: 'native_grid:2', draft_chroma: 1 }), true);
});

test('specToFormFields: exact studio wire encoding (unprefixed); incomplete specs never submit', () => {
  assert.deepEqual(
    specToFormFields({ evaluations: 3, strength: 'native', draft_chroma: 0.5 }),
    { evaluations: '3', strength: 'native', draft_chroma: '0.5' },
  );
  assert.deepEqual(
    specToFormFields({ evaluations: 1, strength: 'native_grid:8', draft_chroma: 1 }),
    { evaluations: '1', strength: 'native_grid:8', draft_chroma: '1' },
  );
  assert.deepEqual(
    specToFormFields({ evaluations: 2, strength: 'sigma:0.85', draft_chroma: 0 }),
    { evaluations: '2', strength: 'sigma:0.85', draft_chroma: '0' },
  );
  // Bench/phone f2_* aliases must never leak into the studio wire.
  const fields = specToFormFields({ evaluations: 3, strength: 'native', draft_chroma: 0.5 });
  assert.deepEqual(Object.keys(fields).sort(), ['draft_chroma', 'evaluations', 'strength']);
  assert.equal(specToFormFields({ evaluations: 2, strength: 'native' }), null);
  assert.equal(specToFormFields(null), null);
});

test('v2SubmissionReadiness: non-v2 pipelines are never blocked or augmented', () => {
  const res = v2SubmissionReadiness({ pipeline: 'legacy_v0', spec: null, caps: CAPS });
  assert.deepEqual(res, { ok: true, fields: null, errors: [] });
});

test('v2SubmissionReadiness: incomplete spec blocks dispatch with an actionable error', () => {
  const res = v2SubmissionReadiness({ pipeline: 'pipeline_v2', spec: { evaluations: 2, strength: '' }, caps: CAPS });
  assert.equal(res.ok, false);
  assert.equal(res.fields, null);
  assert.match(res.errors[0], /v2 sampling incomplete.*explicitly/);
  assert.match(res.errors[0], /v2 ships no defaults/);
});

test('v2SubmissionReadiness: complete valid spec emits exact studio fields even while gated', () => {
  const res = v2SubmissionReadiness({
    pipeline: 'pipeline_v2',
    spec: { evaluations: 3, strength: 'native_grid:8', draft_chroma: 0.5 },
    caps: CAPS,
  });
  assert.equal(res.ok, true);
  assert.deepEqual(res.fields, {
    evaluations: '3', strength: 'native_grid:8', draft_chroma: '0.5',
  });
});

test('v2SubmissionReadiness: bounds-invalid spec blocks with validateSpec wording', () => {
  const res = v2SubmissionReadiness({
    pipeline: 'pipeline_v2',
    spec: { evaluations: 5, strength: 'native', draft_chroma: 0.5 },
    caps: CAPS,
  });
  assert.equal(res.ok, false);
  assert.match(res.errors[0], /evaluations must be 1\.\.4 \(advertised envelope/);
});

test('v2SubmissionReadiness: caps unavailable still submits format-complete fields (server authoritative)', () => {
  const res = v2SubmissionReadiness({
    pipeline: 'pipeline_v2',
    spec: { evaluations: 4, strength: 'sigma:1', draft_chroma: 0 },
    caps: null,
  });
  assert.equal(res.ok, true);
  assert.deepEqual(res.fields, {
    evaluations: '4', strength: 'sigma:1', draft_chroma: '0',
  });
});

test('gate: catalog entry drives disabled state with verbatim reason', () => {
  const gate = pipelineGateState(CATALOG_ENTRY);
  assert.equal(gate.available, false);
  assert.equal(gate.experimental, true);
  assert.match(gate.reason, /gated on baseline approval/);
  assert.deepEqual(gate.samplingCapabilities.refine.evaluationsBounds, [1, 4]);

  const missing = pipelineGateState(null);
  assert.equal(missing.available, false);
  assert.equal(missing.reason, 'catalog entry unavailable');
  assert.equal(missing.samplingCapabilities, null);

  const noCaps = pipelineGateState({ ...CATALOG_ENTRY, sampling_capabilities: undefined });
  assert.equal(noCaps.samplingCapabilities, null);
  assert.equal(noCaps.available, false);
});

test('rejected controls: surfaced verbatim for disclosure, never offered', () => {
  const list = rejectedControlList(CAPS);
  assert.deepEqual(list.map((r) => r.name), ['start_step_index', 'denoise_fraction']);
  assert.match(list[0].reason, /breaks exact counts/);
  assert.deepEqual(rejectedControlList(null), []);
});

const EFFECTIVE = {
  requested: { evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.4 },
  taxonomy: 'experimental_rescaled',
  evaluations: 3,
  backbone_steps: 3,
  start_sigma: 0.7,
  draft_weight: 0.3,
  seq_len: 1024,
  walk_sigmas: [0.7, 0.31, 0.12, 0],
};

test('effective rows: authoritative facts render with taxonomy badge and requested echo', () => {
  const rows = effectiveRows(EFFECTIVE);
  assert.equal(rows.taxonomy, 'experimental_rescaled');
  assert.equal(rows.requestedStrength, 'sigma:0.7');
  assert.equal(rows.requestedDraftChroma, 0.4);
  assert.equal(rows.evaluationsMismatch, false);
  const byKey = Object.fromEntries(rows.rows.map((r) => [r.key, r]));
  assert.equal(byKey.taxonomy.experimental, true);
  assert.equal(byKey.evaluations.value, '3');
  assert.equal(byKey.walk_sigmas.value, '0.7 0.31 0.12 0');
  assert.equal(effectiveRows(null), null);
  assert.equal(effectiveRows({}).rows.length, 0);
});

test('effective rows: requested≠applied evaluations mismatch is flagged, never hidden', () => {
  const tampered = { ...EFFECTIVE, evaluations: 2 };
  const rows = effectiveRows(tampered);
  assert.equal(rows.evaluationsMismatch, true);
});
