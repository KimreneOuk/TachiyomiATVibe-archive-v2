import test from 'node:test';
import assert from 'node:assert/strict';

import {
  PROPOSED_VARIANTS, RESTORATION_PIPELINE, RESTORATION_WIRE_FIELD,
  normalizeAppliedRestorationProfile, normalizeVariantList, parseRestorationCatalog,
  readAppliedVariant, restorationVariantFormFields, restorationVariantReadiness,
  restorationWired, validateRestorationVariant,
} from '../src/components/studio/restoration_variant.js';

const VARIANTS = ['shipped', 'filter_native', 'filter_off', 'undilated_mask', 'soft_paste', 'flux_l', 'no_paper_fade', 'flux_l_undilated_nofade', 'raw_flux'];

test('proposal: contract shape mirrors clean_post variant set and unprefixed field name', () => {
  assert.equal(RESTORATION_WIRE_FIELD, 'restoration_variant');
  assert.equal(RESTORATION_PIPELINE, 'pipeline_v1');
  assert.deepEqual(PROPOSED_VARIANTS, VARIANTS);
});

test('normalizeVariantList: dedupes, lowercases, drops junk, empty stays empty', () => {
  assert.deepEqual(
    normalizeVariantList(['Filter_Off', ' filter_off ', 'FLUX_L', 42, null, '', 'flux_l']),
    ['filter_off', 'flux_l'],
  );
  assert.deepEqual(normalizeVariantList(null), []);
  assert.deepEqual(normalizeVariantList('nope'), []);
});

test('validate: empty/whitespace is unset on any pipeline; known value passes', () => {
  assert.deepEqual(validateRestorationVariant({ pipeline: 'legacy_v0', variant: '' }),
    { ok: true, value: '', unset: true });
  assert.deepEqual(validateRestorationVariant({ pipeline: 'pipeline_v1', variant: '  ' }),
    { ok: true, value: '', unset: true });
  const check = validateRestorationVariant({ pipeline: 'pipeline_v1', variant: 'Filter_Off' });
  assert.equal(check.ok, true);
  assert.equal(check.value, 'filter_off');
  assert.equal(check.unset, false);
});

test('validate: unknown variant mirrors backend wording; non-v1 pipelines rejected, never ignored', () => {
  const unknown = validateRestorationVariant({ pipeline: 'pipeline_v1', variant: 'ink_lum' });
  assert.equal(unknown.ok, false);
  assert.match(unknown.error, /unknown restoration variant 'ink_lum'; known: \[/);
  const knownPart = unknown.error.split('known: [')[1];
  assert.equal(knownPart, `${VARIANTS.slice().sort().join(', ')}]`,
    'error renders the sorted known list exactly like sorted(RESTORATION_VARIANTS)');

  const wrongPipeline = validateRestorationVariant({ pipeline: 'legacy_v0', variant: 'filter_off' });
  assert.equal(wrongPipeline.ok, false);
  assert.equal(wrongPipeline.error, "restoration_variant requires pipeline 'pipeline_v1'",
    'verbatim params.errors() wording');

  // Served list wins over the proposal seed; empty served list skips set check.
  const served = validateRestorationVariant({
    pipeline: 'pipeline_v1', variant: 'beta_only', knownVariants: ['beta_only'],
  });
  assert.equal(served.ok, true);
});

test('formFields: unwired ALWAYS emits nothing — the applied-without-effect lie is pinned shut', () => {
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'pipeline_v1', variant: 'filter_off', wired: false }), {});
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'pipeline_v1', variant: '', wired: false }), {});
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'pipeline_v1', wired: false }), {});
});

test('formFields: wired emits the exact unprefixed field; unset or invalid submit as unset', () => {
  assert.deepEqual(
    restorationVariantFormFields({ pipeline: 'pipeline_v1', variant: 'soft_paste', wired: true }),
    { restoration_variant: 'soft_paste' },
  );
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'pipeline_v1', variant: '', wired: true }), {});
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'pipeline_v1', variant: 'nope', wired: true }), {},
    'invalid values never enter the wire; server stays authoritative');
  assert.deepEqual(restorationVariantFormFields({ pipeline: 'legacy_v0', variant: 'filter_off', wired: true }), {});
});

test('readiness: unwired never blocks dispatch; wired blocks on invalid with verbatim mirror', () => {
  const off = restorationVariantReadiness({ pipeline: 'pipeline_v1', variant: 'flux_l', wired: false });
  assert.equal(off.blocks, false);
  assert.deepEqual(off.reasons, []);

  const bad = restorationVariantReadiness({ pipeline: 'pipeline_v1', variant: 'bogus', wired: true });
  assert.equal(bad.blocks, true);
  assert.match(bad.reasons[0], /unknown restoration variant 'bogus'/);

  assert.equal(restorationVariantReadiness({ pipeline: 'pipeline_v1', variant: 'filter_off', wired: true }).blocks, false);
  assert.equal(restorationVariantReadiness({ pipeline: 'legacy_v0', variant: 'bogus', wired: true }).blocks, false);
});

test('applied profile: verbatim axes copy from the real meta shape; missing is null', () => {
  const meta = {
    pipeline: 'pipeline_v1',
    restoration_profile: {
      filter_max_edge: 1024, guided_filter: true, paste_line_dilate: 3,
      soft_paste: false, l_channel: true, paper_fade: true, apply_without_draft: false,
    },
  };
  assert.deepEqual(normalizeAppliedRestorationProfile(meta), meta.restoration_profile);

  // filter_off actually applied: axis flips, never defaulted back to shipped.
  assert.equal(normalizeAppliedRestorationProfile({
    restoration_profile: { ...meta.restoration_profile, guided_filter: false },
  }).guided_filter, false);

  assert.equal(normalizeAppliedRestorationProfile({}), null);
  assert.equal(normalizeAppliedRestorationProfile(null), null);
  assert.equal(normalizeAppliedRestorationProfile({ restoration_profile: [1, 2] }), null);
});

test('applied variant: recorded name wins; legacy axis-only profiles resolve as implicit shipped', () => {
  // Post-echo backend shape: the resolved name always travels with the profile.
  const recorded = readAppliedVariant({
    restoration_profile: { variant: 'filter_off', guided_filter: false, paper_fade: true },
  });
  assert.deepEqual(recorded, { name: 'filter_off', recorded: true, defaulted: false });

  // Pre-echo runs could only have run shipped (V1 default, no wire field).
  const implicit = readAppliedVariant({
    restoration_profile: { guided_filter: true, paste_line_dilate: 3, soft_paste: false },
  });
  assert.deepEqual(implicit, { name: 'shipped', recorded: false, defaulted: false });

  assert.equal(readAppliedVariant({}), null);
  assert.equal(readAppliedVariant(null), null);
});

test('applied variant: defaulted telemetry marks unset-resolved runs (raw_flux delivery default)', () => {
  const defaulted = readAppliedVariant({
    restoration_profile: { variant: 'raw_flux', defaulted: true, guided_filter: true },
  });
  assert.deepEqual(defaulted, { name: 'raw_flux', recorded: true, defaulted: true });
  // Explicit selections carry defaulted:false; a stray non-boolean never flips it.
  assert.equal(readAppliedVariant({
    restoration_profile: { variant: 'shipped', defaulted: false },
  }).defaulted, false);
  assert.equal(readAppliedVariant({
    restoration_profile: { variant: 'shipped', defaulted: 'yes' },
  }).defaulted, false);
});

test('catalog block: served default, status, and axis deltas parse; malformed blocks stay unserved', () => {
  const entry = {
    id: 'pipeline_v1',
    restoration_variants: {
      default: 'shipped',
      variants: [
        { key: 'shipped', status: 'default', changes: {} },
        { key: 'Filter_Off', status: 'experimental', changes: { guided_filter: false } },
        { key: 'filter_off', status: 'experimental', changes: { duplicate: true } },
        { notAKey: true },
      ],
    },
  };
  const parsed = parseRestorationCatalog(entry);
  assert.equal(parsed.served, true);
  assert.equal(parsed.defaultVariant, 'shipped');
  assert.deepEqual(parsed.known, ['shipped', 'filter_off'], 'lowercased, deduped, junk-free');
  assert.deepEqual(parsed.variants, [
    { key: 'shipped', status: 'default', changes: {} },
    { key: 'filter_off', status: 'experimental', changes: { guided_filter: false } },
  ]);

  for (const missing of [null, undefined, {}, { id: 'pipeline_v1' }, { restoration_variants: 'x' },
    { restoration_variants: [] }]) {
    const unserved = parseRestorationCatalog(missing);
    assert.equal(unserved.served, false);
    assert.deepEqual(unserved.known, []);
  }

  assert.equal(parseRestorationCatalog({ restoration_variants: {
    default: 'shipped', variants: [{ key: 'shipped', status: 'experimental' }],
  } }).served, false, 'an inconsistent served default must not enable selection');

  assert.equal(restorationWired(entry), true);
  assert.equal(restorationWired({ id: 'pipeline_v1' }), false,
    'no served block means the wire field has not landed — UI stays unwired');
});

test('catalog block: raw_flux-default era parses with shipped demoted to experimental', () => {
  const entry = {
    id: 'pipeline_v1',
    restoration_variants: {
      default: 'raw_flux',
      variants: [
        { key: 'raw_flux', status: 'default', changes: {} },
        { key: 'shipped', status: 'experimental', changes: {} },
        { key: 'filter_off', status: 'experimental', changes: { guided_filter: false } },
      ],
    },
  };
  const parsed = parseRestorationCatalog(entry);
  assert.equal(parsed.served, true);
  assert.equal(parsed.defaultVariant, 'raw_flux');
  assert.deepEqual(parsed.known, ['raw_flux', 'shipped', 'filter_off']);
  // The validator keeps explicit values explicit; default-normalization
  // (raw_flux === default → unset) lives in the component and stale detector.
  assert.equal(validateRestorationVariant({ pipeline: 'pipeline_v1', variant: 'raw_flux', knownVariants: parsed.known }).ok, true);
  assert.equal(validateRestorationVariant({ pipeline: 'pipeline_v1', variant: '', knownVariants: parsed.known }).ok, true);
  assert.equal(validateRestorationVariant({ pipeline: 'pipeline_v1', variant: 'shipped', knownVariants: parsed.known }).ok, true);
});
