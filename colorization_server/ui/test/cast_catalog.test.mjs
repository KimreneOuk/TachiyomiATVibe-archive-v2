import test from 'node:test';
import assert from 'node:assert/strict';

import {
  normalizeBank, findCharacter, groupSwatchesByLabel,
  normalizePageAnalysis, resolveAvailability,
} from '../src/components/cast/cast_catalog.js';

const BANK = {
  bank_id: 'bank_9f2c', scope: 'ch21', revision: 3, embedder_id: '',
  characters: [{
    character_id: 'char_1a2b3c4d5e6f', name: 'Hero', refs: 2,
    swatches: [
      { swatch_id: 'sw_light', rgb: [240, 220, 200], hex: '#f0dcc8', weight: 0.2, label: 'hair' },
      { swatch_id: 'sw_dark', rgb: [20, 10, 5], hex: '#140a05', weight: 0.5, label: 'hair' },
      { swatch_id: 'sw_mid', rgb: [120, 80, 60], hex: '#78503c', weight: 0.3, label: 'hair' },
      { swatch_id: 'sw_skin', rgb: [250, 220, 190], hex: '#fadcbe', weight: 0.4, label: 'skin' },
    ],
    aliases: ['protagonist'], locked: false, notes: 'lead role',
  }],
};

test('bank: normalize passes canonical fields through and fills safe defaults', () => {
  const b = normalizeBank(BANK);
  assert.equal(b.bank_id, 'bank_9f2c');
  assert.equal(b.scope, 'ch21');
  assert.equal(b.revision, 3);
  assert.equal(b.characters.length, 1);
  assert.equal(b.characters[0].character_id, 'char_1a2b3c4d5e6f');
  assert.deepEqual(b.characters[0].swatches[0], {
    swatch_id: 'sw_light', rgb: [240, 220, 200], hex: '#f0dcc8', weight: 0.2, label: 'hair',
  });
  assert.equal(normalizeBank(null), null);
  assert.equal(normalizeBank('nope'), null);
  const sparse = normalizeBank({ scope: 's', characters: [{ name: 'X' }, null, 42] });
  assert.equal(sparse.characters.length, 1);
  assert.deepEqual(sparse.characters[0].swatches, []);
  assert.equal(sparse.characters[0].locked, false);
});

test('bank: groupSwatchesByLabel orders darkest-first like backend swatches_for_label', () => {
  const c = findCharacter(BANK, 'char_1a2b3c4d5e6f');
  const groups = groupSwatchesByLabel(c);
  const hair = groups.find((g) => g.label === 'hair');
  assert.deepEqual(hair.swatches.map((s) => s.swatch_id), ['sw_dark', 'sw_mid', 'sw_light']);
  const skin = groups.find((g) => g.label === 'skin');
  assert.equal(skin.swatches.length, 1);
});

test('bank: findCharacter returns null for unknown ids or missing bank', () => {
  assert.equal(findCharacter(BANK, 'char_1a2b3c4d5e6f').name, 'Hero');
  assert.equal(findCharacter(BANK, 'char_missing'), null);
  assert.equal(findCharacter(null, 'char_1a2b3c4d5e6f'), null);
  assert.equal(findCharacter(BANK, ''), null);
});

test('analysis: normalizePageAnalysis derives uncertain ids from regions when absent', () => {
  const pa = normalizePageAnalysis({
    page_w: 900, page_h: 1300, detector: '',
    regions: [
      { region_id: 'r1', uncertain: true },
      { region_id: 'r2', uncertain: false },
    ],
    needs_review: false, unavailable: {},
  });
  assert.deepEqual(pa.uncertain_region_ids, ['r1']);
  assert.equal(pa.needs_review, false);
  assert.equal(normalizePageAnalysis(null), null);
});

function runAvailability(input) {
  return resolveAvailability(input);
}

test('availability: missing bank and analysis surface honest reasons, never guesses', () => {
  const a = runAvailability({});
  assert.equal(a.bankReady, false);
  assert.equal(a.analysisReady, false);
  const features = Object.fromEntries(a.unavailable.map((u) => [u.feature, u.reason]));
  assert.equal(features.character_bank, 'No character bank provided');
  assert.equal(features.page_analysis, 'No page analysis provided');
});

test('availability: empty bank and empty analysis report their own reasons', () => {
  const a = runAvailability({ bank: { scope: 's', characters: [] }, pageAnalysis: { detector: '', regions: [] } });
  const features = Object.fromEntries(a.unavailable.map((u) => [u.feature, u.reason]));
  assert.equal(features.character_bank, 'Character bank is empty');
  assert.equal(features.page_analysis, 'Page analysis has no detector or regions');
  assert.equal(a.bankReady, false);
  assert.equal(a.analysisReady, false);
});

test('availability: pageAnalysis.unavailable entries pass through verbatim when a detector ran', () => {
  const a = runAvailability({
    bank: BANK,
    pageAnalysis: {
      detector: 'magiv2', page_w: 900, page_h: 1300, regions: [{ region_id: 'r1' }],
      needs_review: true, uncertain_region_ids: ['r1'],
      unavailable: { 'magiv2-crop-embedder': 'model weights not cached' },
    },
  });
  assert.equal(a.bankReady, true);
  assert.equal(a.analysisReady, true);
  assert.ok(a.unavailable.some((u) => u.feature === 'magiv2-crop-embedder' && u.reason === 'model weights not cached'));
  assert.equal(a.uncertainCount, 1);
  assert.equal(a.needsReview, true);
});

test('availability: capabilities available:false and unknown availability are separated', () => {
  const a = runAvailability({
    bank: BANK,
    pageAnalysis: { detector: 'magiv2', page_w: 10, page_h: 10, regions: [{ region_id: 'r1' }] },
    capabilities: {
      'magiv2-detector': { available: false, unavailable_reason: 'weights not cached' },
      'mcv2-hinter': { available: true },
      'legacy-hinter': { adapter_id: 'legacy-hinter' },
    },
  });
  const emb = a.unavailable.find((u) => u.feature === 'magiv2-detector');
  assert.equal(emb.reason, 'weights not cached');
  assert.ok(!a.unavailable.some((u) => u.feature === 'mcv2-hinter'));
  assert.ok(a.warnings.some((w) => w.feature === 'legacy-hinter'));
});

test('availability: informational hardware probe is ignored, only AdapterCapabilities judged', () => {
  const a = runAvailability({
    bank: BANK,
    pageAnalysis: { detector: 'magiv2', page_w: 10, page_h: 10, regions: [{ region_id: 'r1' }] },
    capabilities: {
      hardware: { cuda_available: false, free_vram_bytes: 0, total_vram_bytes: 0, cpu_count: 8 },
      detector: { adapter_id: 'magiv2-detector', available: false, unavailable_reason: 'full MAGIv2 not cached' },
      embedder: { adapter_id: 'magiv2-crop-embedder', available: false, unavailable_reason: 'weights not cached' },
      classifier: { adapter_id: 'clip-classifier', available: true },
    },
  });
  const features = a.unavailable.map((u) => u.feature);
  assert.deepEqual(features.sort(), ['detector', 'embedder']);
  assert.ok(!features.includes('hardware'), 'hardware probe must never be judged as a capability');
  assert.equal(a.warnings.length, 0);
});

test('availability: capabilities also accepted as an array of {id, ...}', () => {
  const a = runAvailability({
    bank: BANK,
    pageAnalysis: { detector: 'magiv2', page_w: 10, page_h: 10, regions: [{ region_id: 'r1' }] },
    capabilities: [{ id: 'magiv2-crop-embedder', available: false, unavailable_reason: 'no weights' }],
  });
  assert.ok(a.unavailable.some((u) => u.feature === 'magiv2-crop-embedder' && u.reason === 'no weights'));
});

test('availability: fully-provided inputs report ready with no fabricated warnings', () => {
  const a = runAvailability({
    bank: BANK,
    pageAnalysis: { detector: 'magiv2', page_w: 10, page_h: 10, regions: [{ region_id: 'r1' }], unavailable: {} },
    capabilities: { 'magiv2-detector': { available: true } },
  });
  assert.equal(a.bankReady, true);
  assert.equal(a.analysisReady, true);
  assert.equal(a.unavailable.length, 0);
  assert.equal(a.warnings.length, 0);
  assert.equal(a.needsReview, false);
});
