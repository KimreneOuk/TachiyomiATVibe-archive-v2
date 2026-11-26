import test from 'node:test';
import assert from 'node:assert/strict';

import {
  HINT_SOURCES, OUTPUT_FIELDS, UPDATABLE_FIELDS,
  clampUnit, clampRgb, clampPatch, rgbToHex, hexToRgb,
  normalizeHintDot, canonicalDotPayload, canonicalHintSetPayload, canAddDots,
} from '../src/components/cast/hint_contracts.js';
import {
  applyHintEdits, addDot, moveDot, deleteDot, setDotEnabled, updateDot,
  makeLocalKeyFactory, summarizeHintSet,
} from '../src/components/cast/hint_state.js';

const BASE_SET = {
  page_w: 1200, page_h: 800, source: 'auto', revision: 1, bank_scope: 'ch21',
  points: [{
    hint_id: 'hint_abc123', x: 0.25, y: 0.5, rgb: [180, 40, 40], patch: 32,
    label: 'hair', source: 'auto', confidence: 0.81, locked: false, enabled: true,
    character_id: null, region_id: 'reg_1', mask_ref: null, provenance: {},
  }],
};

test('contracts: mirrors backend HintDot.to_dict key set and strips UI-only keys', () => {
  const payload = canonicalDotPayload({ ...BASE_SET.points[0], _localKey: 'local_9' });
  assert.deepEqual(Object.keys(payload).sort(), [
    'character_id', 'confidence', 'enabled', 'hint_id', 'label', 'locked',
    'mask_ref', 'patch', 'provenance', 'region_id', 'rgb', 'source', 'x', 'y',
  ]);
  assert.equal('_localKey' in payload, false);
});

test('contracts: canonicalHintSetPayload mirrors backend HintSet.to_dict key set', () => {
  const payload = canonicalHintSetPayload(BASE_SET);
  assert.deepEqual(Object.keys(payload).sort(), [
    'bank_scope', 'page_h', 'page_w', 'points', 'revision', 'source',
  ]);
  assert.equal(payload.points.length, 1);
});

test('contracts: set-level source passes through backend values like "auto_empty"', () => {
  const payload = canonicalHintSetPayload({ ...BASE_SET, source: 'auto_empty', points: [] });
  assert.equal(payload.source, 'auto_empty');
  assert.deepEqual(payload.points, []);
});

test('contracts: clamps match backend to_mcv2_hint_points conversion', () => {
  assert.deepEqual(normalizeHintDot({ x: 1.7, y: -0.2, rgb: [300, -5, 12.6], patch: 0 }), {
    hint_id: '', x: 1, y: 0, rgb: [255, 0, 13], patch: 1, label: null,
    source: 'auto', confidence: null, locked: false, enabled: true,
    character_id: null, region_id: null, mask_ref: null, provenance: {},
  });
  assert.equal(clampUnit('nan'), 0);
  assert.equal(clampPatch(32.7), 33);
  assert.deepEqual(clampRgb(undefined), [0, 0, 0]);
});

test('contracts: invalid source throws like backend HintDot', () => {
  assert.throws(() => normalizeHintDot({ source: 'magic' }), /invalid hint source/);
  assert.deepEqual(HINT_SOURCES, ['auto', 'user_edited', 'user_added', 'character_card']);
  assert.deepEqual(OUTPUT_FIELDS, ['x', 'y', 'rgb', 'patch', 'label', 'enabled']);
  assert.deepEqual(UPDATABLE_FIELDS, [
    'x', 'y', 'rgb', 'patch', 'label', 'character_id', 'region_id', 'mask_ref', 'enabled', 'locked',
  ]);
});

test('contracts: hex helpers round-trip and reject invalid input', () => {
  assert.equal(rgbToHex([255, 0, 16]), '#ff0010');
  assert.deepEqual(hexToRgb('#ff0010'), [255, 0, 16]);
  assert.deepEqual(hexToRgb('ff0010'), [255, 0, 16]);
  assert.equal(hexToRgb('#12345'), null);
  assert.equal(hexToRgb('zzzzzz'), null);
  assert.equal(hexToRgb(null), null);
});

test('state: update marks user_edited + locked with provenance, exactly like backend apply_hint_edits', () => {
  const next = applyHintEdits(BASE_SET, { updates: [{ key: 'hint_abc123', patch: { x: 0.4, y: 0.6, rgb: [10, 200, 30] } }] });
  assert.deepEqual(next.points[0], {
    hint_id: 'hint_abc123', x: 0.4, y: 0.6, rgb: [10, 200, 30], patch: 32,
    label: 'hair', source: 'user_edited', confidence: 0.81, locked: true, enabled: true,
    character_id: null, region_id: 'reg_1', mask_ref: null,
    provenance: { edited_from_source: 'auto' },
  });
  assert.equal(next.revision, 2);
  assert.equal(next.source, 'mixed');
});

test('state: explicit locked:false and valid explicit source are honored in updates', () => {
  const next = applyHintEdits(BASE_SET, {
    updates: [{ key: 'hint_abc123', patch: { label: 'clothing', locked: false, source: 'character_card' } }],
  });
  assert.equal(next.points[0].locked, false);
  assert.equal(next.points[0].source, 'character_card');
  assert.equal(next.points[0].label, 'clothing');
  assert.equal(next.points[0].provenance.edited_from_source, 'auto');
});

test('state: disable mirrors backend (enabled=false, locked=true, user_edited)', () => {
  const next = applyHintEdits(BASE_SET, { disableKeys: ['hint_abc123'] });
  assert.equal(next.points[0].enabled, false);
  assert.equal(next.points[0].locked, true);
  assert.equal(next.points[0].source, 'user_edited');
  // No provenance churn for pure disable, matching backend.
  assert.deepEqual(next.points[0].provenance, {});
});

test('state: delete removes the dot and bumps revision', () => {
  const next = applyHintEdits(BASE_SET, { deleteKeys: ['hint_abc123'] });
  assert.equal(next.points.length, 0);
  assert.equal(next.revision, 2);
});

test('state: additions become user_added + locked dots with clamped values', () => {
  const next = applyHintEdits(BASE_SET, {
    additions: [{ x: 2, y: -1, rgb: [999, 5, 5], patch: 16, label: 'skin', _localKey: 'local_1' }],
  });
  assert.equal(next.points.length, 2);
  const added = next.points[1];
  assert.equal(added.source, 'user_added');
  assert.equal(added.locked, true);
  assert.equal(added.enabled, true);
  assert.equal(added.hint_id, '');
  assert.equal(added._localKey, 'local_1');
  assert.equal(added.x, 1);
  assert.equal(added.y, 0);
  assert.deepEqual(added.rgb, [255, 5, 5]);
  assert.equal(next.source, 'mixed');
});

test('state: disable + update on one dot keeps provenance pointing at the ORIGINAL source', () => {
  const next = applyHintEdits(BASE_SET, {
    disableKeys: ['hint_abc123'],
    updates: [{ key: 'hint_abc123', patch: { x: 0.9 } }],
  });
  assert.equal(next.points[0].enabled, false);
  assert.equal(next.points[0].x, 0.9);
  assert.equal(next.points[0].provenance.edited_from_source, 'auto');
});

test('state: no-op edit batch returns the state unchanged at same revision', () => {
  const next = applyHintEdits(BASE_SET, {});
  assert.equal(next.revision, 1);
  assert.deepEqual(next.points, BASE_SET.points.map((p) => normalizeHintDot(p)));
});

test('state: keys match by _localKey for UI-added dots', () => {
  const withLocal = applyHintEdits(BASE_SET, { additions: [{ x: 0.1, y: 0.1, rgb: [1, 2, 3], _localKey: 'local_1' }] });
  const moved = applyHintEdits(withLocal, { updates: [{ key: 'local_1', patch: { y: 0.9 } }] });
  assert.equal(moved.points[1].y, 0.9);
  assert.equal(moved.points[1].source, 'user_edited');
  assert.equal(moved.points[1].provenance.edited_from_source, 'user_added');
});

test('state: convenience wrappers delegate to applyHintEdits semantics', () => {
  const local = makeLocalKeyFactory();
  const k1 = local();
  const added = addDot(BASE_SET, { x: 0.5, y: 0.5, rgb: [0, 128, 255], localKey: k1 });
  assert.equal(added.points[1]._localKey, 'local_1');
  const moved = moveDot(added, 'local_1', 0.75, 0.25);
  assert.deepEqual([moved.points[1].x, moved.points[1].y], [0.75, 0.25]);
  const recolored = updateDot(moved, 'local_1', { rgb: [255, 255, 0], patch: 64 });
  assert.deepEqual(recolored.points[1].rgb, [255, 255, 0]);
  assert.equal(recolored.points[1].patch, 64);
  const disabled = setDotEnabled(recolored, 'local_1', false);
  assert.equal(disabled.points[1].enabled, false);
  const reenabled = setDotEnabled(disabled, 'local_1', true);
  assert.equal(reenabled.points[1].enabled, true);
  assert.equal(reenabled.points[1].locked, true);
  const afterDelete = deleteDot(reenabled, 'local_1');
  assert.equal(afterDelete.points.length, 1);
});

test('state: all-auto edits keep the previous source instead of "mixed"', () => {
  const autoAdded = addDot(BASE_SET, { x: 0.5, y: 0.5, rgb: [1, 1, 1], localKey: 'l', });
  assert.equal(autoAdded.source, 'mixed');
  const moved = moveDot(BASE_SET, 'hint_abc123', 0.3, 0.3);
  assert.equal(moved.source, 'mixed');
  const metaOnly = applyHintEdits(BASE_SET, { updates: [{ key: 'hint_abc123', patch: { locked: false, source: 'auto' } }] });
  assert.equal(metaOnly.source, 'auto');
});

test('state: summarizeHintSet counts active/disabled/auto/user and editability', () => {
  const two = applyHintEdits(BASE_SET, { additions: [{ x: 0.5, y: 0.5, rgb: [1, 1, 1], _localKey: 'l1' }] });
  const withDisabled = applyHintEdits(two, { disableKeys: ['l1'] });
  const s = summarizeHintSet(withDisabled);
  assert.deepEqual(
    { total: s.total, active: s.active, disabled: s.disabled, auto: s.auto, user: s.user },
    { total: 2, active: 1, disabled: 1, auto: 1, user: 1 },
  );
  assert.equal(s.revision, 3);
  assert.equal(s.canEdit, true);
  assert.equal(summarizeHintSet({ ...BASE_SET, page_w: 0, page_h: 0 }).canEdit, false);
  assert.equal(canAddDots({ ...BASE_SET, page_h: 0 }), false);
});
