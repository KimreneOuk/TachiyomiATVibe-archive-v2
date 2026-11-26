import test from 'node:test';
import assert from 'node:assert/strict';

import {
  CAST_ENDPOINTS, adoptRoutedHints, adoptServerHints, applyKeyMap, buildAnalyzeForm,
  buildEditPayload, buildRoutePayload, castFailureMessage, diffHintEdits, normalizeAnalyzeResponse,
  normalizeCastCapabilities, parseCastBody,
} from '../src/components/studio/cast_intake.js';

const CAPS = {
  hardware: { cuda_available: true, free_vram_bytes: 1, total_vram_bytes: 2, cpu_count: 8 },
  detector: {
    adapter_id: 'magiv2-detector', role: 'detector', available: false,
    unavailable_reason: 'magiv2 detector weights not found in local cache',
  },
  embedder: { adapter_id: 'magiv2-embedder', role: 'embedder', available: true, unavailable_reason: '' },
};

test('capabilities: missing payload reports unreachable, never available', () => {
  for (const bad of [null, undefined, 'nope', 42]) {
    const report = normalizeCastCapabilities(bad);
    assert.equal(report.reachable, false);
    assert.ok(report.unavailable.length >= 1);
    assert.ok(report.unavailable[0].feature === 'cast_runtime');
  }
});

test('capabilities: hardware probe ignored; detector reason verbatim; no fake availability', () => {
  const report = normalizeCastCapabilities(CAPS);
  assert.equal(report.reachable, true);
  assert.deepEqual(report.unavailable, [
    { feature: 'detector', reason: 'magiv2 detector weights not found in local cache' },
  ]);
  assert.deepEqual(report.warnings, []);

  const allGood = normalizeCastCapabilities({
    hardware: CAPS.hardware,
    detector: { adapter_id: 'd', role: 'detector', available: true, unavailable_reason: '' },
    embedder: CAPS.embedder,
  });
  assert.equal(allGood.reachable, true);
  assert.deepEqual(allGood.unavailable, []);
});

test('failure messages: statuses map to honest text with verbatim detail', () => {
  assert.match(castFailureMessage(404, null), /not reachable \(404\)/);
  assert.match(castFailureMessage(404, null), /not mounted in this build/);
  assert.match(castFailureMessage(410, { detail: 'unknown analysis_id' }), /\(410\): unknown analysis_id/);
  for (const detail of ['page too large', 'JSON body exceeds 2097152 bytes', 'hint_set exceeds 512 points']) {
    assert.equal(
      castFailureMessage(413, { detail }),
      `Cast request exceeds configured limits (413): ${detail}`,
      '413 keeps the backend detail verbatim without implying only image size is responsible',
    );
  }
  assert.match(castFailureMessage(0, null), /unreachable/);
  assert.match(castFailureMessage(500, { detail: 'boom' }), /\(500\): boom/);
  assert.match(castFailureMessage(400, 'plain text'), /\(400\): plain text/);
  // Review-hardened contract: injected adapter failure on analyze answers 503.
  assert.match(
    castFailureMessage(503, { detail: 'cast analysis unavailable: embedder offline' }),
    /\(503\): cast analysis unavailable: embedder offline/,
  );
});

test('parseCastBody: JSON objects kept, non-JSON wrapped as detail, empty is null', () => {
  assert.deepEqual(parseCastBody('{"detail":"x"}'), { detail: 'x' });
  assert.deepEqual(parseCastBody('"str"'), { detail: 'str' });
  assert.deepEqual(parseCastBody('oops'), { detail: 'oops' });
  assert.equal(parseCastBody(''), null);
  assert.equal(parseCastBody(null), null);
});

test('analyze form: exact endpoint field names and encodings', () => {
  const blob = new Blob(['abc'], { type: 'image/png' });
  const form = buildAnalyzeForm({
    image: blob, bankScope: 'manga_chapter_01', includeUncertain: false,
    fallbackPalette: { hair: [[10, 20, 30]] },
  });
  assert.equal(form.get('bank_scope'), 'manga_chapter_01');
  assert.equal(form.get('include_uncertain'), 'false');
  assert.equal(form.get('fallback_palette'), '{"hair":[[10,20,30]]}');
  const image = form.get('image');
  assert.ok(image instanceof Blob);

  const minimal = buildAnalyzeForm({ image: blob });
  assert.equal(minimal.get('bank_scope'), null, 'empty scope omitted so server routes bankless');
  assert.equal(minimal.get('include_uncertain'), 'false');
  assert.equal(minimal.get('fallback_palette'), null);
  const named = buildAnalyzeForm({ image: new File(['x'], 'p01.png', { type: 'image/png' }) });
  assert.equal(named.get('image').name, 'p01.png');
  assert.ok(CAST_ENDPOINTS.analyze.startsWith('/api/cast/'));
});

test('route payload: carries current analysis, full hints, and requested routing options', () => {
  const hintSet = {
    page_w: 800, page_h: 600, source: 'auto', revision: 1, bank_scope: 's1',
    points: [{
      hint_id: 'hint_b', x: 0.5, y: 0.5, rgb: [0, 255, 0], patch: 32,
      label: 'skin', source: 'auto', enabled: true,
    }],
  };
  const fallbackPalette = { hair: [[10, 20, 30]] };
  const payload = buildRoutePayload({
    hintSet, analysisId: 'an_fresh', bankScope: 's1',
    includeUncertain: true, fallbackPalette,
  });
  assert.equal(payload.analysis_id, 'an_fresh');
  assert.deepEqual(payload.hint_set.points.map((dot) => dot.hint_id), ['hint_b']);
  assert.equal(payload.bank_scope, 's1');
  assert.equal(payload.include_uncertain, true);
  assert.deepEqual(payload.fallback_palette, fallbackPalette);
  assert.equal(JSON.stringify(payload).includes('_localKey'), false);
});

test('analyze response: honest flattening; absent fingerprint/masks stay falsy', () => {
  const full = normalizeAnalyzeResponse({
    analysis_id: 'an_1',
    analysis: { detector: 'magiv2', page_w: 100, page_h: 200, regions: [] },
    hints: { page_w: 100, page_h: 200, source: 'auto', revision: 1, bank_scope: '', points: [] },
    hints_fingerprint: 'fp_abc',
    masks_resolved: true,
    v3_provenance: { x: 1 },
  });
  assert.equal(full.analysisId, 'an_1');
  assert.equal(full.fingerprint, 'fp_abc');
  assert.equal(full.masksResolved, true);
  assert.deepEqual(full.provenance, { x: 1 });

  const bare = normalizeAnalyzeResponse({ analysis_id: 'an_2', analysis: {}, hints: {} });
  assert.equal(bare.fingerprint, null);
  assert.equal(bare.masksResolved, false);
  assert.equal(bare.provenance, null);
  assert.throws(() => normalizeAnalyzeResponse(null), /no payload/);
});

const SYNCED = {
  page_w: 800, page_h: 600, source: 'auto', revision: 1, bank_scope: 's1',
  points: [
    { hint_id: 'hint_a', x: 0.1, y: 0.2, rgb: [255, 0, 0], patch: 32, label: 'hair', source: 'auto', enabled: true },
    { hint_id: 'hint_b', x: 0.5, y: 0.5, rgb: [0, 255, 0], patch: 32, label: 'skin', source: 'auto', enabled: true },
  ],
};

test('diff: no-op states produce no server payload', () => {
  const edits = diffHintEdits(SYNCED, SYNCED);
  assert.equal(edits.changed, false);
  assert.deepEqual(edits, {
    updates: [], additions: [], disable_ids: [], delete_ids: [], changed: false,
  });
});

test('diff: move and recolor address server dots by hint_id patch', () => {
  const next = {
    ...SYNCED,
    points: [
      { ...SYNCED.points[0], x: 0.3, y: 0.4 },
      { ...SYNCED.points[1], rgb: [10, 20, 30], patch: 64, label: 'eyes' },
    ],
  };
  const edits = diffHintEdits(SYNCED, next);
  assert.equal(edits.changed, true);
  assert.deepEqual(edits.updates, [
    { hint_id: 'hint_a', patch: { x: 0.3, y: 0.4 } },
    { hint_id: 'hint_b', patch: { rgb: [10, 20, 30], patch: 64, label: 'eyes' } },
  ]);
  assert.deepEqual(edits.disable_ids, []);
  assert.deepEqual(edits.delete_ids, []);
});

test('diff: disable maps to disable_ids; re-enable maps to explicit locked patch', () => {
  const off = {
    ...SYNCED,
    points: [{ ...SYNCED.points[0], enabled: false }, SYNCED.points[1]],
  };
  const editsOff = diffHintEdits(SYNCED, off);
  assert.deepEqual(editsOff.disable_ids, ['hint_a']);
  assert.deepEqual(editsOff.updates, [], 'disable never doubles as an update patch');

  const editsBack = diffHintEdits(off, SYNCED);
  assert.deepEqual(editsBack.disable_ids, []);
  assert.deepEqual(editsBack.updates, [
    { hint_id: 'hint_a', patch: { enabled: true, locked: true } },
  ]);
});

test('diff: local additions emit canonical payloads without UI-only keys', () => {
  const next = {
    ...SYNCED,
    points: [...SYNCED.points, {
      hint_id: '', _localKey: 'local_1', x: 0.9, y: 0.1, rgb: [1, 2, 3],
      patch: 32, label: null, source: 'user_added', enabled: true, locked: true,
    }],
  };
  const edits = diffHintEdits(SYNCED, next);
  assert.equal(edits.additions.length, 1);
  assert.equal(edits.additions[0].hint_id, '');
  assert.equal('_localKey' in edits.additions[0], false);
  assert.deepEqual(edits.additions[0].rgb, [1, 2, 3]);
});

test('diff: server dot deletion deletes; unsynced local dot deletion is a no-op', () => {
  const withoutServer = { ...SYNCED, points: [SYNCED.points[1]] };
  const edits = diffHintEdits(SYNCED, withoutServer);
  assert.deepEqual(edits.delete_ids, ['hint_a']);

  const withLocal = {
    points: [...SYNCED.points, { hint_id: '', _localKey: 'local_9', x: 0, y: 0, rgb: [0, 0, 0], source: 'user_added' }],
  };
  // local_9 removed while both server dots stay: nothing to delete server-side.
  const noServerTouch = diffHintEdits(withLocal, SYNCED);
  assert.deepEqual(noServerTouch.delete_ids, [], 'never-synced dot has no server identity');
  assert.equal(noServerTouch.changed, false);
});

test('diff: disable plus move on the same dot splits correctly', () => {
  const next = {
    ...SYNCED,
    points: [{ ...SYNCED.points[0], x: 0.7, enabled: false }, SYNCED.points[1]],
  };
  const edits = diffHintEdits(SYNCED, next);
  assert.deepEqual(edits.disable_ids, ['hint_a']);
  assert.deepEqual(edits.updates, [{ hint_id: 'hint_a', patch: { x: 0.7, y: 0.2 } }],
    'moves always carry both coordinates');
});

test('edit payload: exact body keys; analysis_id omitted when unknown', () => {
  const edits = diffHintEdits(SYNCED, { ...SYNCED, points: [SYNCED.points[1]] });
  const body = buildEditPayload({ hintSet: SYNCED, edits, analysisId: 'an_3' });
  assert.deepEqual(Object.keys(body).sort(), [
    'additions', 'analysis_id', 'delete_ids', 'disable_ids', 'hint_set', 'updates',
  ]);
  assert.equal(body.hint_set.points.length, 2, 'pre-edit state sent for server-side diff apply');
  assert.equal(JSON.stringify(body).indexOf('_localKey'), -1);

  const anon = buildEditPayload({ hintSet: SYNCED, edits: { updates: [], additions: [], disable_ids: [], delete_ids: [] } });
  assert.equal('analysis_id' in anon, false);
});

test('adopt: server ids adopted positionally; localKeys survive; keyMap folds into live state', () => {
  const sent = {
    ...SYNCED,
    points: [...SYNCED.points, {
      hint_id: '', _localKey: 'local_1', x: 0.9, y: 0.1, rgb: [1, 2, 3], patch: 32,
      label: null, source: 'user_added', enabled: true, locked: true,
    }],
  };
  const serverHints = {
    page_w: 800, page_h: 600, source: 'mixed', revision: 2, bank_scope: 's1',
    points: [
      { hint_id: 'hint_a', x: 0.1, y: 0.2, rgb: [255, 0, 0], patch: 32, label: 'hair', source: 'auto', enabled: true },
      { hint_id: 'hint_b', x: 0.5, y: 0.5, rgb: [0, 255, 0], patch: 32, label: 'skin', source: 'auto', enabled: true },
      { hint_id: 'hint_c9', x: 0.9, y: 0.1, rgb: [1, 2, 3], patch: 32, label: null, source: 'user_added', enabled: true, locked: true },
    ],
  };
  const { merged, keyMap } = adoptServerHints(sent, serverHints);
  assert.deepEqual([...keyMap.entries()], [['local_1', 'hint_c9']]);
  assert.equal(merged.points[2].hint_id, 'hint_c9');
  assert.equal(merged.points[2]._localKey, 'local_1', 'selection keys survive adoption');
  assert.equal(merged.points[0]._localKey, undefined, 'server-id dots need no local alias');

  // Live state edited during the round trip gains the id without losing edits.
  const live = {
    ...sent,
    points: [...sent.points, {
      hint_id: '', _localKey: 'local_2', x: 0.2, y: 0.9, rgb: [9, 9, 9], patch: 32,
      label: null, source: 'user_added', enabled: true, locked: true,
    }],
  };
  const adopted = applyKeyMap(live, keyMap);
  assert.equal(adopted.points[2].hint_id, 'hint_c9');
  assert.equal(adopted.points[3].hint_id, '', 'unmapped dots untouched');
  assert.equal(adopted.points[2].x, 0.9);
});

test('routed adoption disambiguates duplicate bases one-to-one by source and lock state', () => {
  const sent = {
    page_w: 800, page_h: 600, source: 'mixed', revision: 1, bank_scope: '',
    points: [
      {
        hint_id: '', _localKey: 'local-edit', x: 0.4, y: 0.5, rgb: [20, 30, 40], patch: 32,
        label: 'hair', source: 'user_edited', locked: true, enabled: true,
      },
      {
        hint_id: '', _localKey: 'local-add', x: 0.4, y: 0.5, rgb: [20, 30, 40], patch: 32,
        label: 'hair', source: 'user_added', locked: true, enabled: true,
      },
    ],
  };
  const server = {
    page_w: 800, page_h: 600, source: 'mixed', revision: 2, bank_scope: '',
    points: [
      { ...sent.points[1], hint_id: 'routed-add', _localKey: undefined },
      { ...sent.points[0], hint_id: 'routed-edit', _localKey: undefined },
    ],
  };

  const { merged, keyMap } = adoptRoutedHints(sent, server);
  assert.deepEqual(merged.points.map((dot) => dot._localKey), ['local-add', 'local-edit']);
  assert.deepEqual([...keyMap.entries()], [
    ['local-add', 'routed-add'],
    ['local-edit', 'routed-edit'],
  ]);
  assert.equal(new Set(merged.points.map((dot) => dot._localKey)).size, 2);
  assert.deepEqual(merged.points.map((dot) => [dot.source, dot.locked]), [
    ['user_added', true],
    ['user_edited', true],
  ]);
});
