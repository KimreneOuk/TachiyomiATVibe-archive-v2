import test from 'node:test';
import assert from 'node:assert/strict';

import { pointerToNormalized, displayRadius, dotToDisplay, hitTestDot } from '../src/components/cast/hint_overlay_math.js';
import { resolveCastGuidance, groupBoxesByCharacter } from '../src/components/studio/cast_guidance.js';

test('groupBoxesByCharacter keeps named characters apart and folds the rest into Other', () => {
  const boxes = [
    { id: 1, bbox: [0, 0, 10, 10], character_id: 'b', name: 'Mina', group_id: 'cast:b' },
    { id: 2, bbox: [0, 0, 10, 10], character_id: null, name: null, group_id: 1 },
    { id: 3, bbox: [0, 0, 10, 10], character_id: 'a', name: 'Aki', group_id: 'cast:a' },
    { id: 4, bbox: [0, 0, 10, 10], character_id: 'b', name: 'Mina', group_id: 'cast:b' },
    { id: 5, bbox: [0, 0, 10, 10], character_id: 'x', name: null, group_id: 'cast:x' },
    { id: 6, bbox: [0, 0, 10, 10], character_id: null, name: null, group_id: 2 },
  ];
  const groups = groupBoxesByCharacter(boxes);
  assert.deepEqual(groups.map((group) => [group.id, group.name, group.boxes.map((box) => box.id)]), [
    ['b', 'Mina', [1, 4]], ['a', 'Aki', [3]], ['x', 'Unknown character', [5]], [null, 'Other', [2, 6]],
  ]);
  assert.equal(new Set(groups.map((group) => group.color)).size, 4);
  assert.deepEqual(groupBoxesByCharacter([]), []);
});

test('cast prompt uses corrected boxes and skips conflicting locations', () => {
  const analysis = { width: 300, height: 200, detections: [
    { id: 1, bbox: [0, 60, 20, 20], character_id: 'a' },
    { id: 2, bbox: [30, 60, 20, 20], character_id: 'b' },
    { id: 3, bbox: [100, 0, 10, 10], character_id: 'a' },
  ] };
  const characters = [
    { id: 'a', swatches: [{ label: 'hair', description: 'blue' }] },
    { id: 'b', swatches: [{ label: 'hair', description: 'orange' }] },
  ];
  const edits = {
    '100,0,10,10': { excluded: true },
    'M-1': { id: 'M-1', manual: true, bbox: [250, 60, 20, 20], character_id: 'b' },
  };
  const guidance = resolveCastGuidance(analysis, characters, edits);
  assert.deepEqual(guidance.boxes, [{ character_id: 'b', bbox: [250, 60, 20, 20] }]);
  assert.match(guidance.text, /middle right.*orange hair/);
  assert.doesNotMatch(guidance.text, /blue/);
});

const RECT = { left: 100, top: 50, width: 400, height: 200 };

test('overlay: pointerToNormalized maps client coords and clamps to the page', () => {
  assert.deepEqual(pointerToNormalized(300, 150, RECT), { x: 0.5, y: 0.5 });
  assert.deepEqual(pointerToNormalized(100, 50, RECT), { x: 0, y: 0 });
  assert.deepEqual(pointerToNormalized(500, 250, RECT), { x: 1, y: 1 });
  assert.deepEqual(pointerToNormalized(-50, -50, RECT), { x: 0, y: 0 });
  assert.deepEqual(pointerToNormalized(700, 900, RECT), { x: 1, y: 1 });
  assert.deepEqual(pointerToNormalized(10, 10, null), { x: 0, y: 0 });
  assert.deepEqual(pointerToNormalized(10, 10, { left: 0, top: 0, width: 0, height: 0 }), { x: 0, y: 0 });
});

test('overlay: displayRadius keeps backend max(5, patch/4) proportion via page scale', () => {
  // rect width 400 at page 800 -> 0.5 scale: patch 32 -> (32/4)*0.5 = 4, clamped to floor 4
  assert.equal(displayRadius({ patch: 32 }, RECT, 800), 4);
  // patch 64 at same scale -> 8
  assert.equal(displayRadius({ patch: 64 }, RECT, 800), 8);
  // no page info -> unscaled backend proportion
  assert.equal(displayRadius({ patch: 32 }, RECT, 0), 8);
  assert.equal(displayRadius({ patch: 32 }, RECT, undefined), 8);
  // degenerate patch
  assert.equal(displayRadius({ patch: 0 }, RECT, 800), 0);
});

test('overlay: dotToDisplay positions in rect space and keys by hint_id or _localKey', () => {
  const pos = dotToDisplay({ hint_id: 'hint_x', x: 0.25, y: 0.5, patch: 32 }, RECT, 800);
  assert.deepEqual({ cx: pos.cx, cy: pos.cy }, { cx: 100, cy: 100 });
  assert.equal(pos.key, 'hint_x');
  const local = dotToDisplay({ hint_id: '', _localKey: 'local_1', x: 1, y: 1, patch: 8 }, RECT, 800);
  assert.equal(local.key, 'local_1');
  assert.equal(dotToDisplay({ x: 0.5, y: 0.5 }, null, 800), null);
  assert.equal(dotToDisplay({ x: 0.5, y: 0.5 }, { left: 0, top: 0, width: 0, height: 0 }, 800), null);
});

test('overlay: hitTestDot finds the nearest dot within tolerance', () => {
  const dots = [
    { hint_id: 'a', x: 0.25, y: 0.5, patch: 32 },
    { hint_id: 'b', x: 0.75, y: 0.5, patch: 32 },
  ];
  // Dot 'a' display center is (100, 100) in rect space.
  assert.equal(hitTestDot(100, 100, dots, RECT, 0), 'a');
  assert.equal(hitTestDot(300, 100, dots, RECT, 0), 'b');
  assert.equal(hitTestDot(100 + 11, 100, dots, RECT, 0, 12), 'a');
  assert.equal(hitTestDot(100 + 40, 100, dots, RECT, 0, 12), null);
  // Overlap: nearest wins.
  assert.equal(hitTestDot(100, 100, [
    { hint_id: 'near', x: 0.25, y: 0.5, patch: 16 },
    { hint_id: 'far', x: 0.26, y: 0.5, patch: 16 },
  ], RECT, 0), 'near');
  // Degenerate rect.
  assert.equal(hitTestDot(1, 1, dots, null, 0), null);
  assert.equal(hitTestDot(1, 1, [], RECT, 0), null);
});
