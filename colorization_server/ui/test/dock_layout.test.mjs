// Bottom dock accessibility contract: keyboard-operable resize with separator
// semantics, real tablist/tab semantics with visible focus, and keyboard-
// operable gallery result selection. Clamp logic is tested pure; markup
// contracts are asserted against source, matching the existing guard style.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { clampDockHeight, DOCK_MIN_HEIGHT, DOCK_MAX_HEIGHT, DOCK_HEIGHT_STEP } from '../src/components/studio/useDockLayout.js';

const dockSrc = readFileSync(new URL('../src/components/studio/BottomDock.jsx', import.meta.url), 'utf8');
const stripSrc = readFileSync(new URL('../src/components/studio/GalleryStrip.jsx', import.meta.url), 'utf8');

test('dock height: clamp honors bounds and passes in-range values through', () => {
  assert.equal(clampDockHeight(160), 160);
  assert.equal(clampDockHeight(0), DOCK_MIN_HEIGHT);
  assert.equal(clampDockHeight(-50), DOCK_MIN_HEIGHT);
  assert.equal(clampDockHeight(99999), DOCK_MAX_HEIGHT);
  assert.ok(DOCK_MIN_HEIGHT > 0 && DOCK_MAX_HEIGHT > DOCK_MIN_HEIGHT);
  assert.ok(DOCK_HEIGHT_STEP > 0);
});

test('dock resize separator: keyboard-operable with ARIA separator semantics', () => {
  assert.match(dockSrc, /role="separator"/, 'resize handle must be a separator');
  assert.match(dockSrc, /aria-orientation="horizontal"/);
  assert.match(dockSrc, /tabIndex=\{0\}/, 'separator must be focusable for keyboard resize');
  assert.match(dockSrc, /aria-valuenow=\{height\}/, 'separator must report the current value');
  assert.match(dockSrc, /aria-valuemin=\{DOCK_MIN_HEIGHT\}/);
  assert.match(dockSrc, /aria-valuemax=\{DOCK_MAX_HEIGHT\}/);
  assert.match(dockSrc, /onKeyDown=\{onSeparatorKeyDown\}/);
  for (const key of ['ArrowUp', 'ArrowDown', 'Home', 'End']) {
    assert.ok(dockSrc.includes(`'${key}'`), `separator must handle ${key}`);
  }
  // Keyboard resizes must respect the same clamp as mouse drags.
  assert.match(dockSrc, /clampDockHeight\(height \+ delta\)/);
  assert.match(dockSrc, /clampDockHeight\(startHeight \+ \(startY - ev\.clientY\)\)/);
});

test('dock tabs: real tablist/tab semantics with roving tabindex and panels', () => {
  assert.match(dockSrc, /role="tablist"/);
  assert.match(dockSrc, /role="tab"/);
  assert.match(dockSrc, /aria-selected=\{tab\.id === active\?\.id\}/);
  assert.match(dockSrc, /aria-controls=\{`dock-panel-\$\{tab\.id\}`\}/);
  assert.match(dockSrc, /role="tabpanel"/);
  assert.match(dockSrc, /tabIndex=\{tab\.id === active\?\.id \? 0 : -1\}/, 'unselected tabs must be skipped in the tab order');
  assert.match(dockSrc, /'ArrowRight'/, 'tabs must support arrow-key movement');
  assert.match(dockSrc, /'ArrowLeft'/);
});

test('dock controls: icon-only chevrons carry aria-labels, busy dot is announced', () => {
  assert.match(dockSrc, /aria-label="Expand dock"/);
  assert.match(dockSrc, /aria-label="Collapse dock"/);
  assert.match(dockSrc, /aria-label="Resize dock height"/);
  const srOnlyCount = (dockSrc.match(/className="sr-only"/g) || []).length;
  assert.ok(srOnlyCount >= 2, 'busy dot must have a visually-hidden text twin in both bars');
});

test('dock: visible focus rings on interactive controls', () => {
  const ringCount = (dockSrc.match(/focus-visible:ring-2/g) || []).length;
  assert.ok(ringCount >= 5, `expected focus-visible rings on all dock controls, found ${ringCount}`);
});

test('gallery selection: a real button (keyboard operable), not a bare div onClick', () => {
  assert.ok(!/div[^>]*onClick=\{\(\) => onSelectGalleryItem/.test(stripSrc), 'selection must not live on a div');
  assert.match(stripSrc, /onClick=\{\(\) => onSelectGalleryItem\(item\)\}/);
  const selectionBlock = stripSrc.slice(stripSrc.indexOf('onSelectGalleryItem(item)') - 400, stripSrc.indexOf('onSelectGalleryItem(item)') + 200);
  assert.match(selectionBlock, /<button/, 'selection control must be a button');
  assert.match(stripSrc, /aria-label=\{`Select /, 'thumbnail button needs an accessible name');
  assert.match(stripSrc, /aria-current=\{isSelected \? 'true' : undefined\}/, 'selection state must be announced');
});

test('gallery actions: icon-only buttons carry aria-labels and visible focus', () => {
  assert.match(stripSrc, /aria-label=\{t\?\.useAsRef \|\| 'Use as Color Reference'\}/);
  assert.match(stripSrc, /aria-label=\{t\?\.compareWith \|\| 'Compare with selected result'\}/);
  const ringCount = (stripSrc.match(/focus-visible:ring-2/g) || []).length;
  assert.ok(ringCount >= 3, `expected focus-visible rings on all gallery actions, found ${ringCount}`);
});
