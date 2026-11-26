import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createCastEditorController, deferControllerDisposal,
} from '../src/components/studio/cast_editor_controller.js';
import { CAST_ENDPOINTS } from '../src/components/studio/cast_intake.js';

const makeHints = (points, revision = 1) => ({
  page_w: 800,
  page_h: 1200,
  source: 'mixed',
  revision,
  bank_scope: 'chapter',
  points,
});

const makeDot = (hintId, x, source = 'auto') => ({
  hint_id: hintId,
  x,
  y: 0.4,
  rgb: [230, 120, 80],
  patch: 32,
  label: 'hair',
  source,
  locked: source !== 'auto',
  enabled: true,
});

const makeAnalyzeResponse = (analysisId, hints, fingerprint) => ({
  analysis_id: analysisId,
  analysis: { detector: 'magiv2', page_w: 800, page_h: 1200, regions: [] },
  hints,
  hints_fingerprint: fingerprint,
  masks_resolved: true,
});

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function waitFor(predicate) {
  for (let attempt = 0; attempt < 20; attempt += 1) {
    if (predicate()) return;
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.fail('condition did not become true');
}

const resolveImage = async () => new Blob(['page'], { type: 'image/png' });

test('controller disposal tolerates StrictMode effect replay but runs on final cleanup', async () => {
  const lifecycleEpochRef = { current: 0 };
  let disposeCalls = 0;
  const controller = { dispose: () => { disposeCalls += 1; } };

  const replayCleanup = deferControllerDisposal(controller, lifecycleEpochRef);
  replayCleanup();
  const mountedCleanup = deferControllerDisposal(controller, lifecycleEpochRef);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(disposeCalls, 0, 'effect replay cleanup is cancelled by the committed setup');

  mountedCleanup();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(disposeCalls, 1, 'a true unmount disposes the controller');
});

test('page binding clears prior analysis and stale analyze responses cannot affect the new page', async () => {
  const firstResponse = deferred();
  const secondResponse = deferred();
  const thirdResponse = deferred();
  const staleEditResponse = deferred();
  let analyzeCalls = 0;
  let editCalls = 0;
  const controller = createCastEditorController({
    fetchJson: (url) => {
      if (url === CAST_ENDPOINTS.analyze) {
        analyzeCalls += 1;
        return [firstResponse, secondResponse, thirdResponse][analyzeCalls - 1].promise;
      }
      if (url === CAST_ENDPOINTS.hintsEdit) {
        editCalls += 1;
        return staleEditResponse.promise;
      }
      throw new Error(`unexpected endpoint: ${url}`);
    },
  });

  controller.setPage('page-a');
  const firstRun = controller.analyze({ resolveImage });
  await waitFor(() => analyzeCalls === 1);
  firstResponse.resolve(makeAnalyzeResponse('analysis-a', makeHints([makeDot('dot-a', 0.2)]), 'fp-a'));
  await firstRun;
  assert.equal(controller.getSnapshot().fingerprint, 'fp-a', JSON.stringify(controller.getSnapshot()));

  const pageAHints = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...pageAHints,
    points: pageAHints.points.map((dot) => ({ ...dot, x: 0.25 })),
  });
  await waitFor(() => editCalls === 1);
  controller.setPage('page-b');
  assert.equal(controller.getSnapshot().analysis, null);
  assert.equal(controller.getSnapshot().hintSet, null);
  assert.equal(controller.getSnapshot().fingerprint, null);
  assert.equal(controller.getSnapshot().masksResolved, false);
  assert.equal(controller.getSnapshot().selectedKey, null);
  assert.equal(controller.getSnapshot().analyzing, false);
  const staleEdit = new Error('old page analysis expired');
  staleEdit.status = 410;
  staleEditResponse.reject(staleEdit);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.getSnapshot().cacheExpired, false, 'late edit response cannot affect a different page');
  assert.equal(controller.getSnapshot().analysis, null);

  const staleRun = controller.analyze({ resolveImage });
  await waitFor(() => analyzeCalls === 2);
  controller.setPage('page-c');
  const currentRun = controller.analyze({ resolveImage });
  await waitFor(() => analyzeCalls === 3);

  secondResponse.resolve(makeAnalyzeResponse('analysis-b', makeHints([makeDot('dot-b', 0.3)]), 'fp-b'));
  await staleRun;
  assert.equal(controller.getSnapshot().analyzing, true, 'stale catch must not stop the current page spinner');
  assert.equal(controller.getSnapshot().analysis, null);

  thirdResponse.resolve(makeAnalyzeResponse('analysis-c', makeHints([makeDot('dot-c', 0.4)]), 'fp-c'));
  await currentRun;
  assert.equal(controller.getSnapshot().analysis.analysisId, 'analysis-c');
  assert.equal(controller.getSnapshot().fingerprint, 'fp-c');
  controller.dispose();
});

test('re-analysis routes local edits and preserves dot selection; stale edit 410 cannot expire the new analysis', async () => {
  const oldEditResponse = deferred();
  const routePayloads = [];
  let analyzeCalls = 0;
  let editCalls = 0;
  const manual = { ...makeDot('manual-a', 0.3, 'user_edited'), x: 0.3, character_id: 'char-1' };
  const controller = createCastEditorController({
    fetchJson: (url, options = {}) => {
      if (url === CAST_ENDPOINTS.analyze) {
        analyzeCalls += 1;
        return Promise.resolve(analyzeCalls === 1
          ? makeAnalyzeResponse('analysis-a', makeHints([makeDot('auto-a', 0.1), manual]), 'fp-a')
          : makeAnalyzeResponse('analysis-b', makeHints([makeDot('auto-b', 0.8)], 2), 'fp-b'));
      }
      if (url === CAST_ENDPOINTS.hintsEdit) {
        editCalls += 1;
        return oldEditResponse.promise;
      }
      if (url === CAST_ENDPOINTS.hintsRoute) {
        routePayloads.push(JSON.parse(options.body));
        return Promise.resolve({
          hints: makeHints([
            { ...manual, x: 0.35 },
            makeDot('auto-routed', 0.8),
          ], 3),
          hints_fingerprint: 'fp-routed',
          masks_resolved: true,
        });
      }
      throw new Error(`unexpected endpoint: ${url}`);
    },
  });

  controller.setPage('page-a');
  await controller.analyze({ resolveImage });
  controller.selectDot('manual-a');
  const localHints = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...localHints,
    points: localHints.points.map((dot) => dot.hint_id === 'manual-a' ? { ...dot, x: 0.35 } : dot),
  });
  await waitFor(() => editCalls === 1);

  await controller.analyze({
    resolveImage,
    bankScope: 'chapter',
    includeUncertain: true,
    fallbackPalette: { hair: [[10, 20, 30]] },
  });
  const snapshot = controller.getSnapshot();
  assert.equal(snapshot.analysis.analysisId, 'analysis-b');
  assert.equal(snapshot.hintSet.points.find((dot) => dot.hint_id === 'manual-a').x, 0.35);
  assert.equal(snapshot.selectedKey, 'manual-a');
  assert.equal(snapshot.fingerprint, 'fp-routed');
  assert.equal(snapshot.masksResolved, true);

  assert.equal(routePayloads.length, 1);
  assert.equal(routePayloads[0].analysis_id, 'analysis-b');
  assert.equal(routePayloads[0].include_uncertain, true);
  assert.deepEqual(routePayloads[0].fallback_palette, { hair: [[10, 20, 30]] });
  assert.equal(routePayloads[0].hint_set.points.find((dot) => dot.hint_id === 'manual-a').x, 0.35);

  const expired = new Error('old analysis expired');
  expired.status = 410;
  oldEditResponse.reject(expired);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.getSnapshot().cacheExpired, false);
  assert.equal(controller.getSnapshot().fingerprint, 'fp-routed');
  assert.equal(controller.getSnapshot().syncMsg, '');
  controller.dispose();
});

test('edit fingerprints stay unverified until the newest local edit revision syncs', async () => {
  const firstEdit = deferred();
  const secondEdit = deferred();
  let editCalls = 0;
  const controller = createCastEditorController({
    fetchJson: (url) => {
      if (url === CAST_ENDPOINTS.analyze) {
        return Promise.resolve(makeAnalyzeResponse(
          'analysis-a', makeHints([makeDot('dot-a', 0.2)]), 'fp-analysis',
        ));
      }
      if (url === CAST_ENDPOINTS.hintsEdit) {
        editCalls += 1;
        return [firstEdit, secondEdit][editCalls - 1].promise;
      }
      throw new Error(`unexpected endpoint: ${url}`);
    },
  });

  controller.setPage('page-a');
  await controller.analyze({ resolveImage });
  const initial = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...initial,
    points: initial.points.map((dot) => ({ ...dot, x: 0.25 })),
  });
  await waitFor(() => editCalls === 1);
  assert.equal(controller.getSnapshot().fingerprint, null);
  assert.equal(controller.getSnapshot().masksResolved, false);
  assert.equal(controller.getSnapshot().syncing, true);

  const latest = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...latest,
    points: latest.points.map((dot) => ({ ...dot, x: 0.35 })),
  });
  assert.equal(controller.getSnapshot().fingerprint, null);

  firstEdit.resolve({
    hints: makeHints([makeDot('dot-a', 0.25)], 2),
    hints_fingerprint: 'fp-first-edit',
    masks_resolved: true,
  });
  await waitFor(() => editCalls === 2);
  assert.equal(controller.getSnapshot().fingerprint, null,
    'an older response cannot verify a newer dirty local revision');
  assert.equal(controller.getSnapshot().syncing, true);

  secondEdit.resolve({
    hints: makeHints([makeDot('dot-a', 0.35)], 3),
    hints_fingerprint: 'fp-latest-edit',
    masks_resolved: true,
  });
  await waitFor(() => controller.getSnapshot().fingerprint === 'fp-latest-edit');
  assert.equal(controller.getSnapshot().masksResolved, true);
  assert.equal(controller.getSnapshot().syncing, false);
  controller.dispose();
});

test('failed edit sync preserves local edits without retaining a verified fingerprint', async () => {
  const editResponse = deferred();
  const error = new Error('edit list exceeds cap');
  error.status = 413;
  const controller = createCastEditorController({
    fetchJson: (url) => {
      if (url === CAST_ENDPOINTS.analyze) {
        return Promise.resolve(makeAnalyzeResponse(
          'analysis-a', makeHints([makeDot('dot-a', 0.2)]), 'fp-analysis',
        ));
      }
      if (url === CAST_ENDPOINTS.hintsEdit) return editResponse.promise;
      throw new Error(`unexpected endpoint: ${url}`);
    },
  });

  controller.setPage('page-a');
  await controller.analyze({ resolveImage });
  const initial = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...initial,
    points: initial.points.map((dot) => ({ ...dot, x: 0.3 })),
  });
  await waitFor(() => controller.getSnapshot().syncing);
  editResponse.reject(error);
  await waitFor(() => controller.getSnapshot().syncMsg === error.message);

  const snapshot = controller.getSnapshot();
  assert.equal(snapshot.hintSet.points[0].x, 0.3, 'local edit remains available to the user');
  assert.equal(snapshot.fingerprint, null);
  assert.equal(snapshot.masksResolved, false);
  assert.equal(snapshot.errorStatus, 0, 'edit errors are shown as sync details, not analyze errors');
  controller.dispose();
});

test('route failure retains prior analysis and local edits without a stale fingerprint', async () => {
  let analyzeCalls = 0;
  let editCalls = 0;
  const editResponse = deferred();
  const previousHints = makeHints([makeDot('manual-a', 0.3, 'user_edited')]);
  const routeError = new Error('routing unavailable');
  routeError.status = 503;
  const controller = createCastEditorController({
    fetchJson: (url) => {
      if (url === CAST_ENDPOINTS.analyze) {
        analyzeCalls += 1;
        return Promise.resolve(analyzeCalls === 1
          ? makeAnalyzeResponse('analysis-a', previousHints, 'fp-a')
          : makeAnalyzeResponse('analysis-b', makeHints([makeDot('auto-b', 0.8)]), 'fp-b'));
      }
      if (url === CAST_ENDPOINTS.hintsEdit) {
        editCalls += 1;
        return editResponse.promise;
      }
      if (url === CAST_ENDPOINTS.hintsRoute) return Promise.reject(routeError);
      throw new Error(`unexpected endpoint: ${url}`);
    },
  });

  controller.setPage('page-a');
  await controller.analyze({ resolveImage });
  const local = controller.getSnapshot().hintSet;
  controller.editHintSet({
    ...local,
    points: local.points.map((dot) => ({ ...dot, x: 0.45 })),
  });
  await waitFor(() => editCalls === 1);
  await controller.analyze({ resolveImage });
  const snapshot = controller.getSnapshot();
  assert.equal(snapshot.analysis.analysisId, 'analysis-a');
  assert.equal(snapshot.hintSet.points[0].x, 0.45, 'manual edits survive failed re-analysis');
  assert.equal(snapshot.fingerprint, null, 'a dirty local set stays explicitly unverified');
  assert.equal(snapshot.errorMsg, 'routing unavailable');
  assert.equal(snapshot.errorStatus, 503);

  editResponse.resolve({
    hints: previousHints, hints_fingerprint: 'fp-stale-edit', masks_resolved: true,
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.getSnapshot().hintSet.points[0].x, 0.45);
  assert.equal(controller.getSnapshot().fingerprint, null,
    'superseded edit response cannot verify edits after the routed analysis failed');
  controller.dispose();
});
