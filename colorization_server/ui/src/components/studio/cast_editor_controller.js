/**
 * Cast editor orchestration: page binding, analyze (with backend-side hint
 * routing for re-analysis), queued edit syncs and race guards, as one
 * framework-free store. React renders its snapshot; all decisions live here
 * so the async behavior is testable without a DOM.
 */
import {
  CAST_ENDPOINTS, adoptRoutedHints, adoptServerHints, applyKeyMap,
  buildAnalyzeForm, buildEditPayload, buildRoutePayload, diffHintEdits,
  normalizeAnalyzeResponse, normalizeRoutedResponse,
} from './cast_intake.js';
import { dotKey, normalizeHintSet } from '../cast/hint_contracts.js';

const IDLE = {
  analysis: null,
  hintSet: null,
  analyzing: false,
  syncing: false,
  errorMsg: '',
  errorStatus: 0,
  cacheExpired: false,
  fingerprint: null,
  masksResolved: false,
  syncMsg: '',
  selectedKey: null,
};

function fingerprintOf(body) {
  return body && typeof body.hints_fingerprint === 'string' && body.hints_fingerprint
    ? body.hints_fingerprint
    : null;
}

function sameHintEditState(left, right) {
  return !diffHintEdits(left, right).changed && !diffHintEdits(right, left).changed;
}

/**
 * Create the editor store. fetchJson mirrors requestCastJson: resolves the
 * parsed body or throws an Error with .status set.
 */
export function createCastEditorController({ fetchJson }) {
  let listeners = new Set();
  let state = { ...IDLE };

  // Page identity and sync generation tokens: responses apply only while
  // both still match what the request captured, so late answers from a
  // previous page or a superseded analysis can never touch live state.
  let pageEpoch = 0;
  let syncEpoch = 0;
  let boundPage = null;
  let analysisIdRef = '';
  let hintSetRef = null;
  let lastSyncedRef = null;
  let lastVerifiedStateRef = null;
  let lastVerifiedFingerprint = null;
  let lastVerifiedMasksResolved = false;
  let editRevision = 0;
  let cacheExpiredRef = false;
  let queue = Promise.resolve();
  let disposed = false;

  const emit = () => { listeners.forEach((l) => l(state)); };

  const setState = (patch) => {
    state = { ...state, ...patch };
    emit();
  };

  const ensureCurrent = (gen) => {
    if (disposed || gen !== pageEpoch) throw new Error('stale page generation');
  };

  const selectionAfter = (keyMap) => {
    const current = state.selectedKey;
    if (!current || !hintSetRef) return null;
    const mapped = keyMap && keyMap.has(current) ? keyMap.get(current) : current;
    const exists = normalizeHintSet(hintSetRef).points.some((d) => dotKey(d) === mapped);
    return exists ? mapped : null;
  };

  const scheduleEditSync = () => {
    const gen = pageEpoch;
    const genSync = syncEpoch;
    queue = queue.then(async () => {
      if (disposed || gen !== pageEpoch || genSync !== syncEpoch) return;
      if (cacheExpiredRef) return;
      const edits = diffHintEdits(lastSyncedRef, hintSetRef);
      if (!edits.changed) {
        const matchesVerified = lastVerifiedStateRef
          && sameHintEditState(lastVerifiedStateRef, hintSetRef);
        setState({
          syncing: false,
          ...(matchesVerified ? {
            fingerprint: lastVerifiedFingerprint,
            masksResolved: lastVerifiedMasksResolved,
          } : {}),
        });
        return;
      }
      const sentRevision = editRevision;
      setState({ syncing: true });
      try {
        const body = await fetchJson(CAST_ENDPOINTS.hintsEdit, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildEditPayload({
            hintSet: lastSyncedRef, edits, analysisId: analysisIdRef,
          })),
        });
        if (disposed || gen !== pageEpoch || genSync !== syncEpoch) return;
        let keyMap = new Map();
        if (body && body.hints) {
          const adopted = adoptServerHints(lastSyncedRef, body.hints);
          lastSyncedRef = adopted.merged;
          hintSetRef = applyKeyMap(hintSetRef, adopted.keyMap);
          keyMap = adopted.keyMap;
        }
        const pendingEdits = diffHintEdits(lastSyncedRef, hintSetRef).changed;
        const responseMatchesState = Boolean(body && body.hints)
          && !pendingEdits
          && (sentRevision === editRevision || sameHintEditState(lastSyncedRef, hintSetRef));
        const fingerprint = responseMatchesState ? fingerprintOf(body) : null;
        const masksResolved = responseMatchesState && Boolean(body && body.masks_resolved === true);
        if (responseMatchesState) {
          lastVerifiedStateRef = lastSyncedRef;
          lastVerifiedFingerprint = fingerprint;
          lastVerifiedMasksResolved = masksResolved;
        }
        setState({
          syncing: pendingEdits,
          hintSet: hintSetRef,
          fingerprint,
          masksResolved,
          syncMsg: '',
          selectedKey: selectionAfter(keyMap),
        });
      } catch (err) {
        if (disposed || gen !== pageEpoch || genSync !== syncEpoch) return;
        if (err && err.status === 410) cacheExpiredRef = true;
        // Edits stay local; a stale fingerprint must not imply verification.
        setState({
          syncing: false,
          cacheExpired: cacheExpiredRef,
          fingerprint: null,
          masksResolved: false,
          syncMsg: err && err.message ? err.message : 'edit sync failed',
        });
      }
    });
  };

  const analyze = async ({ resolveImage, bankScope = '', includeUncertain = false, fallbackPalette = null }) => {
    if (state.analyzing || disposed || typeof resolveImage !== 'function') return;
    const gen = pageEpoch;
    // Pending edit syncs are superseded: the routed full set below carries
    // every local edit to the fresh analysis.
    syncEpoch += 1;
    setState({ analyzing: true, syncing: false, errorMsg: '', errorStatus: 0, syncMsg: '' });
    try {
      const image = await resolveImage();
      ensureCurrent(gen);
      const body = await fetchJson(CAST_ENDPOINTS.analyze, {
        method: 'POST',
        body: buildAnalyzeForm({ image, bankScope, includeUncertain, fallbackPalette }),
      });
      ensureCurrent(gen);
      const data = normalizeAnalyzeResponse(body);
      if (!data.hintSet) throw new Error('Cast analyze returned no hint set');

      // Same-page re-analysis with existing authoring: route the full local
      // set onto the fresh analysis first — the backend is the merge
      // authority, so locked/manual edits and their ids survive adoption.
      let adoptedSet = data.hintSet;
      let adoptedFingerprint = data.fingerprint;
      let adoptedMasks = data.masksResolved;
      let keyMap = new Map();
      if (normalizeHintSet(hintSetRef || {}).points.length > 0) {
        const routedBody = await fetchJson(CAST_ENDPOINTS.hintsRoute, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildRoutePayload({
            hintSet: hintSetRef, analysisId: data.analysisId, bankScope,
            includeUncertain, fallbackPalette,
          })),
        });
        ensureCurrent(gen);
        const routed = normalizeRoutedResponse(routedBody);
        if (!routed.hintSet) throw new Error('Cast hints/route returned no hint set');
        const adopted = adoptRoutedHints(hintSetRef, routed.hintSet);
        adoptedSet = adopted.merged;
        adoptedFingerprint = routed.fingerprint;
        adoptedMasks = routed.masksResolved;
        keyMap = adopted.keyMap;
      }

      // Adoption point — pending edit syncs stay cancelled (syncEpoch above).
      analysisIdRef = data.analysisId;
      cacheExpiredRef = false;
      hintSetRef = adoptedSet;
      lastSyncedRef = adoptedSet;
      editRevision = 0;
      lastVerifiedStateRef = adoptedSet;
      lastVerifiedFingerprint = adoptedFingerprint;
      lastVerifiedMasksResolved = adoptedMasks;
      setState({
        analyzing: false,
        analysis: {
          analysisId: data.analysisId, analysis: data.analysis, provenance: data.provenance,
        },
        hintSet: adoptedSet,
        fingerprint: adoptedFingerprint,
        masksResolved: adoptedMasks,
        cacheExpired: false,
        syncMsg: '',
        selectedKey: selectionAfter(keyMap),
      });
    } catch (err) {
      // Analyze or route failure keeps the previous analysis, hints and
      // fingerprint untouched — nothing is lost, the error is shown verbatim.
      if (disposed || gen !== pageEpoch) return;
      setState({
          analyzing: false,
          errorMsg: err && err.message ? err.message : String(err),
          // 413 caps are downsizable/refusable, not retryable — the UI
          // renders a different hint for them.
          errorStatus: err && typeof err.status === 'number' ? err.status : 0,
      });
    }
  };

  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    getSnapshot() {
      return state;
    },
    /** Re-bind to a page identity: clears analysis state and orphans every
     * in-flight response from the previous page. */
    setPage(pageUrl) {
      const next = pageUrl || null;
      if (disposed || boundPage === next) return;
      boundPage = next;
      pageEpoch += 1;
      syncEpoch += 1;
      analysisIdRef = '';
      cacheExpiredRef = false;
      hintSetRef = null;
      lastSyncedRef = null;
      lastVerifiedStateRef = null;
      lastVerifiedFingerprint = null;
      lastVerifiedMasksResolved = false;
      editRevision = 0;
      setState({ ...IDLE });
    },
    analyze,
    editHintSet(next) {
      if (disposed) return;
      const changed = !sameHintEditState(hintSetRef, next);
      hintSetRef = next;
      if (changed) {
        editRevision += 1;
        setState({
          hintSet: next,
          fingerprint: null,
          masksResolved: false,
          syncing: !cacheExpiredRef && Boolean(analysisIdRef),
          syncMsg: '',
        });
      } else {
        setState({ hintSet: next });
      }
      scheduleEditSync();
    },
    selectDot(key) {
      if (disposed || state.selectedKey === key) return;
      setState({ selectedKey: key || null });
    },
    /** Drop every in-flight response: nothing may apply after unmount. */
    dispose() {
      disposed = true;
      pageEpoch += 1;
      syncEpoch += 1;
      listeners.clear();
    },
  };
}

/** Dispose after the final committed effect cleanup, while tolerating StrictMode replay. */
export function deferControllerDisposal(controller, lifecycleEpochRef) {
  const lifecycleEpoch = ++lifecycleEpochRef.current;
  return () => {
    queueMicrotask(() => {
      if (lifecycleEpochRef.current === lifecycleEpoch) controller.dispose();
    });
  };
}
