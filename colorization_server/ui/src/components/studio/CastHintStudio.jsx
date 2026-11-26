import React, { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Users, ChevronDown, ChevronRight, ScanLine, AlertTriangle, Loader2 } from 'lucide-react';
import CastStylePanel from '../cast/CastStylePanel.jsx';
import HintDotsEditor from '../cast/HintDotsEditor.jsx';
import { CAST_ENDPOINTS, normalizeCastCapabilities, requestCastJson } from './cast_intake.js';
import { createCastEditorController, deferControllerDisposal } from './cast_editor_controller.js';

const DEFAULT_LABELS = {
  title: 'Cast & Style',
  badge: 'v3 AUTHORING · EXPERIMENTAL',
  v3Notice: 'Authoring only: pipeline_v3 generation is not implemented in this build. '
    + 'Hint dots are validated by the cast API but never applied to any generation run.',
  checking: 'Checking cast runtime…',
  analyze: 'Analyze Page',
  analyzing: 'Detecting…',
  analyzingPartial: 'Analyzing…',
  oversized: 'Cast API request exceeds limits — reduce the page size, hint count, or request details.',
  retryable: 'Analyze can be re-run to retry.',
  noPage: 'Select a page in Assets to analyze.',
  noAnalysis: 'No analysis yet — run Analyze on the current page.',
  cacheExpired: 'Server analysis cache expired (masks no longer resolvable). '
    + 'Local edits stay visible here; re-analyzing routes a fresh hint set from a new analysis.',
  unverified: 'Fingerprint unverified — server could not resolve masks for this edit state',
  detectorOff: 'Automatic character detection unavailable',
};

/**
 * Studio card hosting the v3 cast authoring surface. Async behavior (page
 * binding, analyze + routed re-analysis, edit syncs, race guards) lives in
 * createCastEditorController; this component renders its snapshot and keeps
 * only the one-shot capabilities/bank checks. It reports what the endpoints
 * actually returned — generation is declared unavailable up front, and a
 * missing detector never claims character detection.
 */
export default function CastHintStudio({
  pageUrl = null,
  resolvePageBlob = null,
  bankScope = '',
  isGenerating = false,
  t = {},
}) {
  const L = { ...DEFAULT_LABELS, ...t };
  const controllerRef = useRef(null);
  if (controllerRef.current === null) {
    controllerRef.current = createCastEditorController({ fetchJson: requestCastJson });
  }
  const controller = controllerRef.current;
  const editor = useSyncExternalStore(controller.subscribe, controller.getSnapshot);

  const lifecycleEpochRef = useRef(0);
  useEffect(() => deferControllerDisposal(controller, lifecycleEpochRef), [controller]);
  useLayoutEffect(() => { controller.setPage(pageUrl); }, [controller, pageUrl]);

  const [open, setOpen] = useState(false);
  const [phase, setPhase] = useState('idle'); // idle | checking | ready | unreachable
  const [unreachableMsg, setUnreachableMsg] = useState('');
  const [capabilities, setCapabilities] = useState(null);
  const [bank, setBank] = useState(null);
  const [bankError, setBankError] = useState('');
  // Cast-scope style selection (not page-bound, no async) stays local.
  const [selectedCharacterId, setSelectedCharacterId] = useState(null);
  const [activeSwatch, setActiveSwatch] = useState(null);

  useEffect(() => {
    let alive = true;
    setPhase('checking');
    requestCastJson(CAST_ENDPOINTS.capabilities)
      .then((payload) => {
        if (!alive) return;
        const report = normalizeCastCapabilities(payload);
        setCapabilities(report.reachable ? payload : null);
        setPhase(report.reachable ? 'ready' : 'unreachable');
        if (!report.reachable) {
          setUnreachableMsg(report.unavailable[0] ? report.unavailable[0].reason : 'cast runtime unavailable');
        }
      })
      .catch((err) => {
        if (!alive) return;
        setPhase('unreachable');
        setUnreachableMsg(err.message || 'cast runtime unavailable');
      });
    return () => { alive = false; };
  }, []);

  useLayoutEffect(() => {
    let alive = true;
    setBank(null);
    setBankError('');
    setSelectedCharacterId(null);
    setActiveSwatch(null);
    if (phase !== 'ready' || !bankScope) return () => { alive = false; };
    requestCastJson(`${CAST_ENDPOINTS.bank}?scope=${encodeURIComponent(bankScope)}`)
      .then((body) => {
        if (alive) setBank(body && body.bank ? body.bank : null);
      })
      .catch((err) => {
        if (!alive) return;
        setBank(null);
        setBankError(err.message);
      });
    return () => { alive = false; };
  }, [phase, bankScope]);

  const detector = capabilities && typeof capabilities.detector === 'object' ? capabilities.detector : null;
  const detectorUnavailable = detector ? detector.available === false : false;
  const detectorReason = detectorUnavailable && detector.unavailable_reason
    ? String(detector.unavailable_reason) : '';
  // Partial analysis is supported without a detector: segmentation, region
  // classification and manual hints still flow; character_card hints do not.
  const analyzingLabel = detectorUnavailable ? L.analyzingPartial : L.analyzing;
  const pageReady = Boolean(pageUrl && resolvePageBlob);

  return (
    <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2" data-testid="cast-studio-card">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between text-left cursor-pointer"
        data-testid="cast-studio-toggle"
      >
        <span className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
          <Users size={12} className="text-[var(--accent)]" />
          <span>{L.title}</span>
        </span>
        <span className="flex items-center gap-1.5">
          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded font-bold bg-sky-500/15 text-sky-400">
            {L.badge}
          </span>
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </span>
      </button>

      {open && (
        <div className="space-y-2.5 pt-1 animate-fade-in" data-testid="cast-studio-body">
          <div className="p-2 rounded-xl bg-amber-500/10 border border-amber-500/20 text-[10px] text-amber-500 leading-snug" data-testid="cast-v3-notice">
            {L.v3Notice}
          </div>

          {phase === 'checking' && (
            <p className="flex items-center gap-1.5 text-xs text-[var(--text-dim)]" data-testid="cast-checking">
              <Loader2 size={12} className="animate-spin" /> {L.checking}
            </p>
          )}

          {phase === 'unreachable' && (
            <div className="p-2 rounded-xl bg-neutral-800/60 border border-neutral-700 text-[10px] text-neutral-400 leading-snug" data-testid="cast-unreachable">
              <span className="font-bold text-neutral-300">Cast backend not reachable. </span>
              {unreachableMsg}
            </div>
          )}

          {phase === 'ready' && (
            <>
              {detectorUnavailable && (
                <p className="p-2 rounded-xl bg-neutral-800/60 border border-neutral-700 text-[10px] text-neutral-400 leading-snug" data-testid="cast-detector-unavailable">
                  <span className="font-bold text-neutral-300">{L.detectorOff}. </span>
                  {detectorReason}
                </p>
              )}

              <CastStylePanel
                bank={bank}
                pageAnalysis={editor.analysis ? editor.analysis.analysis : null}
                capabilities={capabilities}
                selectedCharacterId={selectedCharacterId}
                onSelectCharacter={setSelectedCharacterId}
                selectedSwatchId={activeSwatch ? activeSwatch.swatch.swatch_id : null}
                onSelectSwatch={({ characterId, swatch }) => {
                  setActiveSwatch({ characterId, swatch });
                  setSelectedCharacterId(characterId);
                }}
              />
              {bankError && (
                <p className="text-[10px] text-rose-400" data-testid="cast-bank-error">{bankError}</p>
              )}

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => controller.analyze({ resolveImage: resolvePageBlob, bankScope })}
                  disabled={!pageReady || editor.analyzing || isGenerating}
                  className="flex-1 py-2 rounded-xl border border-[var(--accent)]/50 bg-[var(--accent-glow)] text-[var(--accent)] text-xs font-bold flex items-center justify-center gap-1.5 cursor-pointer transition-all disabled:opacity-40 disabled:cursor-not-allowed"
                  data-testid="cast-analyze-btn"
                >
                  {editor.analyzing ? <Loader2 size={13} className="animate-spin" /> : <ScanLine size={13} />}
                  <span>{editor.analyzing ? analyzingLabel : L.analyze}</span>
                </button>
              </div>
              {!pageReady && (
                <p className="text-[10px] text-[var(--text-dim)]" data-testid="cast-no-page">{L.noPage}</p>
              )}
              {editor.errorMsg && (
                <div className="p-2 rounded-xl bg-rose-500/10 border border-rose-500/20 text-[10px] text-rose-400 leading-snug" data-testid="cast-error">
                  <p>{editor.errorMsg}</p>
                  <p className="mt-0.5 text-neutral-400" data-testid={editor.errorStatus === 413 ? 'cast-error-oversized' : 'cast-error-retry'}>
                    {editor.errorStatus === 413 ? L.oversized : L.retryable}
                  </p>
                </div>
              )}
              {editor.cacheExpired && (
                <p className="p-2 rounded-xl bg-amber-500/10 border border-amber-500/20 text-[10px] text-amber-500 leading-snug" data-testid="cast-cache-expired">
                  {L.cacheExpired}
                </p>
              )}

              <HintDotsEditor
                imageUrl={pageUrl}
                hintSet={editor.hintSet}
                unavailableReason={editor.analyzing ? analyzingLabel : L.noAnalysis}
                onHintSetChange={controller.editHintSet}
                activeColor={activeSwatch ? activeSwatch.swatch.rgb : undefined}
                activeLabel={activeSwatch ? activeSwatch.swatch.label : undefined}
                activeCharacterId={activeSwatch ? activeSwatch.characterId : undefined}
                selectedKey={editor.selectedKey}
                onSelectDot={controller.selectDot}
                readOnly={editor.analyzing}
              />

              <div className="flex flex-wrap items-center gap-1.5 text-[9px] font-mono text-[var(--text-dim)]">
                {editor.syncing && (
                  <span className="flex items-center gap-1" data-testid="cast-syncing">
                    <Loader2 size={10} className="animate-spin" /> syncing edits…
                  </span>
                )}
                {editor.fingerprint && (
                  <span
                    className="px-1.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-500 border border-emerald-500/20"
                    data-testid="cast-fingerprint"
                    title={editor.masksResolved ? 'Server-verified hint fingerprint' : 'Hint fingerprint returned without mask resolution'}
                  >
                    fingerprint {editor.fingerprint.slice(0, 12)}…
                  </span>
                )}
                {!editor.syncing && editor.hintSet && !editor.fingerprint && (
                  <span
                    className="px-1.5 py-0.5 rounded-full bg-gray-500/10 text-gray-400 border border-gray-500/20"
                    data-testid="cast-fingerprint-unverified"
                    title={L.unverified}
                  >
                    Fingerprint Unverified
                  </span>
                )}
                {editor.syncMsg && (
                  <span className="text-amber-500" data-testid="cast-sync-error" title={editor.syncMsg}>
                    <AlertTriangle size={10} className="inline mr-1" />
                    {editor.syncMsg}
                  </span>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
