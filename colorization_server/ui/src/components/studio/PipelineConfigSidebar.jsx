import React, { lazy, Suspense } from 'react';
import {
  Layers, Play, Square, X, Lock, Dna, AlertTriangle, Hash, Shuffle,
  RotateCcw, ChevronDown, Sparkles, Sliders, Image as ImageIcon
} from 'lucide-react';
import V2SamplingControls from './V2SamplingControls.jsx';
import RestorationVariantControls from './RestorationVariantControls.jsx';
import CastHintStudio from './CastHintStudio.jsx';
import {
  F3_MEGAPIXELS_DEFAULT,
  F3_MEGAPIXELS_MAX,
  F3_MEGAPIXELS_MIN,
  F3_MEGAPIXELS_STEP,
  FLUX3_MODEL,
  getPromptStateInfo,
} from './config_tabs.js';

const CastReview = lazy(() => import('./CastReview.jsx'));

const DRAFT_STYLES = [
  'neutral', 'manhwa', 'webtoon', 'shonen', 'seinen',
  'watercolor', 'marvel', 'pulp'
];

const F3_MP_PRESETS = [0.7, 1.0, 1.5];

function SliderRow({ label, value, min, max, step, onChange, disabled, format, badge }) {
  const shown = format ? format(value) : String(value);
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <label className="font-bold text-[var(--text-soft)] flex items-center gap-1.5">
          <span>{label}</span>
          {badge && (
            <span className="text-[9px] px-1.5 py-0.5 rounded font-mono font-bold bg-blue-500/15 text-blue-400">
              {badge}
            </span>
          )}
        </label>
        <span className="font-mono font-bold text-[var(--accent)] px-2 py-0.5 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30 text-[11px]">
          {shown}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        disabled={disabled}
        className="w-full accent-[var(--accent)] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
      />
    </div>
  );
}

export default function PipelineConfigSidebar({
  activeTabName = 'Config A',
  pipeline,
  setPipeline,
  catalog = [],
  v2Spec = null,
  setV2Spec = () => {},
  v2Effective = null,
  restorationVariant = '',
  setRestorationVariant = () => {},
  restorationAppliedProfile = null,
  hasSelectedRun = false,
  seedMode,
  setSeedMode,
  pinnedSeed,
  setPinnedSeed,
  prompt,
  promptDirty = false,
  onPromptChange = () => {},
  onResetPrompt = () => {},
  promptStateInfo = null,
  steps,
  setSteps,
  cfg,
  setCfg,
  megapixels,
  setMegapixels,
  selectedEngine,
  onSelectModelFamily = () => {},
  quantization = 'nvfp4',
  onSelectQuantization = () => {},
  selectedEncoder,
  setSelectedEncoder,
  f3Steps = '8',
  setF3Steps = () => {},
  f3Megapixels = 0.7,
  setF3Megapixels = () => {},
  useRefEnabled = false,
  setUseRefEnabled = () => {},
  autoRef = false,
  setAutoRef = () => {},
  refFile = null,
  refPath = '',
  handleRefFileChange = () => {},
  handleClearRef = () => {},
  nativeReference = false,
  setNativeReference = () => {},
  draftRefine,
  setDraftRefine,
  draftSource,
  setDraftSource,
  draftStyle,
  setDraftStyle,
  paletteMode = 'legacy',
  setPaletteMode = () => {},
  panelMode,
  setPanelMode,
  panelUpscale,
  setPanelUpscale,
  outputFormat,
  setOutputFormat,
  watermark,
  setWatermark,
  pageCount = 0,
  castPageUrl = null,
  castResolvePageBlob = null,
  castBankScope = '',
  refPreviewUrl = null,
  castPrompt = false,
  referenceSetId = '',
  onReferenceSetChange = () => {},
  referenceWorkspaceRequested = false,
  onReferenceWorkspaceOpened,
  onNavigateToPages,
  onCastPromptChange = () => {},
  autoCast = null,
  isGenerating,
  cancelVisible,
  handleStartGenerate,
  handleCancelGenerate,
  isOpen,
  onClose,
  t
}) {
  if (!isOpen) {
    return null;
  }

  const isFlux3 = selectedEngine === FLUX3_MODEL;
  const f3MpValue = Number.isFinite(Number(f3Megapixels)) ? Number(f3Megapixels) : F3_MEGAPIXELS_DEFAULT;

  const activeSpec = catalog.find((c) => c.id === pipeline) || {
    id: pipeline,
    name: pipeline === 'legacy_v0' ? 'Legacy (shipped FLUX.2 Klein)' : pipeline === 'pipeline_v1' ? 'Clean post' : pipeline,
    available: pipeline === 'legacy_v0' || pipeline === 'pipeline_v1',
    experimental: pipeline === 'pipeline_v1',
    summary: pipeline === 'pipeline_v1'
      ? 'Clean post — delivers raw FLUX output unless a restoration variant is selected.'
      : 'Shipped FLUX.2 Klein pipeline — historical baseline.',
    stage_differences: '',
    unavailable_reason: (pipeline === 'legacy_v0' || pipeline === 'pipeline_v1') ? '' : 'not implemented in this build'
  };

  const badgeText = !activeSpec.available
    ? 'PLANNED'
    : activeSpec.experimental
    ? 'EXPERIMENTAL'
    : 'AVAILABLE';
  const badgeClass = !activeSpec.available
    ? 'bg-amber-500/15 text-amber-500'
    : activeSpec.experimental
    ? 'bg-sky-500/15 text-sky-400'
    : 'bg-emerald-500/15 text-emerald-600';

  const resolvedPromptInfo = promptStateInfo || getPromptStateInfo({
    selectedEngine,
    promptDirty,
    useRefEnabled,
    autoRef,
    refFile,
    refPath,
  });

  const promptBadgeToneClass =
    resolvedPromptInfo.tone === 'warn'
      ? 'bg-amber-500/15 text-amber-500 border-amber-500/30'
      : resolvedPromptInfo.tone === 'info'
      ? 'bg-blue-500/15 text-blue-400 border-blue-500/30'
      : resolvedPromptInfo.tone === 'studio'
      ? 'bg-indigo-500/15 text-indigo-400 border-indigo-500/30'
      : 'bg-black/5 dark:bg-white/10 text-[var(--text-soft)] border-[var(--border)]';

  const refSummaryLabel = !useRefEnabled
    ? 'Image reference off'
    : refFile
    ? `File: ${refFile.name}`
    : refPath
    ? `Ref: ${refPath.split(/[\\/]/).pop()}`
    : autoRef
    ? 'Image reference · auto-chain on'
    : 'Waiting for a reference image';

  const seedSummaryLabel = `${seedMode === 'pinned' ? `Seed ${pinnedSeed || '42'}` : 'Random'} · ${String(outputFormat || 'png').toUpperCase()}${watermark ? ' · WM' : ''}`;
  const f2ExtrasSummary = [
    draftRefine ? 'Refine' : null,
    paletteMode === 'dominant' ? 'Dominant' : null,
    panelMode ? 'Panels' : null,
  ].filter(Boolean).join(' · ') || 'Standard';

  const handleRandomizeSeed = () => {
    const next = Math.floor(Math.random() * 2147483647);
    setPinnedSeed(String(next));
  };

  return (
    <aside
      className="studio-deck w-[360px] border-l border-[var(--border)] bg-[var(--bg-panel)] flex flex-col shrink-0 transition-all select-none"
      aria-label="Studio Controls"
      data-testid="studio-control-deck"
    >
      {/* Sidebar Header */}
      <div className="px-3.5 py-2.5 border-b border-[var(--border)] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <Layers size={15} className="text-[var(--accent)] shrink-0" />
          <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-main)] truncate">
            {t?.studioControlsTitle || 'Studio Controls'}
          </span>
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-md bg-[var(--accent-glow)] text-[var(--accent)] font-bold truncate max-w-[115px]" title={activeTabName}>
            {activeTabName}
          </span>
        </div>
        <button
          onClick={onClose}
          className="p-1 rounded-lg hover:bg-black/5 dark:hover:bg-white/10 text-[var(--text-dim)] hover:text-[var(--text-main)] transition-colors cursor-pointer"
          title={t?.hidePanel || 'Close'}
        >
          <X size={15} />
        </button>
      </div>

      {/* Settings Scroll Body (Core controls visible above the fold at 1280x900) */}
      <div className="flex-1 overflow-y-auto px-3 py-2.5 space-y-2.5">
        {/* 1. MODEL FAMILY & QUANTIZATION */}
        <section className="p-2.5 rounded-2xl bg-[var(--bg-card)] border border-[var(--accent)]/30 shadow-xs space-y-2" data-testid="deck-model-card">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <Sparkles size={12} className="text-[var(--accent)]" />
              <span>{t?.modelLabel || 'Model'}</span>
            </span>
            <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold border ${
              isFlux3
                ? 'bg-indigo-500/10 text-indigo-400 border-indigo-500/25'
                : 'bg-sky-500/10 text-sky-400 border-sky-500/25'
            }`}>
              {isFlux3 ? 'Desktop :8189' : 'Portable :8188'}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Model family">
            <button
              type="button"
              data-testid="model-family-flux2"
              onClick={() => onSelectModelFamily('flux2')}
              disabled={isGenerating}
              aria-pressed={!isFlux3}
              className={`px-2.5 py-2 rounded-xl border text-left transition-all cursor-pointer disabled:opacity-50 ${
                !isFlux3
                  ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--text-main)] ring-1 ring-[var(--accent)]/30'
                  : 'border-[var(--border)] bg-[var(--bg-input)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
              }`}
            >
              <div className="text-xs font-bold leading-tight">FLUX.2 Klein</div>
              <div className="text-[10px] font-mono text-[var(--text-dim)] mt-0.5">Portable :8188</div>
            </button>

            <button
              type="button"
              data-testid="model-family-flux3"
              onClick={() => onSelectModelFamily('flux3')}
              disabled={isGenerating}
              aria-pressed={isFlux3}
              className={`px-2.5 py-2 rounded-xl border text-left transition-all cursor-pointer disabled:opacity-50 ${
                isFlux3
                  ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--text-main)] ring-1 ring-[var(--accent)]/30'
                  : 'border-[var(--border)] bg-[var(--bg-input)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
              }`}
            >
              <div className="text-xs font-bold leading-tight">FLUX.3 Klein Base</div>
              <div className="text-[10px] font-mono text-[var(--text-dim)] mt-0.5">Turbo PDD · :8189</div>
            </button>
          </div>

          {/* Separate Quantization control */}
          <div className="flex items-center justify-between gap-2 pt-0.5">
            <label htmlFor="quantization-select" className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] shrink-0">
              {t?.quantizationLabel || 'Quantization'}
            </label>
            <select
              id="quantization-select"
              data-testid="quantization-select"
              value={quantization}
              onChange={(e) => onSelectQuantization(e.target.value)}
              disabled={isGenerating}
              className="flex-1 font-semibold cursor-pointer"
            >
              {isFlux3 ? (
                <option value="nvfp4">NVFP4 (Installed)</option>
              ) : (
                <>
                  <option value="nvfp4">NVFP4 (4-bit Blackwell)</option>
                  <option value="fp8">FP8</option>
                </>
              )}
            </select>
          </div>
        </section>

        {/* 2. SAMPLING & RESOLUTION (Model-Specific) */}
        <section className="p-2.5 rounded-2xl bg-[var(--bg-card)] border border-[var(--accent)]/30 shadow-xs space-y-2" data-testid="deck-sampling-card">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <Sliders size={12} className="text-[var(--accent)]" />
              <span>{isFlux3 ? 'FLUX.3 Sampling & Resolution' : 'FLUX.2 Sampling & Resolution'}</span>
            </span>
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded font-bold bg-black/5 dark:bg-white/10 text-[var(--text-dim)]">
              {isFlux3 ? 'PDD Schedule' : 'Steps · CFG · MP'}
            </span>
          </div>

          {isFlux3 ? (
            <>
              {/* FLUX.3 PDD Steps */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-[var(--text-soft)]">PDD Steps</span>
                  <span className="font-mono font-bold text-[var(--accent)] px-2 py-0.5 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30 text-[11px]" data-testid="f3-steps-chip">
                    {f3Steps} Steps
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="FLUX.3 PDD Steps">
                  {[
                    { val: '8', sub: 'Full Detail' },
                    { val: '4', sub: 'Fast Trained' },
                    { val: '2', sub: 'Preview' },
                  ].map((opt) => (
                    <button
                      key={opt.val}
                      type="button"
                      data-testid={`f3-step-${opt.val}`}
                      onClick={() => setF3Steps(opt.val)}
                      disabled={isGenerating}
                      className={`py-1.5 px-1 rounded-xl border transition-all cursor-pointer flex flex-col items-center leading-tight disabled:opacity-50 ${
                        String(f3Steps) === opt.val
                          ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-xs'
                          : 'border-[var(--border)] bg-[var(--bg-input)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                      }`}
                    >
                      <span className="text-xs font-bold">{opt.val}</span>
                      <span className="text-[9px] font-mono text-[var(--text-dim)]">{opt.sub}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* FLUX.3 Resolution (MP) */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="f3-mp-slider" className="font-bold text-[var(--text-soft)]">
                    {t?.megapixelsLabel || 'Resolution (MP)'}
                  </label>
                  <span className="font-mono font-bold text-[var(--accent)] px-2 py-0.5 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30 text-[11px]" data-testid="f3-mp-chip">
                    {f3MpValue.toFixed(2)} MP
                  </span>
                </div>
                <input
                  id="f3-mp-slider"
                  data-testid="f3-mp-slider"
                  type="range"
                  min={F3_MEGAPIXELS_MIN}
                  max={F3_MEGAPIXELS_MAX}
                  step={F3_MEGAPIXELS_STEP}
                  value={f3MpValue}
                  onChange={(e) => setF3Megapixels(Number(Number(e.target.value).toFixed(2)))}
                  disabled={isGenerating}
                  className="w-full accent-[var(--accent)] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                />
                <div className="flex items-center justify-between gap-1.5 pt-0.5">
                  <div className="flex items-center gap-1">
                    {F3_MP_PRESETS.map((preset) => {
                      const active = f3MpValue.toFixed(2) === preset.toFixed(2);
                      return (
                        <button
                          key={preset}
                          type="button"
                          data-testid={`f3-mp-preset-${preset.toFixed(2)}`}
                          onClick={() => setF3Megapixels(preset)}
                          disabled={isGenerating}
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono font-bold border transition-all cursor-pointer ${
                            active
                              ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                              : 'border-[var(--border)] bg-[var(--bg-input)] text-[var(--text-dim)] hover:text-[var(--text-main)]'
                          }`}
                        >
                          {preset.toFixed(2)}
                        </button>
                      );
                    })}
                  </div>
                  <span className="text-[10px] font-mono text-[var(--text-dim)]">0.25–1.50 MP</span>
                </div>
              </div>
            </>
          ) : (
            <div className="space-y-2">
              {/* FLUX.2 Steps */}
              {draftRefine ? (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <label className="font-bold text-[var(--text-soft)] flex items-center gap-1">
                      <span>{t?.stepsLabel || 'Steps'}</span>
                      <span className="text-[9px] px-1.5 py-0.5 rounded font-mono font-bold bg-blue-500/15 text-blue-400">
                        Refine Lock
                      </span>
                    </label>
                    <span className="font-mono font-bold text-blue-400 px-2 py-0.5 rounded-lg bg-blue-500/10 border border-blue-500/20 text-[11px]">
                      5 Steps (Fixed)
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={4}
                    value={steps}
                    disabled={true}
                    className="w-full accent-blue-500 opacity-40 cursor-not-allowed"
                  />
                </div>
              ) : (
                <SliderRow
                  label={t?.stepsLabel || 'Steps'}
                  value={steps}
                  min={1}
                  max={4}
                  step={1}
                  onChange={setSteps}
                  disabled={isGenerating}
                />
              )}

              {/* FLUX.2 CFG */}
              <SliderRow
                label={t?.cfgLabel || 'CFG (Guidance)'}
                value={cfg}
                min={1.0}
                max={2.0}
                step={0.05}
                onChange={setCfg}
                disabled={isGenerating}
                format={(v) => Number(v).toFixed(2)}
              />

              {/* FLUX.2 Megapixels (preserved independently of FLUX.3) */}
              <SliderRow
                label={t?.megapixelsLabel || 'Resolution (MP)'}
                value={megapixels}
                min={0.5}
                max={2.0}
                step={0.1}
                onChange={setMegapixels}
                disabled={isGenerating}
                format={(v) => {
                  const num = Number(v);
                  if (draftRefine) {
                    const eff = Math.min(num, 0.8).toFixed(1);
                    return `${num.toFixed(1)} MP (→ ${eff})`;
                  }
                  return `${num.toFixed(1)} MP`;
                }}
                badge={draftRefine ? '≤0.8 MP clamp' : null}
              />

              {/* FLUX.2 Text Encoder */}
              <div className="flex items-center justify-between gap-2 pt-0.5">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] shrink-0">
                  {t?.encoderLabel || 'Text Encoder'}
                </span>
                <div className="grid grid-cols-2 gap-1.5 flex-1">
                  {['fp4', 'bf16'].map((id) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setSelectedEncoder(id)}
                      disabled={isGenerating}
                      className={`py-1 rounded-lg text-[11px] font-bold border transition-all cursor-pointer ${
                        selectedEncoder === id
                          ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                          : 'border-[var(--border)] bg-[var(--bg-input)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                      }`}
                    >
                      {id.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* 3. EDITABLE PROMPT (Immediately Findable, Semantic State + Reset) */}
        <section className="p-2.5 rounded-2xl bg-[var(--bg-card)] border border-[var(--accent)]/30 shadow-xs space-y-1.5" data-testid="deck-prompt-card">
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <label htmlFor="studio-prompt-box" className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] shrink-0">
                {t?.promptLabel || 'Prompt'}
              </label>
              <span
                data-testid="prompt-state-badge"
                className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold border truncate ${promptBadgeToneClass}`}
              >
                {resolvedPromptInfo.badge}
              </span>
            </div>
            <button
              type="button"
              data-testid="prompt-reset-btn"
              onClick={onResetPrompt}
              disabled={isGenerating}
              title="Restore active model stock prompt"
              className="px-2 py-0.5 rounded-lg border border-[var(--border)] bg-[var(--bg-input)] hover:border-[var(--accent)] text-[10px] font-bold text-[var(--text-soft)] hover:text-[var(--accent)] flex items-center gap-1 cursor-pointer transition-all shrink-0 disabled:opacity-50"
            >
              <RotateCcw size={10} />
              <span>Reset</span>
            </button>
          </div>

          <textarea
            id="studio-prompt-box"
            data-testid="studio-prompt-box"
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            disabled={isGenerating}
            rows={3}
            className="w-full leading-snug bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-medium resize-y min-h-[68px] max-h-[180px]"
          />

          <p className="text-[10px] text-[var(--text-dim)] leading-snug" data-testid="prompt-semantic-hint">
            {resolvedPromptInfo.hint}
          </p>
        </section>

        {/* 4. REFERENCE GUIDANCE (Accordion synced bidirectionally with AssetDrawer) */}
        <details className="rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] overflow-hidden" data-testid="accordion-reference">
          <summary className="px-3 py-2 flex items-center justify-between cursor-pointer hover:bg-black/5 dark:hover:bg-white/5 transition-colors">
            <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <ImageIcon size={12} className="text-[var(--accent)]" />
              <span>Reference Guidance</span>
            </span>
            <span className="flex items-center gap-1.5 min-w-0">
              <span
                data-testid="ref-summary-badge"
                className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold truncate max-w-[140px] ${
                  useRefEnabled || castPrompt
                    ? 'bg-blue-500/15 text-blue-400'
                    : 'bg-black/5 dark:bg-white/10 text-[var(--text-dim)]'
                }`}
              >
                {castPrompt ? 'Cast colors in prompt' : refSummaryLabel}
              </span>
              <ChevronDown size={13} className="text-[var(--text-dim)] shrink-0" />
            </span>
          </summary>
          <div className="px-3 pb-2.5 pt-1 border-t border-[var(--border)] space-y-2 text-xs">
            <Suspense fallback={<span role="status">Loading reference guidance…</span>}><CastReview
              key={JSON.stringify([castBankScope, castPageUrl])}
              pageUrl={castPageUrl}
              resolvePageBlob={castResolvePageBlob}
              bankScope={castBankScope}
              isGenerating={isGenerating}
              automaticAnalysis={autoCast?.analysis}
              onReferencesSaved={autoCast?.refresh}
              useRefEnabled={useRefEnabled}
              setUseRefEnabled={setUseRefEnabled}
              autoRef={autoRef}
              setAutoRef={setAutoRef}
              nativeReference={nativeReference}
              setNativeReference={setNativeReference}
              refFile={refFile}
              refPath={refPath}
              refPreviewUrl={refPreviewUrl}
              onRefChange={handleRefFileChange}
              onClearRef={handleClearRef}
              castPrompt={castPrompt}
              referenceSetId={referenceSetId}
              onReferenceSetChange={onReferenceSetChange}
              openRequested={referenceWorkspaceRequested}
              onOpened={onReferenceWorkspaceOpened}
              onNavigateToPages={onNavigateToPages}
              onCastPromptChange={onCastPromptChange}
              isFlux3={isFlux3}
            /></Suspense>
          </div>
        </details>

        {/* 5. SEED & OUTPUT (Accordion) */}
        <details className="rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] overflow-hidden" data-testid="accordion-seed-output">
          <summary className="px-3 py-2 flex items-center justify-between cursor-pointer hover:bg-black/5 dark:hover:bg-white/5 transition-colors">
            <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <Hash size={12} className="text-[var(--accent)]" />
              <span>Seed & Output</span>
            </span>
            <span className="flex items-center gap-1.5">
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded font-bold bg-black/5 dark:bg-white/10 text-[var(--text-dim)]">
                {seedSummaryLabel}
              </span>
              <ChevronDown size={13} className="text-[var(--text-dim)] shrink-0" />
            </span>
          </summary>

          <div className="px-3 pb-2.5 pt-1.5 border-t border-[var(--border)] space-y-2.5">
            {/* Seed */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                  Generation Seed
                </span>
                <div className="flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-input)] border border-[var(--border)]">
                  <button
                    type="button"
                    onClick={() => setSeedMode('random')}
                    disabled={isGenerating}
                    className={`px-2 py-0.5 rounded text-[10px] font-bold cursor-pointer transition-all ${
                      seedMode === 'random'
                        ? 'bg-[var(--accent)] text-white shadow-xs'
                        : 'text-[var(--text-dim)] hover:text-[var(--text-main)]'
                    }`}
                  >
                    Random
                  </button>
                  <button
                    type="button"
                    onClick={() => setSeedMode('pinned')}
                    disabled={isGenerating}
                    className={`px-2 py-0.5 rounded text-[10px] font-bold cursor-pointer transition-all ${
                      seedMode === 'pinned'
                        ? 'bg-[var(--accent)] text-white shadow-xs'
                        : 'text-[var(--text-dim)] hover:text-[var(--text-main)]'
                    }`}
                  >
                    Pinned
                  </button>
                </div>
              </div>

              {seedMode === 'pinned' ? (
                <div className="flex items-center gap-1.5 animate-fade-in">
                  <input
                    type="number"
                    value={pinnedSeed}
                    onChange={(e) => setPinnedSeed(e.target.value)}
                    disabled={isGenerating}
                    placeholder="42"
                    className="flex-1 font-mono bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold"
                  />
                  <button
                    type="button"
                    onClick={handleRandomizeSeed}
                    disabled={isGenerating}
                    className="px-2 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--bg-input)] hover:border-[var(--accent)] text-[var(--text-main)] text-xs font-bold flex items-center gap-1 cursor-pointer transition-all shrink-0"
                    title="Randomize seed value"
                  >
                    <Shuffle size={12} />
                    <span>Dice</span>
                  </button>
                </div>
              ) : (
                <p className="text-[10px] text-[var(--text-dim)] font-mono">
                  ComfyUI draws a fresh random noise seed on every run.
                </p>
              )}
            </div>

            {/* Output Format & Watermark */}
            <div className="space-y-1.5 pt-1.5 border-t border-[var(--border)]">
              <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block">
                {t?.outputFormat || 'Saved File Format'}
              </label>
              <select
                value={outputFormat}
                onChange={(e) => setOutputFormat(e.target.value)}
                disabled={isGenerating}
                className="w-full bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
              >
                <option value="png">{t?.formatPng || 'PNG (.png) — Maximum Lossless'}</option>
                <option value="same_as_input">{t?.formatSame || 'Same as input'}</option>
                <option value="jpeg">{t?.formatJpeg || 'JPEG (.jpg)'}</option>
                <option value="webp_lossless">{t?.formatWebpLossless || 'Lossless WebP (.webp)'}</option>
                <option value="webp">{t?.formatWebp || 'WebP (.webp) — Web Optimized'}</option>
              </select>
              <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold pt-0.5">
                <input
                  type="checkbox"
                  checked={watermark}
                  onChange={(e) => setWatermark(e.target.checked)}
                  disabled={isGenerating}
                  className="accent-[var(--accent)]"
                />
                <span>{t?.watermarkLabel || 'Embed watermark'}</span>
              </label>
            </div>
          </div>
        </details>

        {/* 6. FLUX.2-ONLY ACCORDIONS (Pipeline Architecture + Draft/Palette/Panel) */}
        {!isFlux3 && (
          <>
            <details className="rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] overflow-hidden" data-testid="accordion-f2-pipeline">
              <summary className="px-3 py-2 flex items-center justify-between cursor-pointer hover:bg-black/5 dark:hover:bg-white/5 transition-colors">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
                  <Dna size={12} className="text-[var(--accent)]" />
                  <span>Pipeline Architecture</span>
                </span>
                <span className="flex items-center gap-1.5">
                  <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold ${badgeClass}`}>
                    {activeSpec.name || activeSpec.id} · {badgeText}
                  </span>
                  <ChevronDown size={13} className="text-[var(--text-dim)] shrink-0" />
                </span>
              </summary>

              <div className="px-3 pb-2.5 pt-2 border-t border-[var(--border)] space-y-2">
                <select
                  value={pipeline}
                  onChange={(e) => setPipeline(e.target.value)}
                  disabled={isGenerating}
                  className="w-full bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
                >
                  {catalog.length > 0 ? (
                    catalog.map((spec) => (
                      <option key={spec.id} value={spec.id}>
                        {spec.name || spec.id}{' '}
                        {!spec.available ? '— (Planned)' : spec.experimental ? '— (Experimental)' : '— (Shipped)'}
                      </option>
                    ))
                  ) : (
                    <>
                      <option value="legacy_v0">Legacy (shipped FLUX.2 Klein) — (Shipped)</option>
                      <option value="pipeline_v1">Clean post — (Experimental)</option>
                      <option value="pipeline_v2">Decoupled FLUX — (Planned)</option>
                      <option value="pipeline_v3">MAGIv2 cast — (Planned)</option>
                    </>
                  )}
                </select>

                <div className="p-2 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] space-y-1 text-[11px] leading-relaxed">
                  <p className="text-[var(--text-main)] font-medium">
                    {activeSpec.summary}
                  </p>
                  {activeSpec.stage_differences && (
                    <p className="text-[10px] text-[var(--text-dim)] font-mono">
                      {activeSpec.stage_differences}
                    </p>
                  )}
                  {!activeSpec.available && (
                    <div className="flex items-center gap-1.5 pt-1 text-[10px] text-amber-500 font-bold border-t border-[var(--border)]">
                      <AlertTriangle size={12} />
                      <span>Unavailable in this build: selection will be rejected pre-flight.</span>
                    </div>
                  )}
                </div>

                {pipeline === 'pipeline_v2' && (
                  <V2SamplingControls
                    catalogEntry={activeSpec}
                    spec={v2Spec}
                    onSpecChange={setV2Spec}
                    effective={v2Effective}
                  />
                )}

                {pipeline === 'pipeline_v1' && (
                  <RestorationVariantControls
                    catalogEntry={activeSpec}
                    value={restorationVariant}
                    onChange={setRestorationVariant}
                    appliedProfile={restorationAppliedProfile}
                    hasSelectedRun={hasSelectedRun}
                  />
                )}
              </div>
            </details>

            <details className="rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] overflow-hidden" data-testid="accordion-f2-extras">
              <summary className="px-3 py-2 flex items-center justify-between cursor-pointer hover:bg-black/5 dark:hover:bg-white/5 transition-colors">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                  Draft Refine · Palette · Panels
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="text-[9px] font-mono px-1.5 py-0.5 rounded font-bold bg-black/5 dark:bg-white/10 text-[var(--text-dim)]">
                    {f2ExtrasSummary}
                  </span>
                  <ChevronDown size={13} className="text-[var(--text-dim)] shrink-0" />
                </span>
              </summary>

              <div className="px-3 pb-2.5 pt-2 border-t border-[var(--border)] space-y-2.5">
                {/* Draft Refine */}
                <div className={`p-2.5 rounded-xl border transition-all space-y-2 ${
                  draftRefine
                    ? 'bg-[var(--accent-glow)]/30 border-[var(--accent)]/50'
                    : 'bg-[var(--bg-input)] border-[var(--border)]'
                }`}>
                  <div className="flex items-center justify-between">
                    <label className="flex items-center gap-2 text-xs font-bold text-[var(--text-main)] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={draftRefine}
                        onChange={(e) => setDraftRefine(e.target.checked)}
                        disabled={isGenerating}
                        className="accent-[var(--accent)]"
                      />
                      <span>{t?.draftRefine || 'Draft Refine (MCV2 → FLUX)'}</span>
                    </label>
                    {draftRefine && (
                      <span className="text-[9px] px-1.5 py-0.5 rounded font-mono font-bold bg-[var(--accent)] text-white">
                        Active
                      </span>
                    )}
                  </div>

                  {draftRefine && (
                    <div className="space-y-2 pt-1.5 border-t border-[var(--border)] animate-fade-in">
                      <div>
                        <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
                          Draft Engine
                        </label>
                        <select
                          value={draftSource}
                          onChange={(e) => setDraftSource(e.target.value)}
                          disabled={isGenerating}
                          className="w-full font-semibold cursor-pointer"
                        >
                          <option value="mcv2enh">{t?.draftSourceEnh || 'MCV2 enhanced — palette hints & styles'}</option>
                          <option value="mcv2official">{t?.draftSourcePlain || 'MCV2 plain — fast, clean'}</option>
                        </select>
                      </div>

                      {draftSource === 'mcv2enh' && (
                        <div>
                          <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
                            {t?.draftStyleLabel || 'Draft Style'}
                          </label>
                          <select
                            value={draftStyle}
                            onChange={(e) => setDraftStyle(e.target.value)}
                            disabled={isGenerating}
                            className="w-full font-semibold cursor-pointer capitalize"
                          >
                            {DRAFT_STYLES.map((s) => (
                              <option key={s} value={s}>{s}</option>
                            ))}
                          </select>
                        </div>
                      )}

                      <div className="p-2 rounded-lg bg-blue-500/10 border border-blue-500/20 text-[10px] text-blue-400 leading-snug">
                        <div className="flex items-center gap-1 font-bold mb-0.5">
                          <Lock size={11} />
                          <span>Fixed 5-Step Refine Schedule</span>
                        </div>
                        <span>
                          Executes steps 3→8 and clamps resolution to <strong>min(requested, 0.8 MP)</strong>.
                        </span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Palette Extraction */}
                <div className="space-y-1">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                    {t?.paletteExtractionLabel || 'Palette Extraction'}
                  </div>
                  <select
                    value={paletteMode}
                    onChange={(e) => setPaletteMode(e.target.value)}
                    disabled={isGenerating}
                    className="w-full font-semibold cursor-pointer"
                  >
                    <option value="legacy">{t?.paletteLegacy || 'Legacy — shipped extraction (default)'}</option>
                    <option value="dominant">{t?.paletteDominant || 'Dominant — adds median-cut swatches (experimental)'}</option>
                  </select>
                  {paletteMode === 'dominant' && (
                    <p className="text-[10px] text-amber-500 leading-snug animate-fade-in">
                      {t?.paletteDominantHint || 'Experimental approximation — may color unrelated objects.'}
                    </p>
                  )}
                </div>

                {/* Panel Pipeline */}
                <div className="space-y-1.5 pt-1 border-t border-[var(--border)]">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                    {t?.panelLabel || 'Panel Pipeline'}
                  </div>
                  <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold">
                    <input
                      type="checkbox"
                      checked={panelMode}
                      onChange={(e) => setPanelMode(e.target.checked)}
                      disabled={isGenerating}
                      className="accent-[var(--accent)]"
                    />
                    <span>{t?.panelMode || 'Panel mode + auto-stitch'}</span>
                  </label>
                  {panelMode && (
                    <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold pl-5 animate-fade-in">
                      <input
                        type="checkbox"
                        checked={panelUpscale}
                        onChange={(e) => setPanelUpscale(e.target.checked)}
                        disabled={isGenerating}
                        className="accent-[var(--accent)]"
                      />
                      <span>{t?.panelUpscale || 'Real-ESRGAN upscale panels'}</span>
                    </label>
                  )}
                </div>
              </div>
            </details>
          </>
        )}

        {/* 7. CAST & STYLE (v3 authoring only — generation declared unavailable) */}
        <CastHintStudio
          pageUrl={castPageUrl}
          resolvePageBlob={castResolvePageBlob}
          bankScope={castBankScope}
          isGenerating={isGenerating}
          t={t}
        />

        {isFlux3 && (
          <p className="px-2 py-1.5 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] text-[10px] text-[var(--text-dim)] leading-snug">
            FLUX.2-only options (Pipeline Architecture, Draft Refine, Palette Extraction, Panel Stitching) are hidden while FLUX.3 PDD is selected.
          </p>
        )}
      </div>

      {/* Pinned Start / Cancel Button */}
      <div className="px-3 py-2.5 border-t border-[var(--border)] shrink-0 bg-[var(--bg-panel)] space-y-1.5">
        {autoCast && (
          <label className="flex items-center justify-between gap-2 py-1 text-xs font-semibold text-[var(--text-main)] cursor-pointer">
            <span>MAGIv2 character detection</span>
            <input type="checkbox" role="switch" checked={autoCast.enabled}
              onChange={(event) => autoCast.setEnabled(event.target.checked)} className="accent-[var(--accent)]" />
          </label>
        )}
        <button
          data-testid="start-colorization-btn"
          onClick={handleStartGenerate}
          className="w-full py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-700 hover:to-teal-700 text-white font-bold text-xs shadow-lg transition-all flex items-center justify-center gap-2 cursor-pointer"
        >
          <Play size={15} fill="white" />
          <span>{t?.btnStart || 'START COLORIZATION'}</span>
        </button>
        {cancelVisible && (
          <button
            onClick={handleCancelGenerate}
            className="w-full py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white font-bold text-xs shadow-lg transition-all flex items-center justify-center gap-2 cursor-pointer animate-pulse"
          >
            <Square size={14} fill="white" />
            <span>{t?.btnCancel || 'CANCEL PROCESS'}</span>
          </button>
        )}
        <div className="flex items-center justify-between text-[10px] font-mono text-[var(--text-dim)] px-0.5">
          <span>Ctrl+Enter to queue{pageCount > 0 ? ` · ${pageCount} ${pageCount === 1 ? 'page' : 'pages'}` : ''}</span>
          <span>{isFlux3 ? 'FLUX.3 PDD' : `FLUX.2 · ${String(quantization).toUpperCase()}`}</span>
        </div>
      </div>
    </aside>
  );
}
