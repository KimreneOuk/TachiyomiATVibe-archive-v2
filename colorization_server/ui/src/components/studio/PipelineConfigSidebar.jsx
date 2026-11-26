import React from 'react';
import { Layers, Play, Square, X, Lock, Dna, AlertTriangle, Hash, Shuffle } from 'lucide-react';
import V2SamplingControls from './V2SamplingControls.jsx';
import RestorationVariantControls from './RestorationVariantControls.jsx';
import CastHintStudio from './CastHintStudio.jsx';

const DRAFT_STYLES = [
  'neutral', 'manhwa', 'webtoon', 'shonen', 'seinen',
  'watercolor', 'marvel', 'pulp'
];

function SliderRow({ label, value, min, max, step, onChange, disabled, format, badge }) {
  const shown = format ? format(value) : String(value);
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <label className="font-bold text-[var(--text-soft)] flex items-center gap-1.5">
          <span>{label}</span>
          {badge && (
            <span className="text-[9px] px-1.5 py-0.2 rounded font-mono font-bold bg-blue-500/15 text-blue-400">
              {badge}
            </span>
          )}
        </label>
        <span className="font-mono font-bold text-[var(--accent)] px-2 py-0.5 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30 text-xs">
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
  setPrompt,
  steps,
  setSteps,
  cfg,
  setCfg,
  megapixels,
  setMegapixels,
  selectedEngine,
  setSelectedEngine,
  selectedEncoder,
  setSelectedEncoder,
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
  castPageUrl = null,
  castResolvePageBlob = null,
  castBankScope = '',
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

  const handleRandomizeSeed = () => {
    const next = Math.floor(Math.random() * 2147483647);
    setPinnedSeed(String(next));
  };

  return (
    <aside className="w-[340px] border-l border-[var(--border)] bg-[var(--bg-panel)] flex flex-col shrink-0 transition-all select-none">
      {/* Sidebar Header */}
      <div className="p-3.5 border-b border-[var(--border)] flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <Layers size={16} className="text-[var(--accent)]" />
          <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-main)]">
            {t?.pipelineTitle || 'Pipeline Settings'}
          </span>
          <span className="text-[9px] font-mono px-1.5 py-0.5 rounded-full bg-[var(--accent-glow)] text-[var(--accent)] font-bold">
            SOURCE OF TRUTH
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

      {/* Settings Scroll Body */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5">
        {/* PIPELINE PRESET SELECTOR */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between">
            <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <Dna size={12} className="text-[var(--accent)]" />
              <span>Pipeline Architecture</span>
            </label>
            <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold ${badgeClass}`}>
              {badgeText}
            </span>
          </div>

          <select
            value={pipeline}
            onChange={(e) => setPipeline(e.target.value)}
            disabled={isGenerating}
            className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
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
                <option value="legacy_v0">Legacy (shipped FLUX.2 Klein) — historical baseline (Shipped)</option>
                <option value="pipeline_v1">Clean post — raw FLUX delivery default (Experimental)</option>
                <option value="pipeline_v2">Decoupled FLUX — (Planned)</option>
                <option value="pipeline_v3">MAGIv2 cast — (Planned)</option>
              </>
            )}
          </select>

          {/* Description & Intent Card */}
          <div className="p-2.5 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] space-y-1 text-[11px] leading-relaxed">
            <p className="text-[var(--text-main)] font-medium">
              {activeSpec.summary}
            </p>
            {activeSpec.stage_differences && (
              <p className="text-[10px] text-[var(--text-dim)] font-mono">
                {activeSpec.stage_differences}
              </p>
            )}
            {activeSpec.available && activeSpec.experimental && (
              <div className="flex items-center gap-1.5 pt-1 text-[10px] text-sky-400 font-bold border-t border-[var(--border)]">
                <span>Experimental pipeline, default on new tabs: delivers raw FLUX output unless a restoration variant is selected. legacy_v0 stays selectable as the historical baseline (baseline comparison gate pending).</span>
              </div>
            )}
            {!activeSpec.available && (
              <div className="flex items-center gap-1.5 pt-1 text-[10px] text-amber-500 font-bold border-t border-[var(--border)]">
                <AlertTriangle size={12} />
                <span>Unavailable in this build: selection will be rejected pre-flight.</span>
              </div>
            )}
          </div>
        </div>

        {/* V2 SAMPLING (pipeline_v2 only; controls gated by backend availability) */}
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

        {/* SEED CONTROLS (RANDOM VS PINNED) */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between">
            <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5">
              <Hash size={12} className="text-[var(--accent)]" />
              <span>Generation Seed</span>
            </label>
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
                className="flex-1 px-2.5 py-1.5 rounded-xl text-xs font-mono bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold"
              />
              <button
                type="button"
                onClick={handleRandomizeSeed}
                disabled={isGenerating}
                className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--bg-input)] hover:border-[var(--accent)] text-[var(--text-main)] text-xs font-bold flex items-center gap-1 cursor-pointer transition-all shrink-0"
                title="Randomize seed value"
              >
                <Shuffle size={12} />
                <span>Dice</span>
              </button>
            </div>
          ) : (
            <p className="text-[10px] text-[var(--text-dim)] font-mono">
              ComfyUI draws a fresh random noise seed on every generation run.
            </p>
          )}
        </div>

        {/* PROMPT */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-1.5">
          <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block">
            {t?.promptLabel || 'Prompt'}
          </label>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            disabled={isGenerating}
            rows={3}
            className="w-full px-2.5 py-2 rounded-xl text-xs leading-relaxed bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-medium resize-none focus:outline-none focus:border-[var(--accent)]"
          />
          <p className="text-[10px] text-[var(--text-dim)]">
            {t?.promptHint || 'Natural language color and rendering instructions'}
          </p>
        </div>

        {/* DRAFT REFINE SECTION */}
        <div className={`p-3 rounded-2xl border transition-all space-y-2.5 ${
          draftRefine
            ? 'bg-[var(--accent-glow)]/30 border-[var(--accent)]/50 ring-1 ring-[var(--accent)]/30'
            : 'bg-[var(--bg-card)] border-[var(--border)]'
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
            <div className="space-y-2 pt-1 border-t border-[var(--border)] animate-fade-in">
              <div>
                <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
                  Draft Engine
                </label>
                <select
                  value={draftSource}
                  onChange={(e) => setDraftSource(e.target.value)}
                  disabled={isGenerating}
                  className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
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
                    className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer capitalize"
                  >
                    {DRAFT_STYLES.map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </div>
              )}

              {/* Informative note on fixed 5-step refine and 0.8 MP clamp */}
              <div className="p-2 rounded-xl bg-blue-500/10 border border-blue-500/20 text-[10px] text-blue-400 leading-snug">
                <div className="flex items-center gap-1 font-bold mb-0.5">
                  <Lock size={11} />
                  <span>Fixed 5-Step Refine Schedule</span>
                </div>
                <span>
                  Refine constructs an 8-step schedule and executes the last <strong>5 steps</strong> (steps 3→8). Resolution is clamped to <strong>min(requested, 0.8 MP)</strong>.
                </span>
              </div>
            </div>
          )}
        </div>

        {/* PALETTE EXTRACTION — how references become palette instructions */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2">
          <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
            {t?.paletteExtractionLabel || 'Palette Extraction'}
          </div>
          <select
            value={paletteMode}
            onChange={(e) => setPaletteMode(e.target.value)}
            disabled={isGenerating}
            className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
          >
            <option value="legacy">{t?.paletteLegacy || 'Legacy — shipped extraction (default)'}</option>
            <option value="dominant">{t?.paletteDominant || 'Dominant — adds median-cut swatches (experimental)'}</option>
          </select>
          {paletteMode === 'dominant' && (
            <p className="text-[10px] text-amber-500 leading-snug animate-fade-in">
              {t?.paletteDominantHint || 'Experimental approximation — may color unrelated objects. Not model-tested.'}
            </p>
          )}
        </div>

        {/* SAMPLING */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-3">
          <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
            Sampling & Guidance
          </div>

          {/* Steps */}
          {draftRefine ? (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <label className="font-bold text-[var(--text-soft)] flex items-center gap-1">
                  <span>{t?.stepsLabel || 'Steps'}</span>
                  <span className="text-[9px] px-1.5 py-0.2 rounded font-mono font-bold bg-blue-500/15 text-blue-400">
                    Refine Lock
                  </span>
                </label>
                <span className="font-mono font-bold text-blue-400 px-2 py-0.5 rounded-lg bg-blue-500/10 border border-blue-500/20 text-xs">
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

          {/* CFG */}
          <SliderRow
            label={t?.cfgLabel || 'CFG (Guidance)'}
            value={cfg}
            min={1.0}
            max={2.0}
            step={0.05}
            onChange={setCfg}
            disabled={isGenerating}
            format={(v) => v.toFixed(2)}
          />

          {/* Megapixels */}
          <SliderRow
            label={t?.megapixelsLabel || 'Resolution (MP)'}
            value={megapixels}
            min={0.5}
            max={2.0}
            step={0.1}
            onChange={setMegapixels}
            disabled={isGenerating}
            format={(v) => {
              if (draftRefine) {
                const eff = Math.min(v, 0.8).toFixed(1);
                return `${v.toFixed(1)} MP (→ ${eff} MP)`;
              }
              return `${v.toFixed(1)} MP`;
            }}
            badge={draftRefine ? '≤0.8 MP clamp' : null}
          />
        </div>

        {/* ENGINE & TEXT ENCODER */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2.5">
          <div>
            <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
              {t?.engineLabel || 'Diffusion Engine'}
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              {['nvfp4', 'fp8'].map((id) => (
                <button
                  key={id}
                  onClick={() => setSelectedEngine(id)}
                  disabled={isGenerating}
                  className={`py-2 rounded-xl text-xs font-bold border transition-all cursor-pointer ${
                    selectedEngine === id
                      ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-xs'
                      : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                  }`}
                >
                  {id.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
              {t?.encoderLabel || 'Text Encoder'}
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              {['fp4', 'bf16'].map((id) => (
                <button
                  key={id}
                  onClick={() => setSelectedEncoder(id)}
                  disabled={isGenerating}
                  className={`py-2 rounded-xl text-xs font-bold border transition-all cursor-pointer ${
                    selectedEncoder === id
                      ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-xs'
                      : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                  }`}
                >
                  {id.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* PANEL PIPELINE */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2">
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

        {/* OUTPUT FORMAT */}
        <div className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2">
          <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block">
            {t?.outputFormat || 'Saved File Format'}
          </label>
          <select
            value={outputFormat}
            onChange={(e) => setOutputFormat(e.target.value)}
            disabled={isGenerating}
            className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold cursor-pointer"
          >
            <option value="png">{t?.formatPng || 'PNG (.png) — Maximum Lossless'}</option>
            <option value="same_as_input">{t?.formatSame || 'Same as input'}</option>
            <option value="jpeg">{t?.formatJpeg || 'JPEG (.jpg)'}</option>
            <option value="webp_lossless">{t?.formatWebpLossless || 'Lossless WebP (.webp)'}</option>
            <option value="webp">{t?.formatWebp || 'WebP (.webp) — Web Optimized'}</option>
          </select>
          <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold pt-1">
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

        {/* CAST & STYLE (v3 authoring only — generation declared unavailable) */}
        <CastHintStudio
          pageUrl={castPageUrl}
          resolvePageBlob={castResolvePageBlob}
          bankScope={castBankScope}
          isGenerating={isGenerating}
          t={t}
        />
      </div>

      {/* Pinned Start / Cancel Button */}
      <div className="p-3.5 border-t border-[var(--border)] shrink-0 bg-[var(--bg-panel)] space-y-2">
        <button
          onClick={handleStartGenerate}
          className="w-full py-3.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-700 hover:to-teal-700 text-white font-bold text-xs shadow-lg transition-all flex items-center justify-center gap-2 cursor-pointer"
        >
          <Play size={16} fill="white" />
          <span>{t?.btnStart || 'START COLORIZATION'}</span>
        </button>
        {cancelVisible && (
          <button
            onClick={handleCancelGenerate}
            className="w-full py-2.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white font-bold text-xs shadow-lg transition-all flex items-center justify-center gap-2 cursor-pointer animate-pulse"
          >
            <Square size={16} fill="white" />
            <span>{t?.btnCancel || 'CANCEL PROCESS'}</span>
          </button>
        )}
      </div>
    </aside>
  );
}
