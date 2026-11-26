import { computeStaleDetection, diffRunConfigs } from './stale_detector';
import { galleryItemsMatch } from './gallery_merge';
import { MeasuredStageDurations, UnavailableStages } from './StageMetrics';
import React, { useState, useRef, useCallback, useEffect } from 'react';
import {
  MoveHorizontal, Download, Maximize2, Minimize2, RotateCcw, Copy, Check,
  Sparkles, Columns2, Repeat, Info, Eye, Layers, ZoomIn, ZoomOut,
  AlertTriangle, RefreshCw, Pin, X
} from 'lucide-react';

export default function ComparisonCanvas({
  beforeImage,
  afterImage,
  comparisonMode,
  setComparisonMode,
  stages = [],
  selectedGalleryItem,
  compareItem,
  onClearCompare,
  onReapplyConfig,
  onRebuildPage,
  onPinSeed,
  currentFilename,
  sidebarSettings,
  t
}) {
  const [sliderPosition, setSliderPosition] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [isFlippedToBefore, setIsFlippedToBefore] = useState(false);
  const [showConfigModal, setShowConfigModal] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(1);
  const containerRef = useRef(null);

  // Dual layer comparison keys (default Left = input_page/original, Right = final)
  const [leftLayerKey, setLeftLayerKey] = useState('input_page');
  const [rightLayerKey, setRightLayerKey] = useState('final');

  // Build available layer map for selectedGalleryItem
  const availableLayers = React.useMemo(() => {
    const map = new Map();
    // Default baseline inputs
    if (selectedGalleryItem?.original_url || beforeImage) {
      map.set('input_page', {
        key: 'input_page',
        label: 'Original Linework',
        stage: 'input_page',
        url: selectedGalleryItem?.original_url || beforeImage,
        desc: 'Uncolored black & white page'
      });
    }

    // Captured artifacts from manifest
    const captured = selectedGalleryItem?.artifacts?.captured || [];
    captured.forEach((c) => {
      if (c.url && !c.capture_error) {
        let label = c.stage;
        let desc = 'Verbatim artifact';
        if (c.stage === 'flux_raw') {
          label = 'FLUX Raw (Pre-Restore)';
          desc = 'Direct ComfyUI output, before ink restoration';
        } else if (c.stage.startsWith('flux_raw_panel_')) {
          label = `FLUX Raw (${c.stage.replace('flux_raw_', '')})`;
          desc = 'Panel pass raw output';
        } else if (c.stage === 'mcv2_raw') {
          label = 'MCV2 Draft';
          desc = 'Fast rough neural color draft';
        } else if (c.stage === 'mcv2_prepared') {
          label = 'MCV2 Refine Input';
          desc = 'Chroma-prepared FLUX conditioning';
        } else if (c.stage === 'input_page') {
          label = 'Original Linework';
          desc = 'Exact scanned page received';
        } else if (c.stage === 'final') {
          label = 'Final Result';
          desc = 'Complete restored and stitched image';
        }
        map.set(c.stage, {
          key: c.stage,
          label,
          stage: c.stage,
          url: c.url,
          bytes: c.bytes,
          desc
        });
      }
    });

    // Diagnostic stages from draft provider
    (stages || []).forEach((s) => {
      if (s.url && !map.has(s.label)) {
        let label = s.label;
        if (s.label === 'palette') label = 'Color Palette Card';
        if (s.label === 'hint_dots' || s.label === 'hint_points') label = 'Hint Guidance Points';
        if (s.label === 'region_boxes') label = 'Region Diagnostics';
        if (s.label === 'ref_region_boxes') label = 'Reference Regions';
        map.set(s.label, {
          key: s.label,
          label,
          stage: s.label,
          url: s.url,
          desc: 'Diagnostic pass'
        });
      }
    });

    // Output result
    if (selectedGalleryItem?.url && !map.has('final')) {
      map.set('final', {
        key: 'final',
        label: 'Final Result',
        stage: 'final',
        url: selectedGalleryItem.url,
        desc: 'Delivered color output'
      });
    }

    return Array.from(map.values());
  }, [selectedGalleryItem, beforeImage, stages]);

  // Keep layer keys valid when selection changes
  useEffect(() => {
    if (availableLayers.length > 0) {
      if (!availableLayers.some((l) => l.key === leftLayerKey)) {
        setLeftLayerKey(availableLayers[0].key);
      }
      if (!availableLayers.some((l) => l.key === rightLayerKey)) {
        const hasFinal = availableLayers.some((l) => l.key === 'final');
        setRightLayerKey(hasFinal ? 'final' : availableLayers[availableLayers.length - 1].key);
      }
    }
  }, [availableLayers, leftLayerKey, rightLayerKey]);

  const leftLayerObj = availableLayers.find((l) => l.key === leftLayerKey) || availableLayers[0];
  const rightLayerObj = availableLayers.find((l) => l.key === rightLayerKey) || availableLayers[availableLayers.length - 1];

  const leftUrl = leftLayerObj?.url || beforeImage;
  const rightUrl = rightLayerObj?.url || afterImage;

  // Stale detection: compare current requested settings against submitted settings snapshot
  const runSnapshot = selectedGalleryItem?.run;

  // Cross-result comparison: two retained outputs side by side with a
  // settings diff, independent of the per-item layer pickers.
  const isCrossCompare = Boolean(
    compareItem && selectedGalleryItem && !galleryItemsMatch(compareItem, selectedGalleryItem)
  );
  const configDiffs = isCrossCompare
    ? diffRunConfigs(selectedGalleryItem?.configSnapshot, compareItem?.configSnapshot)
    : [];
  const submitted = runSnapshot?.submitted;
  const effective = runSnapshot?.effective;

  const staleDetection = React.useMemo(() => {
    return computeStaleDetection({ selectedGalleryItem, sidebarSettings });
  }, [selectedGalleryItem, sidebarSettings]);

  const handleMove = useCallback((clientX) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    let position = (x / rect.width) * 100;
    if (position < 0) position = 0;
    if (position > 100) position = 100;
    setSliderPosition(position);
  }, []);

  const handleTouchMove = useCallback((e) => {
    if (!isDragging) return;
    handleMove(e.touches[0].clientX);
  }, [isDragging, handleMove]);

  const handleMouseMove = useCallback((e) => {
    if (!isDragging) return;
    handleMove(e.clientX);
  }, [isDragging, handleMove]);

  const handleMouseUp = useCallback(() => {
    setIsDragging(false);
  }, []);

  useEffect(() => {
    if (isDragging) {
      window.addEventListener('mousemove', handleMouseMove);
      window.addEventListener('mouseup', handleMouseUp);
      window.addEventListener('touchmove', handleTouchMove);
      window.addEventListener('touchend', handleMouseUp);
    }
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
      window.removeEventListener('touchmove', handleTouchMove);
      window.removeEventListener('touchend', handleMouseUp);
    };
  }, [isDragging, handleMouseMove, handleMouseUp, handleTouchMove]);

  // Spacebar toggle to flip between before and after in flip mode
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.code === 'Space' && (e.target === document.body || e.target.tagName === 'DIV')) {
        if (rightUrl && leftUrl) {
          e.preventDefault();
          setIsFlippedToBefore((prev) => !prev);
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [rightUrl, leftUrl]);

  const handleDownload = () => {
    const targetUrl = rightUrl || leftUrl;
    if (!targetUrl) return;
    const a = document.createElement('a');
    a.href = targetUrl;
    a.download = `manga_image_${Date.now()}.png`;
    a.click();
  };

  const handleCopyImage = async () => {
    const targetUrl = rightUrl || leftUrl;
    if (!targetUrl) return;
    try {
      const resp = await fetch(targetUrl);
      const blob = await resp.blob();
      await navigator.clipboard.write([new ClipboardItem({ [blob.type]: blob })]);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Error copying to clipboard:', err);
    }
  };

  return (
    <div className="flex-1 flex flex-col w-full h-full p-4 overflow-hidden select-none">
      {/* Top Toolbar */}
      <div className="flex items-center justify-between pb-2.5 shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-bold text-base text-[var(--text-main)] truncate max-w-sm">
                {currentFilename || (afterImage ? 'Colorized Page' : (beforeImage ? 'Selected Input Page' : t?.visualizerTitle || 'Colorization Visualizer'))}
              </h2>
              {afterImage ? (
                <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 text-[10px] font-bold border border-emerald-500/20">
                  {t?.badgeColorized || 'Colorized'}
                </span>
              ) : beforeImage ? (
                <span className="px-2 py-0.5 rounded-full bg-blue-500/10 text-blue-600 text-[10px] font-bold border border-blue-500/20">
                  {t?.badgeInputPreview || 'Input Preview (Uncolored)'}
                </span>
              ) : null}

              {/* Stale Warning Badge */}
              {staleDetection.isStale && (
                <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-500 text-[10px] font-bold border border-amber-500/30 flex items-center gap-1 animate-pulse" title={staleDetection.reasons.join(', ')}>
                  <AlertTriangle size={11} />
                  <span>Settings Modified (Stale)</span>
                </span>
              )}

              {/* Fingerprint Unknown Indicator */}
              {staleDetection.unknownFingerprint && selectedGalleryItem && (
                <span className="px-1.5 py-0.5 rounded-full bg-gray-500/10 text-gray-400 text-[9px] font-mono border border-gray-500/20" title="Input content SHA256 was not recorded for this legacy result">
                  Hash Unverified
                </span>
              )}

              {/* Reference Unknown Indicator */}
              {staleDetection.unknownReference && (
                <span className="px-1.5 py-0.5 rounded-full bg-amber-500/10 text-amber-400 text-[9px] font-mono border border-amber-500/20" title="Active reference identity could not be verified against run snapshot">
                  Ref Unverified
                </span>
              )}

              {/* V2 Sampling Unknown Indicator */}
              {staleDetection.unknownSampling && (
                <span className="px-1.5 py-0.5 rounded-full bg-sky-500/10 text-sky-400 text-[9px] font-mono border border-sky-500/20" title="Run recorded no v2 sampling fields — identity cannot be verified">
                  Sampling Unverified
                </span>
              )}

              {staleDetection.unknownRestoration && (
                <span className="px-1.5 py-0.5 rounded-full bg-sky-500/10 text-sky-400 text-[9px] font-mono border border-sky-500/20" title="Run recorded no restoration request or applied profile">
                  Restoration Unverified
                </span>
              )}
            </div>

            <p className="text-[11px] text-[var(--text-dim)] font-medium">
              {staleDetection.isStale
                ? `Settings changed since run (${staleDetection.reasons.slice(0, 2).join('; ')}). Click 'Rebuild Page' to re-run this page.`
                : (afterImage
                    ? (t?.visualizerDesc || 'Compare any two pipeline stages or intermediate outputs')
                    : (beforeImage
                        ? (t?.inputReadyDesc || 'Ready to run with settings from right panel')
                        : (t?.emptyCanvasDesc || 'Select or upload pages in the left asset drawer to begin')))}
            </p>
          </div>
        </div>

        {/* View & Compare Controls */}
        <div className="flex items-center gap-2">
          {staleDetection.isStale && onRebuildPage && (
            <button
              onClick={() => onRebuildPage(selectedGalleryItem)}
              className="px-2.5 py-1.5 rounded-xl bg-gradient-to-r from-amber-500 to-orange-500 hover:from-amber-600 hover:to-orange-600 text-white text-xs font-bold shadow-sm transition-all flex items-center gap-1.5 cursor-pointer"
              title="Rerun only this selected page with active sidebar settings"
            >
              <RefreshCw size={13} />
              <span>Rebuild Page</span>
            </button>
          )}

          {rightUrl && leftUrl && (
            <div className="flex items-center p-1 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] gap-1">
              <button
                onClick={() => setComparisonMode('slider')}
                className={`px-2.5 py-1 rounded-lg text-xs font-bold transition-all cursor-pointer flex items-center gap-1 ${
                  comparisonMode === 'slider'
                    ? 'bg-[var(--accent)] text-white shadow-xs'
                    : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
                }`}
                title="Split slider comparison"
              >
                <MoveHorizontal size={13} />
                <span>Slider</span>
              </button>

              <button
                onClick={() => setComparisonMode('flip')}
                className={`px-2.5 py-1 rounded-lg text-xs font-bold transition-all cursor-pointer flex items-center gap-1 ${
                  comparisonMode === 'flip'
                    ? 'bg-[var(--accent)] text-white shadow-xs'
                    : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
                }`}
                title="Hold or press Spacebar to toggle between before and after"
              >
                <Repeat size={13} />
                <span>Flip (Space)</span>
              </button>

              <button
                onClick={() => setComparisonMode('side_by_side')}
                className={`px-2.5 py-1 rounded-lg text-xs font-bold transition-all cursor-pointer flex items-center gap-1 ${
                  comparisonMode === 'side_by_side'
                    ? 'bg-[var(--accent)] text-white shadow-xs'
                    : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
                }`}
                title="Side by side comparison"
              >
                <Columns2 size={13} />
                <span>Side by Side</span>
              </button>
            </div>
          )}

          {/* Zoom controls */}
          {(leftUrl || rightUrl) && (
            <div className="flex items-center p-1 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] gap-0.5">
              <button
                onClick={() => setZoomLevel((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
                className="p-1 rounded text-[var(--text-soft)] hover:text-[var(--text-main)] cursor-pointer"
                title="Zoom out"
              >
                <ZoomOut size={13} />
              </button>
              <button
                onClick={() => setZoomLevel(1)}
                className="px-1 text-[10px] font-mono font-bold text-[var(--text-main)] cursor-pointer"
                title="Reset zoom"
              >
                {Math.round(zoomLevel * 100)}%
              </button>
              <button
                onClick={() => setZoomLevel((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
                className="p-1 rounded text-[var(--text-soft)] hover:text-[var(--text-main)] cursor-pointer"
                title="Zoom in"
              >
                <ZoomIn size={13} />
              </button>
            </div>
          )}

          {/* Configuration Inspector Button */}
          {selectedGalleryItem && (
            <button
              onClick={() => setShowConfigModal(!showConfigModal)}
              className={`p-2 rounded-xl border transition-all cursor-pointer flex items-center gap-1.5 text-xs font-bold ${
                showConfigModal
                  ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                  : 'border-[var(--border)] text-[var(--text-soft)] hover:text-[var(--text-main)]'
              }`}
              title="Inspect captured generation parameters"
            >
              <Info size={15} />
              <span>Config</span>
            </button>
          )}

          {/* Action Tools */}
          {(rightUrl || leftUrl) && (
            <div className="flex items-center gap-1.5">
              <button
                onClick={handleCopyImage}
                className="p-2 rounded-xl border border-[var(--border)] text-[var(--text-soft)] hover:text-[var(--accent)] transition-all cursor-pointer"
                title="Copy current image"
              >
                {copied ? <Check size={15} className="text-emerald-500" /> : <Copy size={15} />}
              </button>

              <button
                onClick={handleDownload}
                className="p-2 rounded-xl bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] transition-all cursor-pointer shadow-xs"
                title="Download current image"
              >
                <Download size={15} />
              </button>

              <button
                onClick={() => setIsFullscreen(!isFullscreen)}
                className="p-2 rounded-xl border border-[var(--border)] text-[var(--text-soft)] hover:text-[var(--accent)] transition-all cursor-pointer"
                title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
              >
                {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* DUAL LAYER PICKER STRIP */}
      {availableLayers.length > 1 && (
        <div className="mb-2 p-2 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-xs shrink-0">
          <div className="flex items-center gap-2">
            <span className="font-bold text-[var(--text-soft)] flex items-center gap-1 text-[11px]">
              <Layers size={13} className="text-[var(--accent)]" />
              <span>Left (Curtain):</span>
            </span>
            <select
              value={leftLayerKey}
              onChange={(e) => setLeftLayerKey(e.target.value)}
              className="px-2.5 py-1 rounded-xl text-xs font-semibold bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] cursor-pointer"
            >
              {availableLayers.map((l) => (
                <option key={l.key} value={l.key}>
                  {l.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <span className="font-bold text-[var(--text-soft)] flex items-center gap-1 text-[11px]">
              <Layers size={13} className="text-emerald-500" />
              <span>Right (Base):</span>
            </span>
            <select
              value={rightLayerKey}
              onChange={(e) => setRightLayerKey(e.target.value)}
              className="px-2.5 py-1 rounded-xl text-xs font-semibold bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] cursor-pointer"
            >
              {availableLayers.map((l) => (
                <option key={l.key} value={l.key}>
                  {l.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      )}

      {/* Main Canvas Viewport */}
      <div className="flex-1 flex flex-col min-h-0 relative">
        {isCrossCompare ? (
          /* Cross-result comparison: retained output A vs retained output B */
          <div className="w-full flex-1 rounded-3xl border border-[var(--accent)]/40 bg-black/40 flex flex-col overflow-hidden shadow-inner min-h-0">
            <div className="flex items-center justify-between gap-2 px-4 py-2 border-b border-[var(--border)] shrink-0 flex-wrap">
              <div className="flex items-center gap-2 text-xs font-bold text-[var(--text-main)] min-w-0">
                <Columns2 size={14} className="text-[var(--accent)] shrink-0" />
                <span className="text-[var(--text-dim)]">Comparing</span>
                <span className="text-[var(--accent)] truncate max-w-[180px]">{selectedGalleryItem?.name || 'A'}</span>
                <span className="text-[var(--text-dim)]">vs</span>
                <span className="text-emerald-500 truncate max-w-[180px]">{compareItem?.name || 'B'}</span>
                {configDiffs.length === 0 && (
                  <span className="px-1.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 text-[9px] font-bold">
                    identical settings
                  </span>
                )}
              </div>
              <button
                onClick={onClearCompare}
                className="px-2 py-1 rounded-lg border border-[var(--border)] text-[10px] font-bold text-[var(--text-soft)] hover:text-[var(--text-main)] transition-all cursor-pointer shrink-0"
              >
                Clear comparison
              </button>
            </div>
            {configDiffs.length > 0 && (
              <div className="px-3 py-1.5 flex flex-wrap gap-1.5 border-b border-[var(--border)] bg-amber-500/5 max-h-20 overflow-y-auto shrink-0">
                {configDiffs.map((d) => (
                  <span
                    key={d.field}
                    className="px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-500 text-[9px] font-mono"
                    title={`${d.a} vs ${d.b}`}
                  >
                    {d.label}: {d.a} → {d.b}
                  </span>
                ))}
              </div>
            )}
            <div className="flex-1 grid grid-cols-2 gap-2 p-2 min-h-0">
              <div className="relative flex items-center justify-center min-h-0 rounded-xl overflow-hidden border border-[var(--accent)]/40">
                <img src={selectedGalleryItem?.url} alt={selectedGalleryItem?.name} className="max-w-full max-h-full object-contain" />
                <span className="absolute top-2 left-2 px-2 py-0.5 rounded-md bg-black/75 text-white text-[10px] font-mono">
                  {selectedGalleryItem?.name || 'A'}
                </span>
              </div>
              <div className="relative flex items-center justify-center min-h-0 rounded-xl overflow-hidden border border-emerald-500/40">
                <img src={compareItem?.url} alt={compareItem?.name} className="max-w-full max-h-full object-contain" />
                <span className="absolute top-2 left-2 px-2 py-0.5 rounded-md bg-black/75 text-white text-[10px] font-mono">
                  {compareItem?.name || 'B'}
                </span>
              </div>
            </div>
          </div>
        ) : !leftUrl && !rightUrl ? (
          /* Empty state */
          <div className="w-full flex-1 rounded-3xl flex flex-col items-center justify-center border-2 border-dashed border-[var(--border)] text-[var(--text-dim)] bg-[var(--bg-card)] p-8 text-center space-y-3">
            <div className="w-16 h-16 rounded-2xl bg-[var(--bg-input)] flex items-center justify-center text-[var(--accent)] border border-[var(--border)] shadow-inner">
              <Sparkles size={28} />
            </div>
            <div>
              <h3 className="font-semibold text-lg text-[var(--text-main)] mb-1">
                {t?.emptyCanvasTitle || 'Empty Studio Canvas'}
              </h3>
              <p className="text-xs text-[var(--text-soft)] max-w-sm">
                {t?.emptyCanvasDesc || 'Select or upload manga pages in the left asset drawer to view line art instantly.'}
              </p>
            </div>
          </div>
        ) : leftUrl && !rightUrl ? (
          /* Instant uncolored input view */
          <div className="w-full flex-1 rounded-3xl border border-[var(--border)] bg-black/40 flex items-center justify-center p-4 relative overflow-hidden shadow-inner">
            <img
              src={leftUrl}
              alt="Input preview"
              className="max-w-full max-h-full object-contain rounded-xl shadow-2xl transition-transform duration-200"
              style={{ transform: `scale(${zoomLevel})` }}
            />
            <div className="absolute top-4 left-4 bg-black/75 text-white text-xs font-mono px-3.5 py-1.5 rounded-full backdrop-blur-md font-bold border border-white/10 shadow-md flex items-center gap-1.5">
              <Eye size={13} className="text-blue-400" />
              <span>{leftLayerObj?.label || 'Original Input Linework'}</span>
            </div>
          </div>
        ) : comparisonMode === 'flip' ? (
          /* Flip mode (Space toggles) */
          <div
            onClick={() => setIsFlippedToBefore((prev) => !prev)}
            className="w-full flex-1 rounded-3xl border border-[var(--border)] bg-black/40 flex items-center justify-center p-4 relative overflow-hidden cursor-pointer shadow-inner"
            title="Click or press Spacebar to toggle between left and right layer"
          >
            <img
              src={isFlippedToBefore ? leftUrl : rightUrl}
              alt="Flip comparison"
              className="max-w-full max-h-full object-contain rounded-xl shadow-2xl transition-transform duration-200"
              style={{ transform: `scale(${zoomLevel})` }}
            />
            <div className="absolute top-4 left-4 bg-black/75 text-white text-xs font-mono px-3.5 py-1.5 rounded-full backdrop-blur-md font-bold border border-white/10 shadow-md">
              {isFlippedToBefore ? leftLayerObj?.label : rightLayerObj?.label}
            </div>
            <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-black/60 text-white/80 text-[10px] px-3 py-1 rounded-full font-mono backdrop-blur-sm pointer-events-none">
              Click or press Space to flip
            </div>
          </div>
        ) : comparisonMode === 'side_by_side' ? (
          /* Side by Side mode */
          <div className="w-full flex-1 grid grid-cols-2 gap-3 rounded-3xl border border-[var(--border)] bg-black/40 p-4 overflow-hidden shadow-inner">
            <div className="relative flex items-center justify-center h-full overflow-hidden border border-white/10 rounded-2xl bg-black/20 p-2">
              <img
                src={leftUrl}
                alt="Left layer"
                className="max-w-full max-h-full object-contain transition-transform duration-200"
                style={{ transform: `scale(${zoomLevel})` }}
              />
              <span className="absolute top-3 left-3 bg-black/75 text-white text-[11px] font-mono px-3 py-1 rounded-full backdrop-blur-md font-semibold border border-white/10">
                {leftLayerObj?.label || 'Left Layer'}
              </span>
            </div>

            <div className="relative flex items-center justify-center h-full overflow-hidden border border-white/10 rounded-2xl bg-black/20 p-2">
              <img
                src={rightUrl}
                alt="Right layer"
                className="max-w-full max-h-full object-contain transition-transform duration-200"
                style={{ transform: `scale(${zoomLevel})` }}
              />
              <span className="absolute top-3 right-3 bg-[var(--accent)] text-white text-[11px] font-mono px-3 py-1 rounded-full backdrop-blur-md font-bold shadow-md">
                {rightLayerObj?.label || 'Right Layer'}
              </span>
            </div>
          </div>
        ) : (
          /* Default Slider Comparison */
          <div
            ref={containerRef}
            className={`slider-container w-full flex-1 border border-[var(--border)] bg-black/40 relative overflow-hidden cursor-crosshair select-none transition-all duration-300 ${
              isFullscreen
                ? 'fixed inset-4 z-50 h-[calc(100vh-2rem)] rounded-3xl shadow-2xl backdrop-blur-2xl'
                : 'rounded-3xl shadow-xl'
            }`}
            onMouseDown={(e) => { setIsDragging(true); handleMove(e.clientX); }}
            onTouchStart={(e) => { setIsDragging(true); handleMove(e.touches[0].clientX); }}
          >
            <img
              src={rightUrl}
              alt="Base layer"
              className="absolute inset-0 w-full h-full object-contain pointer-events-none p-3 transition-transform duration-200"
              style={{ transform: `scale(${zoomLevel})` }}
            />

            {leftUrl && (
              <img
                src={leftUrl}
                alt="Curtain layer"
                className="absolute inset-0 w-full h-full object-contain pointer-events-none p-3 transition-none"
                style={{
                  clipPath: `inset(0 ${100 - sliderPosition}% 0 0)`,
                  transform: `scale(${zoomLevel})`
                }}
              />
            )}

            {leftUrl && (
              <div
                className="slider-handle"
                style={{ left: `${sliderPosition}%` }}
              >
                <div className="slider-handle-knob">
                  <MoveHorizontal size={18} />
                </div>
              </div>
            )}

            {leftUrl && (
              <span className="absolute top-4 left-4 bg-black/75 text-white text-[11px] font-mono px-3.5 py-1.5 rounded-full backdrop-blur-md pointer-events-none font-semibold border border-white/10 shadow-md">
                {leftLayerObj?.label || 'Left Layer'}
              </span>
            )}

            <span className="absolute top-4 right-4 bg-gradient-to-r from-[var(--accent)] to-[var(--accent-hover)] text-white text-[11px] font-mono px-3.5 py-1.5 rounded-full backdrop-blur-md pointer-events-none font-bold shadow-lg">
              {rightLayerObj?.label || 'Right Layer'}
            </span>

            {/* Advisory when horizontal palette card is compared against page */}
            {(leftLayerKey === 'palette' || rightLayerKey === 'palette') && (
              <div className="absolute bottom-14 left-1/2 -translate-x-1/2 bg-black/80 text-amber-300 text-[10px] px-3 py-1 rounded-full font-mono backdrop-blur-md pointer-events-auto flex items-center gap-2 shadow-lg border border-amber-500/30 z-20">
                <span>Horizontal swatch card vs portrait page</span>
                <button
                  onClick={() => setComparisonMode('side_by_side')}
                  className="underline text-white font-bold cursor-pointer hover:text-amber-200"
                >
                  Switch to Side-by-Side
                </button>
              </div>
            )}

            {leftUrl && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  setSliderPosition(50);
                }}
                className="absolute bottom-4 left-4 px-2.5 py-1 rounded-lg bg-black/60 hover:bg-black/80 text-white/80 hover:text-white text-[11px] font-mono backdrop-blur-md transition-all flex items-center gap-1 cursor-pointer"
                title="Reset curtain to 50%"
              >
                <RotateCcw size={11} />
                <span>50%</span>
              </button>
            )}
          </div>
        )}

        {/* Configuration Snapshot Inspector Modal */}
        {showConfigModal && selectedGalleryItem && (
          <div className="absolute top-4 right-4 z-30 w-96 p-4 rounded-2xl bg-[var(--bg-panel)] border border-[var(--border)] shadow-2xl animate-fade-in text-xs space-y-3 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-[var(--border)] pb-2">
              <span className="font-bold text-[var(--text-main)] flex items-center gap-1.5">
                <Info size={14} className="text-[var(--accent)]" /> Captured Run Provenance
              </span>
              <button
                onClick={() => setShowConfigModal(false)}
                className="text-[var(--text-dim)] hover:text-[var(--text-main)] cursor-pointer"
              >
                <X size={15} />
              </button>
            </div>

            {/* Pipeline & Execution Status */}
            <div className="space-y-1.5 font-mono text-[11px] bg-[var(--bg-card)] p-2.5 rounded-xl border border-[var(--border)]">
              <div className="flex justify-between">
                <span className="text-[var(--text-dim)]">Pipeline:</span>
                <span className="font-bold text-[var(--accent)]">{runSnapshot?.pipeline || selectedGalleryItem?.artifacts?.pipeline || 'legacy_v0'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-dim)]">Run ID:</span>
                <span className="font-bold text-[var(--text-main)]">{runSnapshot?.id || selectedGalleryItem?.artifacts?.run_id || 'unknown'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-dim)]">Status:</span>
                <span className="font-bold text-emerald-500">{runSnapshot?.terminal_status || 'done'}</span>
              </div>
              {runSnapshot?.seed !== undefined && (
                <div className="flex justify-between items-center pt-1 border-t border-[var(--border)]">
                  <span className="text-[var(--text-dim)]">Actual Seed:</span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-bold text-[var(--text-main)]">{runSnapshot.seed}</span>
                    {onPinSeed && (
                      <button
                        onClick={() => onPinSeed(runSnapshot.seed)}
                        className="px-1.5 py-0.5 rounded bg-[var(--accent-glow)] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white transition-all text-[9px] font-bold flex items-center gap-0.5 cursor-pointer"
                        title="Pin this exact seed in sidebar"
                      >
                        <Pin size={9} />
                        <span>Pin</span>
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Submitted vs Effective Clamped Settings */}
            <div className="space-y-2">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                Authoritative Settings (Submitted vs Effective)
              </span>
              <div className="space-y-1.5 font-mono text-[11px] bg-[var(--bg-card)] p-2.5 rounded-xl border border-[var(--border)]">
                <div className="flex justify-between">
                  <span className="text-[var(--text-dim)]">Steps:</span>
                  <span className="text-[var(--text-main)]">
                    Req: <strong>{submitted?.steps ?? '—'}</strong> → Eff: <strong className="text-blue-400">{effective?.steps ?? (submitted?.draft_refine ? '5 (fixed)' : submitted?.steps ?? '—')}</strong>
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-dim)]">Resolution:</span>
                  <span className="text-[var(--text-main)]">
                    Req: <strong>{submitted?.megapixels ? `${submitted.megapixels} MP` : '—'}</strong> → Eff: <strong className="text-blue-400">{effective?.megapixels ? `${effective.megapixels} MP` : (submitted?.draft_refine ? '≤0.8 MP' : submitted?.megapixels ? `${submitted.megapixels} MP` : '—')}</strong>
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-dim)]">Guidance (CFG):</span>
                  <span className="font-bold text-[var(--text-main)]">{effective?.cfg ?? submitted?.cfg ?? '—'}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-dim)]">Draft Refine:</span>
                  <span className="font-bold text-[var(--accent)]">
                    {submitted?.draft_refine ? `${submitted.draft_source || 'mcv2enh'} (${submitted.draft_style || 'neutral'})` : 'Disabled'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--text-dim)]">Panel Mode:</span>
                  <span className="font-bold text-[var(--text-main)]">{submitted?.panel_mode ? `Active ${submitted?.panel_upscale ? '(+RealESRGAN)' : ''}` : 'Off'}</span>
                </div>
              </div>
            </div>

            {/* Measured Stage Times (Zero Mock) */}
            <MeasuredStageDurations artifacts={selectedGalleryItem?.artifacts} />

            {/* Explicit Unavailable Stages (Architectural Transparency) */}
            <UnavailableStages artifacts={selectedGalleryItem?.artifacts} />

            {/* Input SHA256 & Provenance */}
            <div className="pt-1 border-t border-[var(--border)] text-[10px] font-mono text-[var(--text-dim)] space-y-0.5">
              <div>Input SHA256: {runSnapshot?.input_sha256 ? `${runSnapshot.input_sha256.slice(0, 16)}...` : 'Unavailable (unverified)'}</div>
              {runSnapshot?.fingerprints?.refs_used && (
                <div>Refs Fingerprint: {runSnapshot.fingerprints.refs_used.slice(0, 16)}...</div>
              )}
            </div>

            {/* Actions */}
            <div className="pt-2 border-t border-[var(--border)] space-y-1.5">
              {onReapplyConfig && (
                <button
                  onClick={() => {
                    onReapplyConfig(submitted || selectedGalleryItem?.configSnapshot);
                    setShowConfigModal(false);
                  }}
                  className="w-full py-2 rounded-xl bg-[var(--accent)] text-white font-bold text-xs hover:bg-[var(--accent-hover)] transition-all cursor-pointer shadow-xs"
                >
                  ↺ Re-apply Settings to Sidebar
                </button>
              )}
              {staleDetection.isStale && onRebuildPage && (
                <button
                  onClick={() => {
                    onRebuildPage(selectedGalleryItem);
                    setShowConfigModal(false);
                  }}
                  className="w-full py-2 rounded-xl bg-gradient-to-r from-amber-500 to-orange-500 text-white font-bold text-xs hover:from-amber-600 hover:to-orange-600 transition-all cursor-pointer shadow-xs"
                >
                  ⚡ Rebuild Page (Current Settings)
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
