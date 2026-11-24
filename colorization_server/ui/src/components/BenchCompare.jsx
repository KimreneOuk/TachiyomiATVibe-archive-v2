import React, { useState, useEffect } from 'react';
import { Layers } from 'lucide-react';
import { TRANSLATIONS } from '../i18n';
import BeforeAfterSlider from './BeforeAfterSlider';

// split/swipe need the original page; without it they fall back to single
const OVERLAY_MODES = new Set(['split', 'swipe']);

function ComparePane({ url, label, badge, tall, onClick }) {
  const clickable = typeof onClick === 'function';
  return (
    <div
      onClick={onClick}
      className={`relative rounded-2xl overflow-hidden border border-[var(--border)] bg-black/40 ${
        tall ? 'h-[480px]' : 'h-56'
      } ${clickable ? 'cursor-pointer hover:border-[var(--accent)] transition-all' : ''}`}
    >
      <img src={url} alt={label} className="w-full h-full object-contain" />
      <span className="absolute bottom-2 left-2 max-w-[calc(100%-1rem)] bg-black/75 text-white text-[11px] font-bold px-2.5 py-1 rounded-full backdrop-blur-md pointer-events-none border border-white/10 flex items-center gap-1.5">
        <span className="truncate">{label}</span>
        {badge && (
          <span className="px-1.5 py-px rounded-full bg-amber-500/30 text-amber-200 text-[9px] font-bold uppercase tracking-wide shrink-0">
            {badge}
          </span>
        )}
      </span>
    </div>
  );
}

export default function BenchCompare({ results, pageUrl, lang = 'en' }) {
  // mode null = auto: grid once several results are in the pool, single before
  const [mode, setMode] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [holdOriginal, setHoldOriginal] = useState(false);
  const t = TRANSLATIONS[lang] || TRANSLATIONS.en;

  const hasPage = Boolean(pageUrl);

  useEffect(() => {
    if (!results.length) return;
    if (!results.some((r) => r.id === selectedId)) {
      setSelectedId(results[0].id);
    }
  }, [results, selectedId]);

  useEffect(() => {
    if (!hasPage) return undefined;
    const typingTarget = (target) => (
      target.isContentEditable
      || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)
    );
    const onKeyDown = (e) => {
      if (e.code !== 'Space' || typingTarget(e.target)) return;
      e.preventDefault(); // hold-original wins over page scroll
      setHoldOriginal(true);
    };
    const onKeyUp = (e) => {
      if (e.code === 'Space') setHoldOriginal(false);
    };
    const reset = () => setHoldOriginal(false);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', reset);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', reset);
    };
  }, [hasPage]);

  if (!results.length) return null;

  const requested = mode || (results.length > 1 ? 'grid' : 'single');
  const activeMode = !hasPage && OVERLAY_MODES.has(requested) ? 'single' : requested;
  const selected = results.find((r) => r.id === selectedId) || results[0];
  const modes = ['single', ...(hasPage ? ['split', 'swipe'] : []), 'grid'];
  const modeLabels = {
    single: t.benchModeSingle,
    split: t.benchModeSplit,
    swipe: t.benchModeSwipe,
    grid: t.benchModeGrid,
  };

  const renderCanvas = () => {
    if (holdOriginal && hasPage) {
      return <ComparePane url={pageUrl} label={t.origBn} tall />;
    }
    if (activeMode === 'swipe') {
      return <BeforeAfterSlider beforeImage={pageUrl} afterImage={selected.url} lang={lang} />;
    }
    if (activeMode === 'split') {
      return (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
          <ComparePane url={pageUrl} label={t.origBn} tall />
          <ComparePane
            url={selected.url}
            label={selected.label}
            badge={selected.meta?.recalled ? t.benchRecalled : null}
            tall
          />
        </div>
      );
    }
    if (activeMode === 'grid') {
      return (
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          {hasPage && <ComparePane url={pageUrl} label={t.origBn} />}
          {results.map((r) => (
            <ComparePane
              key={r.id}
              url={r.url}
              label={r.label}
              badge={r.meta?.recalled ? t.benchRecalled : null}
              onClick={() => { setSelectedId(r.id); setMode('single'); }}
            />
          ))}
        </div>
      );
    }
    return (
      <ComparePane
        url={selected.url}
        label={selected.label}
        badge={selected.meta?.recalled ? t.benchRecalled : null}
        tall
      />
    );
  };

  return (
    <div className="glass-panel rounded-2xl p-4 space-y-3 bg-[var(--bg-panel)] animate-fade-in">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-2">
          <Layers size={16} className="text-[var(--accent)]" /> {t.benchCompare}
        </span>
        <div className="flex items-center gap-1 bg-[var(--bg-input)] p-1 rounded-lg border border-[var(--border)]">
          {modes.map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`px-3 py-1 rounded-md text-xs font-bold transition-all cursor-pointer ${
                activeMode === m ? 'bg-[var(--accent)] text-white shadow-xs' : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
              }`}
            >
              {modeLabels[m]}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {results.map((r) => (
          <button
            key={r.id}
            onClick={() => setSelectedId(r.id)}
            className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition-all cursor-pointer flex items-center gap-1.5 ${
              selected.id === r.id ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-sm' : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
            }`}
          >
            <span className="max-w-[180px] truncate">{r.label}</span>
            {r.meta?.recalled && (
              <span className="px-1.5 py-px rounded-full bg-amber-500/15 text-amber-600 text-[9px] font-bold uppercase tracking-wide shrink-0">
                {t.benchRecalled}
              </span>
            )}
          </button>
        ))}
      </div>

      {renderCanvas()}

      {hasPage && (
        <p className="text-[10px] text-[var(--text-dim)]">{t.benchHoldOriginal}</p>
      )}
    </div>
  );
}
