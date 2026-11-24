import React, { useState, useEffect, useRef } from 'react';
import {
  FlaskConical, Image as ImageIcon, Cpu, SlidersHorizontal,
  Images, History, X, Loader2,
} from 'lucide-react';
import { TRANSLATIONS } from '../i18n';
import BenchCompare from './BenchCompare';

const POLL_MS = 600;
const MAX_REFS = 3;
const MAX_META_ENTRIES = 8;
// url/model/recalled identify the entry or its pool-recall flag; engine meta
// (seconds, engine-specific values) is what the caption is for
const META_SKIP = new Set(['url', 'model', 'engine', 'recalled']);
const ACTIVE_STATUSES = new Set(['queued', 'running']);

function SliderRow({ label, value, min, max, step, onChange, disabled, format }) {
  const shown = format ? format(value) : String(value);
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <label className="text-xs font-bold text-[var(--text-soft)]">{label}</label>
        <span className="text-xs font-mono font-bold text-[var(--accent)] px-2 py-0.5 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30">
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
        className="w-full accent-[var(--accent)] cursor-pointer"
      />
    </div>
  );
}

function ParamControl({ param, value, onChange }) {
  if (param.type === 'select') {
    return (
      <div className="space-y-1.5">
        <label className="text-xs font-bold text-[var(--text-soft)]">{param.label}</label>
        <div className="flex flex-wrap gap-2">
          {(param.options || []).map((opt) => {
            const selected = String(opt) === String(value);
            return (
              <button
                key={String(opt)}
                onClick={() => onChange(opt)}
                title={String(opt)}
                className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition-all cursor-pointer ${
                  selected ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-sm' : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                }`}
              >
                {String(opt)}
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  if (param.type === 'range') {
    return (
      <SliderRow
        label={param.label}
        value={Number(value)}
        min={param.min}
        max={param.max}
        step={param.step}
        onChange={(v) => onChange(String(v))}
      />
    );
  }

  if (param.type === 'toggle') {
    return (
      <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          className="accent-[var(--accent)]"
        />
        {param.label}
      </label>
    );
  }

  return (
    <div className="space-y-1.5">
      <label className="text-xs font-bold text-[var(--text-soft)]">{param.label}</label>
      <textarea
        value={String(value ?? '')}
        rows={2}
        onChange={(e) => onChange(e.target.value)}
        className="w-full px-3 py-2 rounded-xl text-xs leading-relaxed bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-medium resize-none"
      />
    </div>
  );
}

function HealthDot({ resident, warm }) {
  const color = resident ? 'bg-emerald-500' : warm ? 'bg-amber-500' : 'bg-[var(--text-dim)]';
  return <span className={`w-2 h-2 rounded-full shrink-0 ${color}`} />;
}

function ParamsCard({ title, label, params, values, onChange }) {
  return (
    <div className="glass-card p-4 space-y-4">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-[var(--text-main)] truncate flex items-center gap-2">
          {title}
        </h4>
        <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-1.5 shrink-0">
          <SlidersHorizontal size={13} className="text-[var(--accent)]" /> {label}
        </span>
      </div>
      {(params || []).map((param) => (
        <ParamControl
          key={param.key}
          param={param}
          value={values[param.key]}
          onChange={(v) => onChange(param.key, v)}
        />
      ))}
    </div>
  );
}

function metaCaption(result) {
  return Object.entries(result || {})
    .filter(([key, val]) => !META_SKIP.has(key) && typeof val !== 'object')
    .slice(0, MAX_META_ENTRIES)
    .map(([key, val]) => `${key}: ${val}`)
    .join(' · ');
}

export default function BenchView({ onToast, lang = 'en' }) {
  const [engines, setEngines] = useState([]);
  const [depthParams, setDepthParams] = useState([]);
  const [queueDepth, setQueueDepth] = useState(0);
  const [queueMax, setQueueMax] = useState(0);
  const [selectedIds, setSelectedIds] = useState([]);
  const [paramValues, setParamValues] = useState({});
  const [pageFile, setPageFile] = useState(null);
  const [pagePreviewUrl, setPagePreviewUrl] = useState(null);
  const [refFiles, setRefFiles] = useState([]);
  const [refPreviews, setRefPreviews] = useState([]);
  const [runs, setRuns] = useState([]);
  const [recalled, setRecalled] = useState([]);
  const [historyData, setHistoryData] = useState([]);

  const t = TRANSLATIONS[lang] || TRANSLATIONS.en;
  const runsRef = useRef([]);
  const objectUrlsRef = useRef(new Set());

  const trackUrl = (url) => {
    if (url) objectUrlsRef.current.add(url);
    return url;
  };

  const releaseUrl = (url) => {
    if (!url) return;
    URL.revokeObjectURL(url);
    objectUrlsRef.current.delete(url);
  };

  useEffect(() => () => {
    objectUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
  }, []);

  const fetchEngines = async () => {
    try {
      const resp = await fetch('/api/bench/engines');
      if (resp.ok) {
        const data = await resp.json();
        setEngines(data.engines || []);
        setDepthParams(data.depth_params || []);
        setQueueDepth(data.queue_depth || 0);
        setQueueMax(data.queue_max || 0);
        setParamValues((prev) => {
          const next = { ...prev };
          const seed = (params) => (params || []).forEach((p) => {
            if (!(p.key in next)) next[p.key] = p.default;
          });
          (data.engines || []).forEach((e) => seed(e.params));
          seed(data.depth_params);
          return next;
        });
      }
    } catch {
      onToast(t.benchNoEngines, 'error');
    }
  };

  const fetchHistory = async () => {
    try {
      const resp = await fetch('/api/bench/history');
      if (resp.ok) {
        const data = await resp.json();
        setHistoryData(data.history || []);
      }
    } catch {}
  };

  useEffect(() => {
    fetchEngines();
    fetchHistory();
  }, []);

  useEffect(() => {
    runsRef.current = runs;
  }, [runs]);

  const hasActiveRuns = runs.some((r) => ACTIVE_STATUSES.has(r.status));

  useEffect(() => {
    if (!hasActiveRuns) return undefined;
    const interval = setInterval(async () => {
      const active = runsRef.current.filter((r) => ACTIVE_STATUSES.has(r.status));
      await Promise.all(active.map(async (run) => {
        let record = null;
        try {
          const resp = await fetch(`/api/bench/jobs/${run.jobId}`);
          if (resp.ok) record = await resp.json();
        } catch {
          return; // transient; next tick retries
        }
        if (!record) {
          // unknown or evicted job (e.g. server restart): settle the row
          setRuns((prev) => prev.map((r) => (
            r.jobId === run.jobId && ACTIVE_STATUSES.has(r.status)
              ? { ...r, status: 'error', error: t.benchFailed }
              : r
          )));
          return;
        }
        const prevRun = runsRef.current.find((r) => r.jobId === run.jobId);
        if (record.status === 'done' && prevRun && prevRun.status !== 'done') {
          fetchHistory();
        }
        setRuns((prev) => prev.map((r) => (
          r.jobId === run.jobId
            ? {
              ...r,
              status: record.status,
              done: (record.progress || {}).done ?? 0,
              total: (record.progress || {}).total ?? 1,
              label: (record.progress || {}).label || r.label,
              error: record.error || '',
              result: record.result || null,
            }
            : r
        )));
      }));
    }, POLL_MS);
    return () => clearInterval(interval);
  }, [hasActiveRuns]);

  const selectedEngines = selectedIds
    .map((id) => engines.find((e) => e.id === id))
    .filter(Boolean);
  const needsRefs = selectedEngines.some((e) => e.accepts_refs);
  const anyAcceptsRefs = engines.some((e) => e.accepts_refs);

  // Compare pool: every finished run plus history entries recalled from the
  // Recent strip. Recalled entries carry no original page, so once one joins
  // the pool the canvas loses its page context (swipe/split fall back).
  const runResults = runs
    .filter((r) => r.status === 'done' && r.result)
    .map((r) => ({ id: r.jobId, label: r.engineLabel, url: r.result.url, meta: r.result }));
  const poolUrls = new Set(runResults.map((r) => r.url));
  const effectiveRecalled = recalled.filter((r) => !poolUrls.has(r.url));
  const compareResults = [...runResults, ...effectiveRecalled];
  const comparePageUrl = effectiveRecalled.length ? null : pagePreviewUrl;

  const setParam = (key, value) => setParamValues((prev) => ({ ...prev, [key]: value }));

  const toggleEngine = (id) => {
    setSelectedIds((prev) => (
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    ));
  };

  const handlePickPage = (file) => {
    releaseUrl(pagePreviewUrl);
    setPageFile(file || null);
    setPagePreviewUrl(file ? trackUrl(URL.createObjectURL(file)) : null);
  };

  const handlePickRefs = (fileList) => {
    const files = Array.from(fileList || []).slice(0, MAX_REFS);
    refPreviews.forEach(releaseUrl);
    setRefFiles(files);
    setRefPreviews(files.map((f) => trackUrl(URL.createObjectURL(f))));
  };

  const removeRef = (index) => {
    releaseUrl(refPreviews[index]);
    setRefFiles(refFiles.filter((_, i) => i !== index));
    setRefPreviews(refPreviews.filter((_, i) => i !== index));
  };

  const handleRun = async () => {
    if (!pageFile) {
      onToast(t.benchNeedPage, 'warning');
      return;
    }
    if (!selectedIds.length) {
      onToast(t.benchNoEngines, 'warning');
      return;
    }

    const formData = new FormData();
    formData.append('image', pageFile);
    formData.append('engines', selectedIds.join(','));
    if (needsRefs) refFiles.forEach((f) => formData.append('refs', f));
    selectedEngines.forEach((e) => (e.params || []).forEach((p) => {
      formData.append(p.key, String(paramValues[p.key]));
    }));
    depthParams.forEach((p) => formData.append(p.key, String(paramValues[p.key])));

    try {
      const resp = await fetch('/api/bench/jobs', { method: 'POST', body: formData });
      if (!resp.ok) {
        const detail = await resp.json().catch(() => ({}));
        onToast(detail.detail || t.benchFailed, 'error');
        return;
      }
      const data = await resp.json();
      const errors = data.errors || {};
      Object.entries(errors).forEach(([eid, msg]) => {
        const eng = engines.find((e) => e.id === eid);
        onToast(`${eng ? eng.label : eid}: ${msg}`, 'error');
      });
      const submitted = Object.entries(data.jobs || {}).map(([eid, jobId]) => {
        const eng = engines.find((e) => e.id === eid);
        return {
          engineId: eid,
          engineLabel: eng ? eng.label : eid,
          jobId,
          status: 'queued', done: 0, total: 1, label: '', error: '', result: null,
        };
      });
      if (submitted.length) {
        setRuns((prev) => [...submitted, ...prev]);
        onToast(t.toastBenchSubmitted, 'success');
        if (Object.keys(errors).length) onToast(t.toastBenchPartial, 'warning');
      }
    } catch {
      onToast(t.toastBenchPartial, 'error');
    }
  };

  const handleCancel = async (run) => {
    try {
      const resp = await fetch(`/api/bench/jobs/${run.jobId}/cancel`, { method: 'POST' });
      if (resp.status === 409) return; // already finished; the poll settles the row
      if (!resp.ok) {
        onToast(t.benchFailed, 'warning');
        return;
      }
      setRuns((prev) => prev.map((r) => (
        r.jobId === run.jobId ? { ...r, status: 'cancelled' } : r
      )));
    } catch {}
  };

  const handleRecall = (entry) => {
    const known = recalled.some((r) => r.url === entry.url)
      || runs.some((r) => r.result && r.result.url === entry.url);
    if (known) return;
    setRecalled((prev) => [...prev, {
      id: `hist:${entry.url}`,
      label: entry.model || '',
      url: entry.url,
      meta: { ...entry, recalled: true },
    }]);
    onToast(t.benchSendToCompare, 'success');
  };

  const statusText = (status) => {
    if (status === 'running') return t.benchRunning;
    if (status === 'done') return t.benchDone;
    if (status === 'error') return t.benchFailed;
    if (status === 'cancelled') return t.benchCancelled;
    return t.benchQueued;
  };

  const statusChipClass = (status) => {
    if (status === 'running') return 'bg-[var(--accent-glow)] text-[var(--accent)] border-[var(--accent)]/30';
    if (status === 'done') return 'bg-emerald-500/10 text-emerald-600 border-emerald-500/30';
    if (status === 'error') return 'bg-rose-500/10 text-rose-600 border-rose-500/30';
    if (status === 'cancelled') return 'bg-amber-500/10 text-amber-600 border-amber-500/30';
    return 'bg-black/10 dark:bg-white/10 text-[var(--text-soft)] border-[var(--border)]';
  };

  const runPercent = (run) => (run.total > 0 ? Math.round((run.done / run.total) * 100) : 0);

  const cardHeader = 'text-xs font-bold uppercase tracking-wider text-[var(--text-dim)] flex items-center gap-2';

  return (
    <div className="w-full h-full flex flex-col lg:flex-row gap-4 animate-fade-in">

      {/* LEFT: CONFIG */}
      <div className="lg:w-[420px] shrink-0 overflow-y-auto space-y-4 lg:pr-1">

        <div className="glass-card p-4 space-y-4">
          <span className={cardHeader}>
            <ImageIcon size={16} className="text-[var(--accent)]" /> {t.benchPageSource}
          </span>

          <label className="w-full flex items-center justify-between p-3 rounded-xl border border-[var(--border)] bg-[var(--bg-card)] hover:border-[var(--accent)] cursor-pointer text-xs transition-all shadow-xs">
            <span className="font-semibold text-[var(--text-soft)] truncate">
              {pageFile ? pageFile.name : t.benchPickPage}
            </span>
            <span className="px-3.5 py-1.5 rounded-lg bg-[var(--accent)] text-white font-bold text-xs shrink-0 shadow-xs">
              {t.browseFiles}
            </span>
            <input
              type="file"
              accept="image/*"
              onChange={(e) => handlePickPage(e.target.files[0])}
              className="hidden"
            />
          </label>

          {pagePreviewUrl && (
            <div className="relative rounded-2xl overflow-hidden border border-[var(--border)] h-40 bg-black/10 group">
              <img src={pagePreviewUrl} alt="Page" className="w-full h-full object-contain" />
              <button
                onClick={() => handlePickPage(null)}
                className="absolute top-2 right-2 p-1.5 rounded-full bg-black/75 text-white hover:bg-rose-600 transition-colors cursor-pointer"
              >
                <X size={14} />
              </button>
            </div>
          )}

          <p className="text-[10px] text-[var(--text-dim)]">{t.benchPageHint}</p>
        </div>

        <div className="glass-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className={cardHeader}>
              <Cpu size={16} className="text-[var(--accent)]" /> {t.benchEngines}
            </span>
            <span className="text-[10px] font-mono font-bold text-[var(--text-dim)]">
              {queueDepth}/{queueMax}
            </span>
          </div>

          {engines.length === 0 ? (
            <p className="text-xs text-[var(--text-dim)] py-2">{t.benchNoEngines}</p>
          ) : (
            <div className="space-y-2">
              {engines.map((eng) => (
                <button
                  key={eng.id}
                  onClick={() => toggleEngine(eng.id)}
                  className={`w-full flex items-center gap-2.5 p-3 rounded-xl text-xs font-bold border transition-all cursor-pointer ${
                    selectedIds.includes(eng.id)
                      ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)] shadow-sm'
                      : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)] bg-[var(--bg-card)]'
                  }`}
                >
                  <HealthDot resident={eng.resident} warm={eng.warm} />
                  <span className="flex-1 text-left truncate">{eng.label}</span>
                  {eng.estimate_mb > 0 && (
                    <span className="text-[10px] font-mono opacity-70 shrink-0">{eng.estimate_mb} MB</span>
                  )}
                </button>
              ))}
            </div>
          )}
        </div>

        {selectedEngines.map((eng) => (
          <ParamsCard
            key={eng.id}
            title={eng.label}
            label={t.benchParams}
            params={eng.params}
            values={paramValues}
            onChange={setParam}
          />
        ))}

        {depthParams.length > 0 && (
          <ParamsCard
            title={t.benchDepth}
            label={t.benchParams}
            params={depthParams}
            values={paramValues}
            onChange={setParam}
          />
        )}

        {anyAcceptsRefs && (
          <div className="glass-card p-4 space-y-3">
            <span className={cardHeader}>
              <Images size={16} className="text-[var(--accent)]" /> {t.benchRefs}
            </span>

            <label className="w-full flex items-center justify-between p-3 rounded-xl border border-[var(--border)] bg-[var(--bg-card)] hover:border-[var(--accent)] cursor-pointer text-xs transition-all shadow-xs">
              <span className="font-semibold text-[var(--text-soft)] truncate">
                {refFiles.length > 0 ? `${refFiles.length} ${t.filesSelected}` : t.selectPages}
              </span>
              <span className="px-3.5 py-1.5 rounded-lg bg-[var(--accent)] text-white font-bold text-xs shrink-0 shadow-xs">
                {t.browseFiles}
              </span>
              <input
                type="file"
                multiple
                accept="image/*"
                onChange={(e) => handlePickRefs(e.target.files)}
                className="hidden"
              />
            </label>

            {refPreviews.length > 0 && (
              <div className="grid grid-cols-3 gap-2">
                {refPreviews.map((url, idx) => (
                  <div
                    key={url}
                    className="relative rounded-lg overflow-hidden border border-[var(--border)] bg-black/20 h-16 group"
                  >
                    <img src={url} alt={`Ref ${idx + 1}`} className="w-full h-full object-cover" />
                    <button
                      onClick={() => removeRef(idx)}
                      className="absolute top-1 right-1 p-1 rounded-full bg-black/75 text-white opacity-0 group-hover:opacity-100 hover:bg-rose-600 transition-all cursor-pointer"
                    >
                      <X size={11} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <p className="text-[10px] text-[var(--text-dim)]">{t.benchRefsHint}</p>
          </div>
        )}

        <button
          onClick={handleRun}
          disabled={!pageFile || selectedIds.length === 0}
          className="w-full py-4 rounded-2xl bg-gradient-to-r from-emerald-600 via-teal-600 to-indigo-600 hover:from-emerald-700 hover:to-indigo-700 text-white font-bold text-sm shadow-xl transition-all flex items-center justify-center gap-2 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <FlaskConical size={18} /> {t.benchRun}
        </button>
      </div>

      {/* RIGHT: COMPARE & RUNS */}
      <div className="flex-1 min-w-0 overflow-y-auto space-y-4">

        {compareResults.length > 0 && (
          <BenchCompare results={compareResults} pageUrl={comparePageUrl} lang={lang} />
        )}

        {compareResults.some((r) => metaCaption(r.meta)) && (
          <div className="glass-card p-4 space-y-1.5">
            {compareResults.map((r) => {
              const caption = metaCaption(r.meta);
              if (!caption) return null;
              return (
                <p key={r.id} className="text-[11px] font-mono text-[var(--text-dim)] truncate" title={caption}>
                  <span className="font-bold text-[var(--text-soft)]">{r.label}</span> — {caption}
                </p>
              );
            })}
          </div>
        )}

        {runs.length === 0 && compareResults.length === 0 && (
          <div className="glass-panel p-8 rounded-2xl flex flex-col items-center justify-center text-center space-y-3 min-h-[300px]">
            <div className="w-16 h-16 rounded-2xl bg-[var(--bg-input)] flex items-center justify-center text-[var(--accent)] border border-[var(--border)] shadow-inner">
              <FlaskConical size={28} />
            </div>
            <h3 className="font-semibold text-lg text-[var(--text-main)]">{t.benchNavTitle}</h3>
            <p className="text-xs text-[var(--text-soft)] max-w-sm">{t.benchEmpty}</p>
          </div>
        )}

        {runs.map((run) => {
          if (run.status === 'done' && run.result) return null;

          const active = ACTIVE_STATUSES.has(run.status);
          return (
            <div key={run.jobId} className="glass-card p-4 space-y-2 animate-fade-in">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  {active && <Loader2 size={16} className="text-[var(--accent)] animate-spin shrink-0" />}
                  <span className="text-sm font-bold text-[var(--text-main)] truncate">{run.engineLabel}</span>
                  <span className={`px-2.5 py-0.5 rounded-full text-[10px] font-bold border shrink-0 ${statusChipClass(run.status)}`}>
                    {statusText(run.status)}
                  </span>
                </div>
                {active && (
                  <button
                    onClick={() => handleCancel(run)}
                    className="px-3 py-1.5 rounded-lg bg-rose-500/10 text-rose-600 hover:bg-rose-600 hover:text-white text-xs font-bold transition-all flex items-center gap-1 cursor-pointer shrink-0"
                  >
                    <X size={13} /> {t.benchCancel}
                  </button>
                )}
              </div>

              {active && (
                <div className="space-y-1">
                  <div className="w-full bg-black/10 dark:bg-white/10 h-2.5 rounded-full overflow-hidden p-0.5 border border-[var(--border)]">
                    <div
                      className="h-full bg-gradient-to-r from-emerald-500 via-teal-500 to-indigo-600 rounded-full transition-all duration-300"
                      style={{ width: `${runPercent(run)}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-soft)]">
                    <span className="truncate">{run.label || statusText(run.status)}</span>
                    <span className="text-[var(--accent)] font-bold shrink-0">{runPercent(run)}%</span>
                  </div>
                </div>
              )}

              {run.status === 'error' && run.error && (
                <p className="text-[11px] font-mono text-rose-600 truncate" title={run.error}>{run.error}</p>
              )}
            </div>
          );
        })}

        <div className="glass-card p-4 space-y-3">
          <span className={cardHeader}>
            <History size={16} className="text-[var(--accent)]" /> {t.benchRecent} ({historyData.length})
          </span>
          <div className="flex gap-2.5 overflow-x-auto pb-1.5">
            {historyData.map((entry, idx) => (
              <img
                key={entry.url || idx}
                src={entry.url}
                alt={`Result ${idx + 1}`}
                onClick={() => handleRecall(entry)}
                onDoubleClick={() => window.open(entry.url, '_blank')}
                title={t.benchSendToCompare}
                className="h-20 w-32 object-cover rounded-xl cursor-pointer shrink-0 border border-[var(--border)] hover:border-[var(--accent)] transition-all"
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
