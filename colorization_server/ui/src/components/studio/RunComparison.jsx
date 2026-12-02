import { useRef, useState } from 'react';
import { ArrowLeft, ArrowLeftRight, Columns2, FlipHorizontal, Maximize2, Minimize2, MoveHorizontal, ZoomIn, ZoomOut } from 'lucide-react';
import { diffRunConfigs } from './stale_detector';
import { describeRun, runVersionDate, runVersionKey, sameRunSource } from './run_versions';

const button = 'inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border)] px-2.5 py-1.5 text-xs font-semibold hover:bg-[var(--bg-input)] focus-visible:ring-2 focus-visible:ring-[var(--accent)] disabled:opacity-40';
const modes = [
  ['side_by_side', 'Side by side', Columns2],
  ['slider', 'Slider', MoveHorizontal],
  ['flip', 'Flip', FlipHorizontal],
];
const zeroPan = { x: 0, y: 0 };

function runLabel(item) {
  const date = runVersionDate(item);
  const id = item?.run?.id;
  return [describeRun(item) || item?.batch || 'Settings unavailable', date ? new Date(date).toLocaleString() : '',
    id ? '#' + id.slice(0, 8) : ''].filter(Boolean).join(' · ');
}

function RunPicker({ side, value, items, anchor, onChange }) {
  const related = items.filter((item) => sameRunSource(item, anchor));
  const other = items.filter((item) => !sameRunSource(item, anchor));
  const options = (runs) => runs.map((item) => (
    <option key={runVersionKey(item)} value={runVersionKey(item)}>
      {item.name} · {runLabel(item)}
    </option>
  ));
  return (
    <label className="min-w-0 flex-1 space-y-1 text-xs font-semibold">
      <span>{side}</span>
      <select className="block w-full truncate rounded-lg border border-[var(--border)] bg-[var(--bg-input)] px-2.5 py-2"
        value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="" disabled>Choose a saved run</option>
        {related.length > 0 && <optgroup label="Versions of this page">{options(related)}</optgroup>}
        {other.length > 0 && <optgroup label="Other or unverified source pages">{options(other)}</optgroup>}
      </select>
    </label>
  );
}

function RunDifferences({ a, b }) {
  const left = a?.run?.submitted || a?.configSnapshot;
  const right = b?.run?.submitted || b?.configSnapshot;
  if (!b) return null;
  const differences = left && right ? diffRunConfigs(
    { ...left, seed: a.run?.seed ?? left.seed },
    { ...right, seed: b.run?.seed ?? right.seed },
  ) : [];
  return (
    <details className="shrink-0 rounded-lg border border-[var(--border)] bg-[var(--bg-panel)] text-xs">
      <summary className="cursor-pointer px-3 py-2 font-semibold">
        {!left || !right ? 'Run settings unavailable for one or both results'
          : differences.length ? 'Settings differences (' + differences.length + ')' : 'No differences in captured settings'}
      </summary>
      {differences.length > 0 && (
        <div className="max-h-40 overflow-auto px-3 pb-2 select-text">
          <table className="w-full table-fixed text-left">
            <thead><tr><th className="w-32">Setting</th><th>A · Left</th><th>B · Right</th></tr></thead>
            <tbody>
              {differences.map(({ field, label, a: leftValue, b: rightValue }) => (
                <tr key={field} className="border-t border-[var(--border)] align-top">
                  <th scope="row" className="py-1 pr-2 font-medium">{label}</th>
                  <td className="whitespace-pre-wrap break-words py-1 pr-2">{leftValue}</td>
                  <td className="whitespace-pre-wrap break-words py-1">{rightValue}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}

export default function RunComparison({ runs, initialA, initialB, onClose }) {
  const [aKey, setA] = useState(runVersionKey(initialA));
  const [bKey, setB] = useState(runVersionKey(initialB));
  const [mode, setMode] = useState('side_by_side');
  const [split, setSplit] = useState(50);
  const [flip, setFlip] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState(zeroPan);
  const [expanded, setExpanded] = useState(false);
  const drag = useRef(null);
  const a = runs.find((item) => runVersionKey(item) === aKey) || initialA;
  const b = runs.find((item) => runVersionKey(item) === bKey) || null;

  function pickA(key) {
    if (key === bKey) setB(aKey);
    setA(key);
  }

  function pickB(key) {
    if (key === aKey) {
      if (!bKey) return;
      setA(bKey);
    }
    setB(key);
  }

  function zoomBy(step) {
    const next = Math.min(4, Math.max(1, zoom + step));
    setZoom(next);
    if (next === 1) setPan(zeroPan);
  }

  function beginPan(event) {
    if (zoom === 1 || event.button !== 0 || event.target.tagName === 'INPUT') return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX - pan.x, y: event.clientY - pan.y };
  }

  function movePan(event) {
    if (drag.current) setPan({ x: event.clientX - drag.current.x, y: event.clientY - drag.current.y });
  }

  function image(item, side) {
    if (!item) return null;
    return <img key={runVersionKey(item)} src={item.url} alt={side + ' result: ' + item.name}
      draggable={false} className="pointer-events-none h-full w-full object-contain"
      style={{ transform: 'translate(' + pan.x + 'px, ' + pan.y + 'px) scale(' + zoom + ')' }} />;
  }

  function panel(item, side) {
    return (
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--bg-panel)]">
        <div className="shrink-0 truncate border-b border-[var(--border)] px-2.5 py-1.5 text-xs font-semibold" title={item ? runLabel(item) : ''}>
          {side} {item && '· ' + item.name}
        </div>
        <div className="flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[var(--bg-input)] text-sm text-[var(--text-soft)]">
          {item ? image(item, side) : 'Choose a run for B'}
        </div>
      </div>
    );
  }

  return (
    <section aria-label="Compare runs" className={'flex min-h-0 flex-1 flex-col gap-2.5 overflow-hidden p-3 text-[var(--text-main)] ' +
      (expanded ? 'fixed inset-0 z-40 bg-[var(--bg-root)]' : '')}
      onKeyDown={(event) => {
        if (expanded && event.key === 'Escape') setExpanded(false);
        if (mode === 'flip' && b && event.code === 'Space' && event.target === event.currentTarget) {
          event.preventDefault();
          setFlip((prev) => !prev);
        }
      }} tabIndex={0}>
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2">
        <h2 className="font-bold">Compare runs</h2>
        <div className="flex gap-1.5">
          <button type="button" className={button} onClick={() => setExpanded(!expanded)}>
            {expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            {expanded ? 'Restore view' : 'Expand view'}
          </button>
          <button type="button" onClick={onClose} className={button}><ArrowLeft size={14} /> Back to page</button>
        </div>
      </header>
      <div className="flex shrink-0 items-end gap-2">
        <RunPicker side="A · Left" value={aKey} items={runs} anchor={a} onChange={pickA} />
        <button type="button" className={button + ' h-9'} disabled={!b}
          onClick={() => { setA(bKey); setB(aKey); }} aria-label="Swap A and B" title="Swap A and B">
          <ArrowLeftRight size={15} />
        </button>
        <RunPicker side="B · Right" value={bKey} items={runs.filter((item) => b || runVersionKey(item) !== aKey)}
          anchor={a} onChange={pickB} />
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-1.5">
        <div role="group" aria-label="Comparison view" className="flex gap-1">
          {modes.map(([value, label, Icon]) => (
            <button type="button" key={value} aria-pressed={mode === value}
              disabled={!b && value !== 'side_by_side'}
              className={button + (mode === value ? ' bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)]' : '')}
              onClick={() => setMode(value)}><Icon size={13} />{label}</button>
          ))}
        </div>
        <div role="group" aria-label="Shared zoom" className="ml-auto flex gap-1">
          <button type="button" className={button} disabled={zoom === 1} aria-label="Zoom out" onClick={() => zoomBy(-0.25)}><ZoomOut size={15} /></button>
          <button type="button" className={button} aria-label="Reset zoom and pan" onClick={() => { setZoom(1); setPan(zeroPan); }}>{Math.round(zoom * 100)}%</button>
          <button type="button" className={button} disabled={zoom === 4} aria-label="Zoom in" onClick={() => zoomBy(0.25)}><ZoomIn size={15} /></button>
        </div>
      </div>
      {b && !sameRunSource(a, b) && (
        <p className="shrink-0 text-xs text-[var(--text-soft)]">These results have different or unverified source pages.</p>
      )}
      <div className={'relative flex min-h-0 flex-1 gap-2 overflow-hidden rounded-xl ' + (zoom > 1 ? 'touch-none cursor-grab active:cursor-grabbing' : '')}
        onPointerDown={beginPan} onPointerMove={movePan}
        onLostPointerCapture={() => { drag.current = null; }}>
        {!b || mode === 'side_by_side' ? <>{panel(a, 'A')}{panel(b, 'B')}</>
          : mode === 'slider' ? (
            <div className="relative h-full w-full overflow-hidden border border-[var(--border)] bg-[var(--bg-input)]">
              <div className="absolute inset-0">{image(b, 'B')}</div>
              <div className="absolute inset-0 bg-[var(--bg-input)]" style={{ clipPath: 'inset(0 ' + (100 - split) + '% 0 0)' }}>{image(a, 'A')}</div>
              <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 border-l-2 border-[var(--accent)]" style={{ left: split + '%' }} />
              <span className="absolute left-2 top-2 rounded bg-black/75 px-2 text-xs text-white">A</span>
              <span className="absolute right-2 top-2 rounded bg-black/75 px-2 text-xs text-white">B</span>
              <input type="range" min="0" max="100" value={split} aria-label="Comparison split"
                className="absolute bottom-3 left-[15%] w-[70%] accent-[var(--accent)]"
                onChange={(event) => setSplit(Number(event.target.value))} />
            </div>
          ) : (
            <>
              {panel(flip ? a : b, flip ? 'A' : 'B')}
              <button type="button" className={button + ' absolute bottom-3 right-3 bg-[var(--bg-panel)]'}
                onClick={() => setFlip((prev) => !prev)}>Show {flip ? 'B' : 'A'}</button>
            </>
          )}
      </div>
      <RunDifferences a={a} b={b} />
    </section>
  );
}
