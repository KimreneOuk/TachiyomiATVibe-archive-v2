import React, { useRef, useState } from 'react';
import {
  canAddDots, dotKey, hexToRgb, normalizeHintSet, rgbToHex,
} from './hint_contracts.js';
import { addDot, deleteDot, moveDot, setDotEnabled, updateDot, makeLocalKeyFactory, summarizeHintSet } from './hint_state.js';
import { hitTestDot, pointerToNormalized } from './hint_overlay_math.js';

const DEFAULT_LABELS = {
  title: 'Hint Dots',
  unavailable: 'No hint set available',
  noDims: 'Page dimensions unknown — add is disabled',
  readOnly: 'Read-only',
  empty: 'No hints. Click the page to add a dot.',
  active: 'Active',
  disabled: 'Disabled',
  delete: 'Delete',
  patch: 'Patch',
  label: 'Label',
  color: 'Color',
  userAdded: 'added by you',
  userEdited: 'edited by you',
  locked: 'locked',
};

function dotBadge(dot, labels) {
  if (dot.source === 'user_added') return labels.userAdded;
  if (dot.source === 'user_edited') return labels.userEdited;
  return null;
}

/**
 * Self-contained editable hint-dot overlay. Data comes in exclusively via the
 * canonical HintSet prop; every edit is emitted through onHintSetChange as a
 * new canonical state. It never simulates detection or fakes diagnostics.
 */
export default function HintDotsEditor({
  imageUrl = null,
  hintSet = null,
  unavailableReason = '',
  onHintSetChange = () => {},
  activeColor = [200, 60, 60],
  activePatch,
  activeLabel = null,
  activeCharacterId = null,
  selectedKey = null,
  onSelectDot = () => {},
  readOnly = false,
  labels = {},
}) {
  const t = { ...DEFAULT_LABELS, ...labels };
  const containerRef = useRef(null);
  const localKeyRef = useRef(makeLocalKeyFactory());
  const [drag, setDrag] = useState(null);
  const state = hintSet ? normalizeHintSet(hintSet) : null;
  const summary = state ? summarizeHintSet(state) : null;
  const editable = !readOnly && state && canAddDots(state);

  const rect = () => {
    const el = containerRef.current;
    return el ? el.getBoundingClientRect() : null;
  };

  const emit = (next) => onHintSetChange(next);

  const handleBackgroundPointerDown = (e) => {
    if (!editable) return;
    const r = rect();
    if (!r) return;
    const { x, y } = pointerToNormalized(e.clientX, e.clientY, r);
    const hit = hitTestDot(e.clientX - r.left, e.clientY - r.top, state.points, r, state.page_w);
    if (hit) {
      onSelectDot(hit);
      return;
    }
    const key = localKeyRef.current();
    emit(addDot(state, {
      x, y, rgb: activeColor,
      patch: activePatch !== undefined ? activePatch : undefined,
      label: activeLabel, character_id: activeCharacterId, localKey: key,
    }));
    onSelectDot(key);
  };

  const handleDotPointerDown = (e, dot) => {
    e.stopPropagation();
    const key = dotKey(dot);
    onSelectDot(key);
    if (!editable || dot.locked) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setDrag({ key, start: { x: dot.x, y: dot.y }, moved: false });
  };

  const handlePointerMove = (e) => {
    if (!drag) return;
    const r = rect();
    if (!r) return;
    const { x, y } = pointerToNormalized(e.clientX, e.clientY, r);
    setDrag((d) => ({ ...d, pos: { x, y }, moved: true }));
  };

  const handlePointerUp = () => {
    if (!drag) return;
    const { key, moved, pos } = drag;
    setDrag(null);
    if (moved && pos) emit(moveDot(state, key, pos.x, pos.y));
  };

  const selected = state && selectedKey
    ? state.points.find((d) => dotKey(d) === selectedKey)
    : null;

  if (!state) {
    return (
      <div className="rounded-lg border border-neutral-700 p-4 text-sm text-neutral-400" data-testid="hint-dots-unavailable">
        <span className="font-medium text-neutral-300">{t.title}: </span>
        {unavailableReason || t.unavailable}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2" data-testid="hint-dots-editor">
      <div className="flex items-center justify-between text-xs text-neutral-400">
        <span className="font-medium text-neutral-200">
          {t.title} — {summary.active}/{summary.total} {t.active}
          {summary.disabled > 0 ? ` · ${summary.disabled} ${t.disabled}` : ''}
          {readOnly ? ` · ${t.readOnly}` : ''}
        </span>
        <span>{`rev ${state.revision}`}</span>
      </div>

      <div
        ref={containerRef}
        className="relative w-full select-none overflow-hidden rounded-lg border border-neutral-700 bg-neutral-950"
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        {imageUrl ? (
          <img src={imageUrl} alt="" className="block max-h-[70vh] w-full object-contain" draggable={false} />
        ) : (
          <div className="flex h-64 items-center justify-center text-sm text-neutral-600">no image</div>
        )}
        <svg
          className="absolute inset-0 h-full w-full"
          onPointerDown={handleBackgroundPointerDown}
          data-testid="hint-dots-overlay"
        >
          {state.points.map((dot) => {
            const key = dotKey(dot);
            const isDragged = drag && drag.key === key && drag.pos;
            const cx = `${(isDragged ? drag.pos.x : dot.x) * 100}%`;
            const cy = `${(isDragged ? drag.pos.y : dot.y) * 100}%`;
            const r = Math.max(4, dot.patch / 4 * (containerRef.current
              ? containerRef.current.clientWidth / (state.page_w || 1) : 1));
            const [cr, cg, cb] = dot.rgb;
            return (
              <circle
                key={key}
                cx={cx}
                cy={cy}
                r={r}
                fill={`rgb(${cr},${cg},${cb})`}
                stroke={key === selectedKey ? '#fff' : 'rgba(255,255,255,0.6)'}
                strokeWidth={key === selectedKey ? 3 : 1}
                fillOpacity={dot.enabled ? 0.9 : 0.25}
                style={{ cursor: editable ? 'grab' : 'default' }}
                onPointerDown={(e) => handleDotPointerDown(e, dot)}
                data-testid={`hint-dot-${key}`}
              />
            );
          })}
        </svg>
      </div>

      {!canAddDots(state) && <p className="text-xs text-amber-500">{t.noDims}</p>}
      {state.points.length === 0 && <p className="text-xs text-neutral-500">{t.empty}</p>}

      {selected && (
        <SelectedDotControls
          dot={selected}
          labels={t}
          onToggleEnabled={() => emit(setDotEnabled(state, dotKey(selected), !selected.enabled))}
          onDelete={() => {
            emit(deleteDot(state, dotKey(selected)));
            onSelectDot(null);
          }}
          onPatchChange={(patch) => emit(updateDot(state, dotKey(selected), { patch }))}
          onColorChange={(hex) => {
            const rgb = hexToRgb(hex);
            if (rgb) emit(updateDot(state, dotKey(selected), { rgb }));
          }}
          onLabelChange={(label) => emit(updateDot(state, dotKey(selected), { label }))}
          readOnly={readOnly}
        />
      )}
    </div>
  );
}

function SelectedDotControls({ dot, labels: t, onToggleEnabled, onDelete, onPatchChange, onColorChange, onLabelChange, readOnly }) {
  const badge = dotBadge(dot, t);
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-neutral-700 p-2 text-xs" data-testid="hint-dot-controls">
      <span className="font-medium text-neutral-200">{dot.label || t.label}</span>
      {badge && <span className="text-neutral-500">({badge})</span>}
      {dot.locked && <span className="text-neutral-500">· {t.locked}</span>}
      <button
        type="button"
        disabled={readOnly}
        onClick={onToggleEnabled}
        className="rounded border border-neutral-600 px-2 py-0.5 hover:bg-neutral-800 disabled:opacity-40"
      >
        {dot.enabled ? t.disabled : t.active}
      </button>
      <label className="flex items-center gap-1">
        {t.patch}
        <input
          type="number"
          min={1}
          max={256}
          disabled={readOnly}
          value={dot.patch}
          onChange={(e) => onPatchChange(Number(e.target.value))}
          className="w-14 rounded border border-neutral-700 bg-neutral-900 px-1"
        />
      </label>
      <label className="flex items-center gap-1">
        {t.color}
        <input
          type="color"
          disabled={readOnly}
          value={rgbToHex(dot.rgb)}
          onChange={(e) => onColorChange(e.target.value)}
          className="h-6 w-8"
        />
      </label>
      <input
        type="text"
        disabled={readOnly}
        value={dot.label || ''}
        placeholder={t.label}
        onChange={(e) => onLabelChange(e.target.value)}
        className="w-28 rounded border border-neutral-700 bg-neutral-900 px-1"
      />
      <button
        type="button"
        disabled={readOnly}
        onClick={onDelete}
        className="ml-auto rounded border border-red-800 px-2 py-0.5 text-red-400 hover:bg-red-950 disabled:opacity-40"
      >
        {t.delete}
      </button>
    </div>
  );
}

