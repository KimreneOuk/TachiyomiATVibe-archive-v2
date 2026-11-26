import React from 'react';
import {
  STRENGTH_MODES, effectiveRows, isSpecComplete,
  parseStrength, pipelineGateState, rejectedControlList, strengthToSpec, validateSpec,
} from './v2_sampling.js';

const DEFAULT_LABELS = {
  title: 'V2 Sampling (experimental)',
  gated: 'Pipeline gated',
  noCaps: 'Sampling capabilities unavailable — controls disabled',
  noChoice: 'No sampling choice — v2 requires an explicit choice until baselines exist',
  evaluations: 'Evaluations',
  strength: 'Strength mode',
  gridBackbone: 'Backbone steps',
  sigmaValue: 'Start sigma',
  draftChroma: 'Draft chroma',
  validation: 'Validation',
  ready: 'Spec complete and within the advertised envelope',
  rejected: 'Controls intentionally not offered',
  effective: 'Applied in run (authoritative)',
  noEffective: 'No v2 run applied yet',
  requested: 'Requested',
  mismatch: 'requested evaluations ≠ applied',
  conditioning: 'Conditioning evidence',
};

function StrengthSelect({ value, disabled, onChange, labels: t }) {
  let current = 'custom';
  try {
    current = parseStrength(value).mode;
  } catch {
    current = '';
  }
  return (
    <label className="flex items-center gap-2 text-xs" data-testid="v2-strength-select">
      <span className="w-28 shrink-0 text-neutral-400">{t.strength}</span>
      <select
        disabled={disabled}
        value={current}
        onChange={(e) => onChange(e.target.value)}
        className="rounded border border-neutral-700 bg-neutral-900 px-1 py-0.5"
      >
        <option value="">— choose —</option>
        {STRENGTH_MODES.map((m) => <option key={m} value={m}>{m}</option>)}
        {current && !STRENGTH_MODES.includes(current) && <option value={current}>{current}</option>}
      </select>
    </label>
  );
}

/**
 * Isolated V2 sampling controls. Bounds, mode notes and rejected controls all
 * render verbatim from the backend capability block; nothing is hardcoded, and
 * the pipeline gate (available=false) disables every control.
 */
export default function V2SamplingControls({
  catalogEntry = null,
  spec = null,
  onSpecChange = () => {},
  effective = null,
  labels = {},
}) {
  const t = { ...DEFAULT_LABELS, ...labels };
  const gate = pipelineGateState(catalogEntry);
  const caps = gate.samplingCapabilities;
  const disabled = !gate.available || !caps;
  const validation = caps ? validateSpec(spec, caps) : { valid: false, errors: [] };
  const complete = isSpecComplete(spec);
  const rows = effectiveRows(effective);
  const rejected = rejectedControlList(caps);
  const integrCaps = caps ? caps.integration : {};

  let strengthSel = { mode: '', payload: null };
  if (spec && spec.strength) {
    try {
      strengthSel = parseStrength(spec.strength);
    } catch {
      strengthSel = { mode: 'invalid', payload: null };
    }
  }

  const setField = (patch) => onSpecChange({ ...spec, ...patch });
  const setStrength = (mode, payload) => {
    if (!mode) return setField({ strength: '' });
    if ((mode === 'native_grid' || mode === 'sigma') && (payload === null || payload === undefined || payload === '')) {
      return setField({ strength: '' });
    }
    return setField({ strength: strengthToSpec(mode, payload) });
  };

  const [minEval, maxEval] = caps ? caps.refine.evaluationsBounds : [1, 4];
  const [, maxBackbone] = caps ? caps.refine.backboneBounds : [2, 8];
  const gridChoices = [];
  const evalRaw = spec ? spec.evaluations : null;
  if (caps && evalRaw !== null && evalRaw !== undefined && evalRaw !== '' && Number.isInteger(Number(evalRaw))) {
    for (let b = Number(evalRaw) + 1; b <= maxBackbone; b += 1) gridChoices.push(b);
  }
  const modeNote = caps && STRENGTH_MODES.includes(strengthSel.mode)
    ? caps.refine.strengthModes[strengthSel.mode] : '';

  return (
    <section className="flex flex-col gap-3 rounded-lg border border-neutral-700 p-3" data-testid="v2-sampling-controls">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-semibold text-neutral-200">{t.title}</h3>
        {gate.experimental && (
          <span className="rounded bg-amber-900/40 px-2 py-0.5 text-xs text-amber-400" data-testid="v2-experimental-badge">experimental</span>
        )}
        <span
          className={`rounded px-2 py-0.5 text-xs ${gate.available ? 'bg-emerald-900/40 text-emerald-400' : 'bg-neutral-800 text-neutral-400'}`}
          data-testid="v2-availability-badge"
        >
          {gate.available ? 'available' : t.gated}
        </span>
      </div>

      {!gate.available && (
        <p className="rounded border border-neutral-700 p-2 text-xs text-neutral-400" data-testid="v2-gated-banner">
          {gate.reason || t.gated}
        </p>
      )}
      {!caps && (
        <p className="text-xs text-neutral-400" data-testid="v2-no-caps">{t.noCaps}</p>
      )}

      {caps && (
        <p className="text-xs text-neutral-500">
          {`evaluations ${caps.refine.evaluationsNote ? `— ${caps.refine.evaluationsNote}` : `bounds ${minEval}..${maxEval}`}`}
        </p>
      )}

      <div className="flex flex-col gap-2 text-xs">
        <label className="flex items-center gap-2" data-testid="v2-evaluations-input">
          <span className="w-28 shrink-0 text-neutral-400">{t.evaluations}</span>
          <input
            type="number"
            min={minEval}
            max={maxEval}
            step={1}
            disabled={disabled}
            value={spec && spec.evaluations !== undefined && spec.evaluations !== null ? spec.evaluations : ''}
            onChange={(e) => setField({ evaluations: e.target.value === '' ? null : Number(e.target.value) })}
            className="w-20 rounded border border-neutral-700 bg-neutral-900 px-1 py-0.5"
          />
          <span className="text-neutral-600">{caps ? `advertised ${minEval}..${maxEval}` : ''}</span>
        </label>

        <StrengthSelect
          value={spec ? spec.strength : ''}
          disabled={disabled}
          onChange={(mode) => setStrength(mode, null)}
          labels={t}
        />

        {strengthSel.mode === 'native_grid' && (
          <label className="flex items-center gap-2" data-testid="v2-grid-backbone">
            <span className="w-28 shrink-0 text-neutral-400">{t.gridBackbone}</span>
            <select
              disabled={disabled}
              value={strengthSel.payload !== null ? String(strengthSel.payload) : ''}
              onChange={(e) => setStrength('native_grid', e.target.value === '' ? null : Number(e.target.value))}
              className="rounded border border-neutral-700 bg-neutral-900 px-1 py-0.5"
            >
              <option value="">— choose —</option>
              {gridChoices.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
            <span className="text-neutral-600">{caps && evalRaw !== null && evalRaw !== undefined && evalRaw !== '' ? `${Number(evalRaw) + 1}..${maxBackbone}` : ''}</span>
          </label>
        )}

        {strengthSel.mode === 'sigma' && (
          <label className="flex items-center gap-2" data-testid="v2-sigma-input">
            <span className="w-28 shrink-0 text-neutral-400">{t.sigmaValue}</span>
            <input
              type="number"
              min={0.001}
              max={1}
              step={0.01}
              disabled={disabled}
              value={strengthSel.payload !== null ? strengthSel.payload : ''}
              onChange={(e) => setStrength('sigma', e.target.value === '' ? null : Number(e.target.value))}
              className="w-20 rounded border border-neutral-700 bg-neutral-900 px-1 py-0.5"
            />
            <span className="text-neutral-600">(0.0, 1.0]</span>
          </label>
        )}

        {strengthSel.mode === 'sigma' && integrCaps.manual_sigmas_requires && (
          <p className="text-xs text-amber-500">{integrCaps.manual_sigmas_requires}</p>
        )}

        <label className="flex items-center gap-2" data-testid="v2-draft-chroma-input">
          <span className="w-28 shrink-0 text-neutral-400">{t.draftChroma}</span>
          <input
            type="number"
            min={0}
            max={1}
            step={0.01}
            disabled={disabled}
            value={spec && spec.draft_chroma !== undefined && spec.draft_chroma !== null ? spec.draft_chroma : ''}
            onChange={(e) => setField({ draft_chroma: e.target.value === '' ? null : Number(e.target.value) })}
            className="w-20 rounded border border-neutral-700 bg-neutral-900 px-1 py-0.5"
          />
          <span className="text-neutral-600">0.0–1.0</span>
        </label>
      </div>

      {modeNote && (
        <p className="rounded border border-neutral-800 p-2 text-xs text-neutral-400" data-testid="v2-mode-note">
          {modeNote}
        </p>
      )}
      {caps && caps.refine.defaultsNote && (
        <p className="text-xs text-neutral-500">{caps.refine.defaultsNote}</p>
      )}
      {!complete && !disabled && (
        <p className="text-xs text-neutral-500" data-testid="v2-incomplete">{t.noChoice}</p>
      )}

      {caps && (spec || validation.errors.length > 0) && (
        <div data-testid="v2-validation">
          {validation.valid ? (
            <p className="text-xs text-emerald-500">{t.ready}</p>
          ) : (
            <ul className="text-xs text-red-400">
              {validation.errors.map((err) => <li key={err}>{err}</li>)}
            </ul>
          )}
        </div>
      )}

      {rejected.length > 0 && (
        <details data-testid="v2-rejected-controls">
          <summary className="cursor-pointer text-xs text-neutral-500">{t.rejected}</summary>
          <ul className="mt-1 text-xs text-neutral-500">
            {rejected.map((r) => (
              <li key={r.name}><span className="text-neutral-400">{r.name}</span>: {r.reason}</li>
            ))}
          </ul>
        </details>
      )}

      {caps && caps.refine.conditioningEvidence && (
        <details>
          <summary className="cursor-pointer text-xs text-neutral-500">{t.conditioning}</summary>
          <p className="mt-1 text-xs text-neutral-500">{caps.refine.conditioningEvidence}</p>
        </details>
      )}

      <div data-testid="v2-effective">
        {rows ? (
          <div className="rounded border border-neutral-800 p-2">
            <p className="text-xs font-medium text-neutral-300">{t.effective}</p>
            {rows.requestedStrength !== undefined && (
              <p className="text-xs text-neutral-500">
                {t.requested}: {rows.requestedStrength}
                {rows.requestedDraftChroma !== undefined ? ` · draft_chroma ${rows.requestedDraftChroma}` : ''}
              </p>
            )}
            {rows.evaluationsMismatch && (
              <p className="text-xs text-amber-500">{t.mismatch}</p>
            )}
            <ul className="mt-1 text-xs text-neutral-400">
              {rows.rows.map((row) => (
                <li key={row.key}>
                  <span className="text-neutral-500">{row.label}</span>: {row.value}
                  {row.experimental && <span className="ml-1 text-amber-400">(experimental)</span>}
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <p className="text-xs text-neutral-500">{t.noEffective}</p>
        )}
      </div>
    </section>
  );
}
