import React from 'react';
import { FlaskConical } from 'lucide-react';
import {
  parseRestorationCatalog, PROPOSED_VARIANTS, readAppliedVariant,
} from './restoration_variant.js';

const DEFAULT_LABELS = {
  title: 'Restoration Variant',
  live: 'LIVE CATALOG',
  unavailable: 'CATALOG UNVERIFIED',
  defaultOption: 'Use backend default',
  noCatalog: 'The backend restoration catalog is unavailable. Selection is disabled until supported options are served.',
  experimental: 'Experimental variant; no quality claim is made. The backend default applies only while the select is unset.',
  noAppliedProfile: 'No restoration profile was recorded for the selected result.',
  noSelectedRun: 'The applied profile will appear after a result is selected.',
};

function describeChanges(changes) {
  return Object.entries(changes || {}).map(([key, value]) => `${key}: ${String(value)}`).join(', ');
}

export default function RestorationVariantControls({
  catalogEntry = null,
  value = '',
  onChange = () => {},
  appliedProfile = null,
  hasSelectedRun = false,
  labels = {},
}) {
  const t = { ...DEFAULT_LABELS, ...labels };
  const catalog = parseRestorationCatalog(catalogEntry);
  const options = catalog.served
    ? catalog.variants
    : PROPOSED_VARIANTS.map((key) => ({ key, status: 'planned', changes: {} }));
  const selectedKey = value === catalog.defaultVariant ? '' : value;
  const selectedOption = options.find((option) => option.key === selectedKey);
  const selectedRunVariant = hasSelectedRun
    ? readAppliedVariant({ restoration_profile: appliedProfile })
    : null;
  const placeholder = catalog.served
    ? `${t.defaultOption} (${catalog.defaultVariant})`
    : `${t.defaultOption} (unknown — catalog unavailable)`;

  return (
    <div
      className="p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border)] space-y-2"
      data-testid="restoration-variant-card"
    >
      <div className="flex items-center justify-between">
        <label
          htmlFor="restoration-variant-select"
          className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]"
        >
          <FlaskConical size={12} className="text-[var(--accent)]" />
          <span>{t.title}</span>
        </label>
        <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-bold ${catalog.served
          ? 'bg-sky-500/15 text-sky-400'
          : 'bg-amber-500/15 text-amber-500'}`}
        >
          {catalog.served ? t.live : t.unavailable}
        </span>
      </div>

      <select
        id="restoration-variant-select"
        value={selectedKey}
        onChange={(event) => onChange(event.target.value)}
        disabled={!catalog.served}
        data-testid="restoration-variant-select"
        className="w-full px-2.5 py-1.5 rounded-xl text-xs bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)] font-semibold disabled:opacity-60 disabled:cursor-not-allowed"
      >
        <option value="">{placeholder}</option>
        {options.filter((option) => option.key !== catalog.defaultVariant).map((option) => (
          <option
            key={option.key}
            value={option.key}
            title={describeChanges(option.changes) || undefined}
          >
            {option.key} — {option.status}
          </option>
        ))}
      </select>

      {!catalog.served && (
        <p className="text-[10px] text-amber-500 leading-snug" data-testid="restoration-catalog-unavailable">
          {t.noCatalog}
        </p>
      )}
      {catalog.served && selectedOption?.status === 'experimental' && (
        <p className="text-[10px] text-[var(--text-soft)] leading-snug" data-testid="restoration-experimental">
          {t.experimental}
        </p>
      )}

      <p className="text-[10px] text-[var(--text-soft)] leading-snug" data-testid="restoration-applied">
        {selectedRunVariant
          ? `Selected result applied: ${selectedRunVariant.name}${selectedRunVariant.defaulted
            ? ' (backend default)'
            : selectedRunVariant.recorded ? '' : ' (inferred from recorded axes)'}`
          : (hasSelectedRun ? t.noAppliedProfile : t.noSelectedRun)}
      </p>
    </div>
  );
}
