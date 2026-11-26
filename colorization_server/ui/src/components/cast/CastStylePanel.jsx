import React from 'react';
import { findCharacter, groupSwatchesByLabel, resolveAvailability } from './cast_catalog.js';
import { rgbToHex } from './hint_contracts.js';

const DEFAULT_LABELS = {
  title: 'Cast & Style',
  noBank: 'No character bank available',
  emptyBank: 'Character bank is empty',
  refs: 'refs',
  locked: 'locked',
  needsReview: 'needs review',
  uncertain: 'uncertain regions',
  unavailable: 'Unavailable',
  selectSwatch: 'Click a swatch to use it as the paint color for new hint dots.',
};

function swatchFill(swatch) {
  const hex = typeof swatch.hex === 'string' && swatch.hex ? swatch.hex : '';
  return hex || rgbToHex(swatch.rgb);
}

/**
 * Cast & Style panel over the v3 CharacterBank payload. Swatches come from the
 * bank verbatim; availability is reported from what the backend actually sent.
 */
export default function CastStylePanel({
  bank = null,
  pageAnalysis = null,
  capabilities = null,
  selectedCharacterId = null,
  onSelectCharacter = () => {},
  selectedSwatchId = null,
  onSelectSwatch = () => {},
  readOnly = false,
  labels = {},
}) {
  const t = { ...DEFAULT_LABELS, ...labels };
  const availability = resolveAvailability({ bank, pageAnalysis, capabilities });
  const selected = findCharacter(bank, selectedCharacterId);

  return (
    <section className="flex flex-col gap-3" data-testid="cast-style-panel">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-200">{t.title}</h3>
        {availability.needsReview && (
          <span
            className="rounded bg-amber-900/40 px-2 py-0.5 text-xs text-amber-400"
            data-testid="cast-needs-review"
          >
            {t.needsReview}: {availability.uncertainCount} {t.uncertain}
          </span>
        )}
      </div>

      {availability.unavailable.length > 0 && (
        <ul className="rounded-lg border border-neutral-700 p-2 text-xs text-neutral-400" data-testid="cast-unavailable">
          {availability.unavailable.map((item) => (
            <li key={`${item.feature}`}>
              <span className="text-neutral-300">{item.feature}</span>: {item.reason}
            </li>
          ))}
        </ul>
      )}

      {availability.bankReady && (
        <ul className="flex flex-col gap-2" data-testid="cast-characters">
          {(bank.characters || []).map((c) => (
            <li key={c.character_id || c.name}>
              <button
                type="button"
                disabled={readOnly}
                onClick={() => onSelectCharacter(c.character_id)}
                className={`w-full rounded-lg border p-2 text-left text-xs transition ${
                  c.character_id === selectedCharacterId
                    ? 'border-neutral-400 bg-neutral-800'
                    : 'border-neutral-700 hover:bg-neutral-900'
                } disabled:opacity-60`}
                data-testid={`cast-character-${c.character_id}`}
              >
                <span className="flex items-center justify-between">
                  <span className="font-medium text-neutral-200">{c.name || c.character_id}</span>
                  <span className="text-neutral-500">
                    {c.refs} {t.refs}
                    {c.locked ? ` · ${t.locked}` : ''}
                  </span>
                </span>
                {c.notes && <span className="mt-0.5 block text-neutral-500">{c.notes}</span>}
                <span className="mt-1.5 flex flex-col gap-1">
                  {groupSwatchesByLabel(c).map(({ label, swatches }) => (
                    <span key={label || 'default'} className="flex items-center gap-1">
                      <span className="w-16 shrink-0 text-neutral-500">{label}</span>
                      {swatches.map((s) => (
                        <span
                          key={s.swatch_id || swatchFill(s)}
                          role="button"
                          tabIndex={0}
                          title={`${label} ${swatchFill(s)} (w=${s.weight})`}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectSwatch({ characterId: c.character_id, swatch: s });
                            onSelectCharacter(c.character_id);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.stopPropagation();
                              onSelectSwatch({ characterId: c.character_id, swatch: s });
                              onSelectCharacter(c.character_id);
                            }
                          }}
                          className={`inline-block h-5 w-5 rounded border ${
                            s.swatch_id === selectedSwatchId ? 'border-white' : 'border-neutral-600'
                          }`}
                          style={{ backgroundColor: swatchFill(s) }}
                          data-testid={`cast-swatch-${s.swatch_id}`}
                        />
                      ))}
                    </span>
                  ))}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}

      {selected && (
        <p className="text-xs text-neutral-500">{t.selectSwatch}</p>
      )}
    </section>
  );
}
