/** Restoration variant contract for the served v1 catalog and run snapshots. */

export const RESTORATION_WIRE_FIELD = 'restoration_variant';
export const RESTORATION_PIPELINE = 'pipeline_v1';

// Proposal seed is shown only while the backend catalog is unavailable.
export const PROPOSED_VARIANTS = [
  'shipped', 'filter_native', 'filter_off', 'undilated_mask',
  'soft_paste', 'flux_l', 'no_paper_fade', 'flux_l_undilated_nofade', 'raw_flux',
];

export function normalizeVariantList(raw) {
  if (!Array.isArray(raw)) return [];
  const seen = new Set();
  const out = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const key = item.trim().toLowerCase();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(key);
  }
  return out;
}

// Mirrors clean_post.get_restoration_config: '' is unset (server default
// applies, whichever variant that is); unknown names and off-pipeline values
// carry the backend's verbatim params.errors() wording.
export function validateRestorationVariant({ pipeline, variant, knownVariants = PROPOSED_VARIANTS } = {}) {
  const raw = typeof variant === 'string' ? variant.trim() : '';
  if (raw === '') return { ok: true, value: '', unset: true };
  const value = raw.toLowerCase();
  if (pipeline !== RESTORATION_PIPELINE) {
    return { ok: false, value, unset: false, error: "restoration_variant requires pipeline 'pipeline_v1'" };
  }
  const known = normalizeVariantList(knownVariants);
  if (known.length > 0 && !known.includes(value)) {
    return { ok: false, value, unset: false, error: `unknown restoration variant '${raw}'; known: [${known.slice().sort().join(', ')}]` };
  }
  return { ok: true, value, unset: false };
}

// Form fields for the studio endpoint: unknown values are omitted from the
// wire and blocked by readiness, leaving the server authoritative.
export function restorationVariantFormFields({ pipeline, variant, wired, knownVariants } = {}) {
  if (!wired) return {};
  const check = validateRestorationVariant({ pipeline, variant, knownVariants });
  if (!check.ok || check.unset) return {};
  return { [RESTORATION_WIRE_FIELD]: check.value };
}

// Dispatch readiness: a served catalog validates the selected value before
// sending; its known list stays authoritative.
export function restorationVariantReadiness({ pipeline, variant, wired, knownVariants } = {}) {
  if (pipeline !== RESTORATION_PIPELINE || !wired) return { blocks: false, reasons: [] };
  const check = validateRestorationVariant({ pipeline, variant, knownVariants });
  return check.ok
    ? { blocks: false, reasons: [] }
    : { blocks: true, reasons: [check.error] };
}

// Applied profile axes exactly as clean_post records them in
// meta.restoration_profile — verbatim shallow copy, never inventing axes.
export function normalizeAppliedRestorationProfile(meta) {
  const profile = meta && typeof meta === 'object' ? meta.restoration_profile : null;
  if (!profile || typeof profile !== 'object' || Array.isArray(profile)) return null;
  return { ...profile };
}

// Applied variant for requested-vs-applied display; defaulted:true marks
// unset-resolved runs. Nameless profiles are pre-flip runs that genuinely
// shipped — implicit, recorded:false. No profile → null.
export function readAppliedVariant(meta) {
  const profile = normalizeAppliedRestorationProfile(meta);
  if (!profile) return null;
  if (typeof profile.variant === 'string' && profile.variant) {
    return { name: profile.variant.toLowerCase(), recorded: true, defaulted: profile.defaulted === true };
  }
  return { name: 'shipped', recorded: false, defaulted: false };
}

// Parse the served {default, variants:[{key,status,changes}]} contract:
// experimental entries stay selectable but labeled; an absent or
// inconsistent block keeps the control disabled.
export function parseRestorationCatalog(entry) {
  const block = entry && typeof entry === 'object' ? entry.restoration_variants : null;
  const empty = { served: false, defaultVariant: '', variants: [], known: [] };
  if (!block || typeof block !== 'object' || Array.isArray(block) || !Array.isArray(block.variants)) {
    return empty;
  }
  const defaultVariant = typeof block.default === 'string' ? block.default.trim().toLowerCase() : '';
  if (!defaultVariant) return empty;

  const seen = new Set();
  const variants = block.variants
    .filter((variant) => variant && typeof variant === 'object' && !Array.isArray(variant)
      && typeof variant.key === 'string' && variant.key.trim())
    .map((variant) => ({
      key: variant.key.trim().toLowerCase(),
      status: typeof variant.status === 'string' ? variant.status.trim().toLowerCase() : '',
      changes: variant.changes && typeof variant.changes === 'object' && !Array.isArray(variant.changes)
        ? { ...variant.changes }
        : {},
    }))
    .filter((variant) => {
      if (seen.has(variant.key)) return false;
      seen.add(variant.key);
      return true;
    });
  const defaultEntry = variants.find((variant) => variant.key === defaultVariant);
  const validStatuses = variants.every((variant) => (
    variant.status === (variant.key === defaultVariant ? 'default' : 'experimental')
  ));
  if (!defaultEntry || !validStatuses) return empty;

  return {
    served: true,
    defaultVariant,
    variants,
    known: variants.map((variant) => variant.key),
  };
}

/** Backend readiness signal: the served catalog block accompanies the wire field. */
export function restorationWired(catalogEntry) {
  return parseRestorationCatalog(catalogEntry).served;
}
