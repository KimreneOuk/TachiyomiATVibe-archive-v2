/**
 * Normalization and honest-availability helpers over the v3 backend
 * CharacterBank / PageAnalysis payloads. Values pass through verbatim;
 * missing fields surface as explicit unavailable reasons, never guesses.
 */

export function normalizeBank(bank) {
  if (!bank || typeof bank !== 'object') return null;
  const characters = Array.isArray(bank.characters)
    ? bank.characters.filter((c) => c && typeof c === 'object').map((c) => ({
      character_id: typeof c.character_id === 'string' && c.character_id ? c.character_id : '',
      name: typeof c.name === 'string' ? c.name : '',
      refs: Number(c.refs) || 0,
      swatches: Array.isArray(c.swatches)
        ? c.swatches.filter((s) => s && typeof s === 'object').map((s) => ({
          swatch_id: typeof s.swatch_id === 'string' ? s.swatch_id : '',
          rgb: Array.isArray(s.rgb) ? s.rgb : [],
          hex: typeof s.hex === 'string' ? s.hex : '',
          weight: Number(s.weight) || 0,
          label: typeof s.label === 'string' ? s.label : '',
        }))
        : [],
      aliases: Array.isArray(c.aliases) ? c.aliases.filter((a) => typeof a === 'string') : [],
      locked: Boolean(c.locked),
      notes: typeof c.notes === 'string' ? c.notes : '',
    }))
    : [];
  return {
    bank_id: typeof bank.bank_id === 'string' ? bank.bank_id : '',
    scope: typeof bank.scope === 'string' ? bank.scope : '',
    revision: Math.max(1, Math.round(Number(bank.revision) || 1)),
    embedder_id: typeof bank.embedder_id === 'string' ? bank.embedder_id : '',
    characters,
  };
}

export function findCharacter(bank, characterId) {
  const b = normalizeBank(bank);
  if (!b || !characterId) return null;
  return b.characters.find((c) => c.character_id === characterId) || null;
}

function luminance(rgb) {
  const [r, g, b] = [Number(rgb[0]) || 0, Number(rgb[1]) || 0, Number(rgb[2]) || 0];
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/** Group a character's swatches by label, each list darkest-first (backend swatches_for_label order). */
export function groupSwatchesByLabel(character) {
  const c = character && typeof character === 'object' ? character : { swatches: [] };
  const byLabel = new Map();
  for (const s of Array.isArray(c.swatches) ? c.swatches : []) {
    const label = s.label || '';
    if (!byLabel.has(label)) byLabel.set(label, []);
    byLabel.get(label).push(s);
  }
  return [...byLabel.entries()].map(([label, swatches]) => ({
    label,
    swatches: [...swatches].sort((a, b) => luminance(a.rgb) - luminance(b.rgb)),
  }));
}

export function normalizePageAnalysis(analysis) {
  if (!analysis || typeof analysis !== 'object') return null;
  const regions = Array.isArray(analysis.regions) ? analysis.regions : [];
  const uncertainIds = Array.isArray(analysis.uncertain_region_ids)
    ? analysis.uncertain_region_ids
    : regions.filter((r) => r && r.uncertain).map((r) => r.region_id).filter(Boolean);
  return {
    detector: typeof analysis.detector === 'string' ? analysis.detector : '',
    page_w: Math.round(Number(analysis.page_w) || 0),
    page_h: Math.round(Number(analysis.page_h) || 0),
    regions,
    uncertain_region_ids: uncertainIds,
    needs_review: Boolean(analysis.needs_review),
    unavailable: analysis.unavailable && typeof analysis.unavailable === 'object'
      ? { ...analysis.unavailable }
      : {},
  };
}

/**
 * Judge only AdapterCapabilities-shaped entries out of a capabilities payload
 * (detector/embedder/classifier); informational probes like the hardware dict
 * carry no availability markers and are never judged.
 */
export function capabilityIssues(capabilities) {
  const unavailable = [];
  const warnings = [];
  const capEntries = Array.isArray(capabilities)
    ? capabilities.map((c) => [c && c.id, c])
    : Object.entries(capabilities && typeof capabilities === 'object' ? capabilities : {});
  for (const [id, cap] of capEntries) {
    if (!cap || typeof cap !== 'object') continue;
    const isCapability = 'available' in cap || 'unavailable_reason' in cap
      || 'adapter_id' in cap || 'role' in cap;
    if (!isCapability) continue; // informational probe (e.g. hardware), not judgeable
    if (cap.available === false) {
      unavailable.push({ feature: String(id), reason: String(cap.unavailable_reason || 'unavailable') });
    } else if (cap.available === undefined) {
      warnings.push({ feature: String(id), reason: 'capability availability unknown' });
    }
  }
  return { unavailable, warnings };
}

/**
 * Honest availability summary across bank, page analysis and detector
 * capabilities. Reasons are passed through verbatim for UI display.
 */
export function resolveAvailability({ bank, pageAnalysis, capabilities } = {}) {
  const b = normalizeBank(bank);
  const pa = normalizePageAnalysis(pageAnalysis);
  const unavailable = [];
  const warnings = [];

  const bankReady = Boolean(b && b.characters.length > 0);
  if (!b) unavailable.push({ feature: 'character_bank', reason: 'No character bank provided' });
  else if (!bankReady) unavailable.push({ feature: 'character_bank', reason: 'Character bank is empty' });

  const analysisReady = Boolean(pa && (pa.detector || pa.regions.length > 0));
  if (!pa) unavailable.push({ feature: 'page_analysis', reason: 'No page analysis provided' });
  else if (!analysisReady) unavailable.push({ feature: 'page_analysis', reason: 'Page analysis has no detector or regions' });
  else if (pa.detector) {
    for (const [feature, reason] of Object.entries(pa.unavailable)) {
      unavailable.push({ feature, reason: String(reason) });
    }
  }

  const capReport = capabilityIssues(capabilities);
  unavailable.push(...capReport.unavailable);
  warnings.push(...capReport.warnings);

  const uncertainCount = pa ? pa.uncertain_region_ids.length : 0;
  const needsReview = Boolean(pa && (pa.needs_review || uncertainCount > 0));
  return { bankReady, analysisReady, unavailable, warnings, uncertainCount, needsReview };
}
