// Configuration tab model: each tab owns its live config (the single editor
// source of truth) and derives frozen job records and form payloads from it.
// Frozen jobs snapshot page contents and reference content at enqueue time.
import { v2SubmissionReadiness } from './v2_sampling.js';
import {
  parseRestorationCatalog, restorationVariantFormFields,
  restorationVariantReadiness, restorationWired,
} from './restoration_variant.js';

export const FLUX3_MODEL = 'flux3pdd';
export const PDD_STEPS = ['8', '4', '2'];
export const F3_MEGAPIXELS_MIN = 0.25;
export const F3_MEGAPIXELS_MAX = 1.5;
export const F3_MEGAPIXELS_STEP = 0.05;
export const F3_MEGAPIXELS_DEFAULT = 0.7;

const PROMPT_BUBBLES =
  'Preserve all speech bubbles, dialogue, lettering, punctuation, and sound effects exactly. ' +
  'Keep bubbles white with crisp borders and do not blur, redraw, or replace the text.';

export const STOCK_PROMPTS = {
  flux2: 'colour, high-quality, high-definition, high-resolution, accuracy, consistency',
  flux3_no_ref: [
    'Colorize <ref_image_0> into a polished, professionally hand-colored Japanese manga page.',
    'Independently determine appropriate colors for each character based on their visual appearance, design and context. Maintain consistent hair colors, eye colors, skin tones and clothing colors for the same character across every panel.',
    'Apply rich but balanced colors, artistic anime-style cel shading, coherent directional lighting, natural shadows and subtle highlights. Ensure natural skin tones throughout connected body regions, even when separated by accessories, straps or overlapping line art.',
    'Fully colorize and enhance existing background elements with believable material colors, environmental lighting and atmospheric depth. Where backgrounds are intentionally blank, abstract or minimally drawn, preserve their simplicity using white space, subtle gradients or appropriate atmospheric tones. Never invent scenery, architecture or objects that are absent from the original artwork.',
    'Preserve the original line art, character designs, anatomy, facial expressions, poses, composition and panel layout. Keep speech bubbles white, lettering unchanged and panel gutters clean.',
    "The finished page features expressive, harmonious colors and artistic depth while faithfully retaining the original manga artist's style and visual storytelling.",
    PROMPT_BUBBLES,
  ].join('\n\n'),
  flux3_with_ref: [
    "Colorize the first image using the second image exclusively as a character color reference. Match each corresponding character's hair color, eye color, skin tone and clothing palette consistently across all panels.",
    'Apply rich anime-style cel shading, natural skin tones, expressive lighting, controlled highlights and harmonious colors. Render the existing environments with distinct material colors, natural shadows and subtle atmospheric depth. Undrawn backgrounds retain their original white space, abstract tones or simple gradients.',
    'The result is a fully colored Japanese manga page with the original character designs, facial features, hairstyles, expressions, anatomy, line art, background geometry, composition, panel layout and lettering preserved.',
    PROMPT_BUBBLES,
  ].join('\n\n'),
};

export const CONFIG_DEFAULTS = {
  // User directive "never undo what FLUX did": FLUX.2 tabs use pipeline_v1,
  // whose unset restoration variant resolves to the raw_flux delivery default.
  // New tabs default to FLUX.3 Klein Base + Turbo PDD with independent
  // per-family resolution (FLUX.3 = 0.70 MP, FLUX.2 = 1.0 MP).
  pipeline: 'pipeline_v1',
  v2Spec: null,
  restorationVariant: '',
  seedMode: 'random',
  pinnedSeed: '42',
  prompt: STOCK_PROMPTS.flux3_no_ref,
  promptDirty: false,
  steps: 2,
  cfg: 1.0,
  megapixels: 1.0,
  selectedEngine: FLUX3_MODEL,
  f2Engine: 'nvfp4',
  f3Quantization: 'nvfp4',
  selectedEncoder: 'fp4',
  f3Steps: '8',
  f3Megapixels: F3_MEGAPIXELS_DEFAULT,
  draftRefine: false,
  draftSource: 'mcv2enh',
  draftStyle: 'neutral',
  paletteMode: 'legacy',
  nativeReference: false,
  castPrompt: false,
  referenceSetId: '',
  panelMode: false,
  panelUpscale: false,
  outputFormat: 'png',
  watermark: true,
  useRefEnabled: false,
  autoRef: false,
  refFile: null,
  refPath: '',
  refDigest: null,
};

export const isFlux3 = (config) => config?.selectedEngine === FLUX3_MODEL;

export function getModelFamily(config) {
  return isFlux3(config) ? 'flux3' : 'flux2';
}

export function getQuantization(config) {
  if (isFlux3(config)) {
    return config?.f3Quantization || 'nvfp4';
  }
  if (config?.selectedEngine === 'fp8' || config?.selectedEngine === 'nvfp4') {
    return config.selectedEngine;
  }
  return config?.f2Engine || 'nvfp4';
}

export function hasExplicitRef(config) {
  return Boolean(!config?.castPrompt && config?.useRefEnabled && (config?.refFile || config?.refPath));
}

export function isAutoChainFirstPageUnguided(config) {
  return Boolean(!config?.castPrompt && config?.useRefEnabled && config?.autoRef && !config?.refFile && !config?.refPath);
}

export function resolveStockPrompt(config, stockPrompts = STOCK_PROMPTS) {
  if (!isFlux3(config)) {
    return stockPrompts.flux2 || STOCK_PROMPTS.flux2;
  }
  if (config?.castPrompt) return stockPrompts.flux3_no_ref || STOCK_PROMPTS.flux3_no_ref;
  // Explicit reference attached, OR reference guidance enabled without auto-chain
  // (manual reference intent): use the 2-image character reference prompt.
  // When auto-chain is enabled with no manual ref, Page 1 runs unguided (1-image)
  // and Page 2+ receives the prior page as reference.
  if (config?.useRefEnabled && (hasExplicitRef(config) || !config?.autoRef)) {
    return stockPrompts.flux3_with_ref || STOCK_PROMPTS.flux3_with_ref;
  }
  return stockPrompts.flux3_no_ref || STOCK_PROMPTS.flux3_no_ref;
}

export function getPromptStateInfo(config, stockPrompts = STOCK_PROMPTS) {
  if (config?.promptDirty) {
    return {
      mode: 'custom',
      badge: 'Custom Authored',
      tone: 'warn',
      hint: 'Custom prompt preserved across model or reference switches. Click Reset to restore model default.',
    };
  }
  if (!isFlux3(config)) {
    return {
      mode: 'flux2',
      badge: 'Default: FLUX.2 (Tags)',
      tone: 'neutral',
      hint: 'FLUX.2 style/quality tags. Reference palette colors are injected separately via palette extraction.',
    };
  }
  if (isAutoChainFirstPageUnguided(config)) {
    return {
      mode: 'flux3_auto_ref',
      badge: 'Default: FLUX.3 (Auto-Chain)',
      tone: 'info',
      hint: 'Auto-chain active: Page 1 uses the 1-image prompt (<ref_image_0>); Page 2+ switches automatically to the +Reference prompt per page.',
    };
  }
  if (resolveStockPrompt(config, stockPrompts) === (stockPrompts.flux3_with_ref || STOCK_PROMPTS.flux3_with_ref)) {
    return {
      mode: 'flux3_with_ref',
      badge: 'Default: FLUX.3 (+Reference)',
      tone: 'info',
      hint: 'Reference active: instructs FLUX.3 to treat image 1 as page linework and image 2+ strictly as character color reference.',
    };
  }
  return {
    mode: 'flux3_no_ref',
    badge: 'Default: FLUX.3 (1-image)',
    tone: 'studio',
    hint: '1-image mode: describes only the original page (<ref_image_0>). Authored edits stay preserved until Reset.',
  };
}

export function buildModelFamilyPatch(config, family, stockPrompts = STOCK_PROMPTS) {
  const nextEngine = family === 'flux3'
    ? FLUX3_MODEL
    : (config?.f2Engine === 'fp8' ? 'fp8' : 'nvfp4');
  const patch = { selectedEngine: nextEngine };
  if (family !== 'flux3' && config?.castPrompt) patch.castPrompt = false;
  const nextConfig = { ...config, ...patch };
  if (!config?.promptDirty) {
    patch.prompt = resolveStockPrompt(nextConfig, stockPrompts);
  }
  return patch;
}

export function buildQuantizationPatch(config, quant) {
  if (isFlux3(config)) {
    const normalized = quant === 'nvfp4' ? 'nvfp4' : 'nvfp4';
    return { f3Quantization: normalized, selectedEngine: FLUX3_MODEL };
  }
  const normalized = quant === 'fp8' ? 'fp8' : 'nvfp4';
  return { f2Engine: normalized, selectedEngine: normalized };
}

export function buildRefTogglePatch(config, fields, stockPrompts = STOCK_PROMPTS) {
  const nextConfig = { ...config, ...fields };
  const patch = { ...fields };
  if (!nextConfig.promptDirty) {
    patch.prompt = resolveStockPrompt(nextConfig, stockPrompts);
  }
  return patch;
}

export function buildPromptEditPatch(nextPrompt) {
  return { prompt: nextPrompt, promptDirty: true };
}

export function buildPromptResetPatch(config, stockPrompts = STOCK_PROMPTS) {
  return {
    prompt: resolveStockPrompt(config, stockPrompts),
    promptDirty: false,
  };
}

const isFileRef = (value) =>
  (typeof File !== 'undefined' && value instanceof File) ||
  (typeof Blob !== 'undefined' && value instanceof Blob);

// Config values are flat (v2Spec is one level deep); File/Blob refs stay shared.
export function deepCopyConfig(config) {
  const copy = {};
  for (const [key, value] of Object.entries(config || {})) {
    if (isFileRef(value) || value === null || typeof value !== 'object') {
      copy[key] = value;
    } else if (Array.isArray(value)) {
      copy[key] = [...value];
    } else {
      copy[key] = { ...value };
    }
  }
  return copy;
}

let tabSeq = 0;
let jobSeq = 0;
export const makeTabId = () => `cfg_${++tabSeq}_${Date.now().toString(36)}`;
export const makeJobId = () => `job_${++jobSeq}_${Date.now().toString(36)}`;

export function createTab(name, config = {}) {
  return { id: makeTabId(), name, config: deepCopyConfig({ ...CONFIG_DEFAULTS, ...config }) };
}

export const initialTabs = () => [createTab('Config A')];

export function updateTabConfig(tabs, tabId, patch) {
  return tabs.map((tab) => (tab.id === tabId ? { ...tab, config: { ...tab.config, ...patch } } : tab));
}

export function renameTab(tabs, tabId, name) {
  return tabs.map((tab) => (tab.id === tabId ? { ...tab, name } : tab));
}

export function duplicateTab(tabs, tabId) {
  const index = tabs.findIndex((tab) => tab.id === tabId);
  if (index === -1) return tabs;
  const copy = createTab(`${tabs[index].name} copy`, deepCopyConfig(tabs[index].config));
  const next = [...tabs];
  next.splice(index + 1, 0, copy);
  return next;
}

export function removeTab(tabs, tabId) {
  if (tabs.length <= 1) {
    return { tabs, removed: false, nextActiveId: tabs[0]?.id ?? null };
  }
  const index = tabs.findIndex((tab) => tab.id === tabId);
  if (index === -1) return { tabs, removed: false, nextActiveId: null };
  const next = tabs.filter((tab) => tab.id !== tabId);
  return { tabs: next, removed: true, nextActiveId: next[Math.min(index, next.length - 1)].id };
}

export function tabsEqualConfig(a, b) {
  const keys = new Set([...Object.keys(a || {}), ...Object.keys(b || {})]);
  for (const key of keys) {
    const left = a?.[key];
    const right = b?.[key];
    if (left === right) continue;
    if (isFileRef(left) || isFileRef(right)) return false;
    if (
      left && right && typeof left === 'object' && typeof right === 'object' &&
      !Array.isArray(left) && !Array.isArray(right)
    ) {
      if (JSON.stringify(left) !== JSON.stringify(right)) return false;
      continue;
    }
    return false;
  }
  return true;
}

// Queue-time gate over the active tab's config; mirrors the backend
// preflight (including the seed integer rule) so failures surface before
// any content capture.
export function validateConfigForQueue({ config, catalog }) {
  const errors = [];
  const rawSeed = String(config.pinnedSeed ?? '').trim();
  if (config.seedMode === 'pinned' && rawSeed !== '') {
    if (!/^[-+]?\d+$/.test(rawSeed)) {
      errors.push(`seed must be an integer (got '${rawSeed}')`);
    } else if (Number(rawSeed) < 0 || Number(rawSeed) > 10 ** 14) {
      errors.push('seed must be within 0..10^14 (shipped random space)');
    }
  }
  if (isFlux3(config)) {
    if (!PDD_STEPS.includes(String(config.f3Steps))) {
      errors.push(`PDD steps must be one of ${PDD_STEPS.join(', ')} (got '${config.f3Steps}')`);
    }
    const f3Mp = Number(config.f3Megapixels ?? F3_MEGAPIXELS_DEFAULT);
    if (!Number.isFinite(f3Mp) || f3Mp < F3_MEGAPIXELS_MIN || f3Mp > F3_MEGAPIXELS_MAX) {
      errors.push(`FLUX.3 megapixels must be between ${F3_MEGAPIXELS_MIN} and ${F3_MEGAPIXELS_MAX}`);
    }
    if (config.draftRefine) errors.push('FLUX.3 does not support draft refine (fixed PDD workflow)');
    if (config.panelMode) errors.push('FLUX.3 does not support panel mode');
    if (config.panelUpscale) errors.push('FLUX.3 does not support panel upscale');
    return { ok: errors.length === 0, errors };
  }
  if (config.castPrompt) errors.push('Cast colors in prompt requires FLUX.3.');
  const v2 = v2SubmissionReadiness({
    pipeline: config.pipeline,
    spec: config.v2Spec,
    caps: catalog.find((c) => c.id === 'pipeline_v2')?.sampling_capabilities,
  });
  if (!v2.ok) errors.push(...v2.errors);
  if (!['legacy', 'dominant'].includes(config.paletteMode)) {
    errors.push(`unknown palette_mode '${config.paletteMode}' (expected 'legacy' or 'dominant')`);
  }
  if (config.nativeReference && config.panelMode) {
    errors.push('native_reference does not support panel mode');
  }
  // Refs reach the server only when reference guidance is enabled, and
  // auto-chain cannot satisfy this either (its first page has no reference
  // at all) — exactly the server-side runtime failure prevented here.
  if (config.nativeReference
    && (!config.useRefEnabled || (!config.refFile && !config.refPath))) {
    errors.push('native_reference requires explicit reference images; none were submitted with the run');
  }
  const entry = catalog.find((c) => c.id === 'pipeline_v1') || null;
  const readiness = restorationVariantReadiness({
    pipeline: config.pipeline,
    variant: config.restorationVariant,
    wired: restorationWired(entry),
    knownVariants: parseRestorationCatalog(entry).known,
  });
  if (readiness.blocks) errors.push(...readiness.reasons);
  return { ok: errors.length === 0, errors };
}

export function buildRunSnapshotConfig({ config, catalog }) {
  const entry = catalog.find((c) => c.id === 'pipeline_v1') || null;
  const v2SnapshotFields = config.pipeline === 'pipeline_v2'
    ? v2SubmissionReadiness({
      pipeline: config.pipeline,
      spec: config.v2Spec,
      caps: catalog.find((c) => c.id === 'pipeline_v2')?.sampling_capabilities,
    }).fields
    : null;
  const restorationFields = restorationVariantFormFields({
    pipeline: config.pipeline,
    variant: config.restorationVariant,
    wired: restorationWired(entry),
    knownVariants: parseRestorationCatalog(entry).known,
  });
  const flux3Active = isFlux3(config);
  const f3Mp = Number(config.f3Megapixels ?? F3_MEGAPIXELS_DEFAULT);
  return {
    pipeline: flux3Active ? FLUX3_MODEL : config.pipeline,
    engine: config.selectedEngine,
    quantization: getQuantization(config),
    f3_steps: flux3Active ? String(config.f3Steps) : null,
    seed: config.seedMode === 'pinned' ? (String(config.pinnedSeed).trim() !== '' ? Number(String(config.pinnedSeed).trim()) : null) : null,
    prompt: config.prompt,
    prompt_is_default: !config.promptDirty,
    steps: config.steps,
    cfg: config.cfg,
    megapixels: flux3Active ? f3Mp : config.megapixels,
    selectedEngine: config.selectedEngine,
    selectedEncoder: config.selectedEncoder,
    draftRefine: config.draftRefine,
    draftSource: config.draftSource,
    draftStyle: config.draftStyle,
    palette_mode: config.paletteMode,
    native_reference: config.nativeReference,
    panelMode: config.panelMode,
    panelUpscale: config.panelUpscale,
    outputFormat: config.outputFormat,
    watermark: config.watermark,
    restoration_variant: restorationFields.restoration_variant ?? null,
    useRef: config.useRefEnabled,
    useRefEnabled: config.useRefEnabled,
    autoRef: config.autoRef,
    ref_path: config.refPath,
    refs_sha256: config.refDigest ? [config.refDigest] : [],
    ...v2SnapshotFields,
  };
}

// A queued job is fully self-contained: frozen config, captured page contents,
// captured reference content, and the served capability slices it was built from.
export function buildJobRecord({ tabId, label, config, catalog, input, ref, sessionName, id = makeJobId() }) {
  const frozenConfig = deepCopyConfig(config);
  return {
    id,
    tabId,
    label,
    config: frozenConfig,
    input,
    ref,
    sessionName,
    v2Caps: catalog.find((c) => c.id === 'pipeline_v2')?.sampling_capabilities || null,
    restorationCatalogEntry: catalog.find((c) => c.id === 'pipeline_v1') || null,
    runSnapshot: buildRunSnapshotConfig({ config: frozenConfig, catalog }),
  };
}

export function buildJobFormData({ job, engineFiles, encoderFiles }) {
  const { config, input, ref } = job;
  const formData = new FormData();
  const castPrompt = Boolean(config.castPrompt);
  if (castPrompt) {
    if (!isFlux3(config) || !input?.castGuidance) throw new Error('Cast guidance requires captured FLUX.3 pages.');
    formData.append('cast_page_guidance', JSON.stringify(input.castGuidance));
  }
  if (isFlux3(config)) {
    // FLUX.3 Klein Base + Turbo PDD: the engine id routes the run to the
    // ComfyUI Desktop backend and f3_megapixels carries the FLUX.3 resolution;
    // unet/encoder stay FLUX.2-only.
    formData.append('engine', FLUX3_MODEL);
    formData.append('f3_steps', String(config.f3Steps));
    formData.append('f3_megapixels', String(config.f3Megapixels ?? F3_MEGAPIXELS_DEFAULT));
  } else {
    formData.append('engine', 'flux2klein');
    formData.append('unet_name', engineFiles[config.selectedEngine] || '');
    formData.append('encoder_name', encoderFiles[config.selectedEncoder] || '');
  }
  formData.append('pipeline', config.pipeline);
  const v2 = v2SubmissionReadiness({ pipeline: config.pipeline, spec: config.v2Spec, caps: job.v2Caps });
  if (v2.ok && v2.fields) {
    Object.entries(v2.fields).forEach(([key, value]) => formData.append(key, value));
  }
  const restorationFields = restorationVariantFormFields({
    pipeline: config.pipeline,
    variant: config.restorationVariant,
    wired: restorationWired(job.restorationCatalogEntry),
    knownVariants: parseRestorationCatalog(job.restorationCatalogEntry).known,
  });
  Object.entries(restorationFields).forEach(([key, value]) => formData.append(key, value));
  formData.append('seed', config.seedMode === 'pinned' ? String(config.pinnedSeed).trim() : '');
  formData.append('prompt', config.prompt);
  formData.append('prompt_is_default', String(!config.promptDirty));
  formData.append('use_ref', !castPrompt && config.useRefEnabled);
  formData.append('folder_name', job.sessionName);
  formData.append('steps', config.steps);
  formData.append('auto_ref', !castPrompt && config.autoRef);
  formData.append('cfg', config.cfg);
  formData.append('megapixels', config.megapixels);
  formData.append('watermark', config.watermark);
  formData.append('output_format', config.outputFormat);
  formData.append('panel_mode', config.panelMode);
  formData.append('panel_upscale', config.panelUpscale);
  formData.append('draft_refine', config.draftRefine);
  formData.append('draft_source', config.draftSource);
  formData.append('draft_style', config.draftStyle);
  formData.append('f2_palette_mode', config.paletteMode);
  formData.append('f2_native_reference', config.nativeReference);

  if (!castPrompt && ref?.blob) {
    formData.append('ref_file', ref.blob, ref.name || 'reference');
  } else if (!castPrompt && ref?.path) {
    formData.append('ref_path', ref.path);
  }

  formData.append('use_folder_mode', false);
  formData.append('folder_path_input', '');
  (input?.files || []).forEach((entry) => {
    formData.append('files', entry.blob, entry.name);
  });
  return formData;
}

// Releases a finished job's captured Blobs (the largest retained data) while
// keeping display fields; done/skipped jobs never re-run, failed/cancelled
// jobs keep their sources so Retry-from-record stays possible.
export function releaseJobSources(job) {
  return {
    ...job,
    input: { ...job.input, files: [] },
    ref: { ...job.ref, blob: null },
    dataReleased: true,
  };
}

// Maps a stored run snapshot back into config-tab fields; mirrors the legacy
// restore semantics including snake/camel aliases, never inventing values.
export function restoreConfigFromSnapshot(snapshot, stockPrompts = STOCK_PROMPTS) {
  if (!snapshot) return {};
  const patch = {};
  if (snapshot.reference_mode !== undefined) patch.castPrompt = snapshot.reference_mode === 'cast_prompt';
  if (snapshot.cast_set_id !== undefined) patch.referenceSetId = snapshot.cast_set_id || '';
  const snapshotIsFlux3 = snapshot.pipeline === FLUX3_MODEL || snapshot.engine === FLUX3_MODEL;
  if (snapshotIsFlux3) {
    // A FLUX.3 run: the pipeline field is the engine identity here; the
    // FLUX.2 pipeline value and FLUX.2 megapixels stay untouched.
    patch.selectedEngine = FLUX3_MODEL;
    if (snapshot.f3_steps !== undefined && snapshot.f3_steps !== null) {
      patch.f3Steps = String(snapshot.f3_steps);
    }
    if (snapshot.megapixels !== undefined && snapshot.megapixels !== null) {
      patch.f3Megapixels = Number(snapshot.megapixels);
    }
    if (snapshot.quantization !== undefined && snapshot.quantization !== null) {
      patch.f3Quantization = String(snapshot.quantization);
    }
  } else {
    if (snapshot.engine !== undefined) {
      patch.selectedEngine = snapshot.engine;
      if (snapshot.engine === 'nvfp4' || snapshot.engine === 'fp8') {
        patch.f2Engine = snapshot.engine;
      }
    } else if (snapshot.selectedEngine !== undefined) {
      patch.selectedEngine = snapshot.selectedEngine;
      if (snapshot.selectedEngine === 'nvfp4' || snapshot.selectedEngine === 'fp8') {
        patch.f2Engine = snapshot.selectedEngine;
      }
    } else if (snapshot.quantization === 'nvfp4' || snapshot.quantization === 'fp8') {
      patch.selectedEngine = snapshot.quantization;
      patch.f2Engine = snapshot.quantization;
    }
    if (snapshot.megapixels !== undefined && snapshot.megapixels !== null) {
      patch.megapixels = Number(snapshot.megapixels);
    }
  }
  if (snapshot.pipeline !== undefined && snapshot.pipeline !== FLUX3_MODEL) patch.pipeline = snapshot.pipeline;
  if (snapshot.seed !== undefined && snapshot.seed !== null) {
    patch.seedMode = 'pinned';
    patch.pinnedSeed = String(snapshot.seed);
  }
  if (snapshot.prompt !== undefined) {
    patch.prompt = snapshot.base_prompt ?? snapshot.prompt;
    if (snapshot.prompt_is_default !== undefined && snapshot.prompt_is_default !== null) {
      patch.promptDirty = !snapshot.prompt_is_default;
    } else {
      const knownStocks = new Set([
        STOCK_PROMPTS.flux2,
        STOCK_PROMPTS.flux3_no_ref,
        STOCK_PROMPTS.flux3_with_ref,
        stockPrompts?.flux2,
        stockPrompts?.flux3_no_ref,
        stockPrompts?.flux3_with_ref,
      ].filter(Boolean));
      patch.promptDirty = !knownStocks.has(String(snapshot.prompt));
    }
  }
  if (snapshot.steps !== undefined && !snapshotIsFlux3) patch.steps = Number(snapshot.steps);
  if (snapshot.cfg !== undefined) patch.cfg = Number(snapshot.cfg);
  if (snapshot.selectedEncoder !== undefined) patch.selectedEncoder = snapshot.selectedEncoder;
  else if (snapshot.encoder !== undefined) patch.selectedEncoder = snapshot.encoder;
  if (snapshot.draft_refine !== undefined) patch.draftRefine = Boolean(snapshot.draft_refine);
  else if (snapshot.draftRefine !== undefined) patch.draftRefine = Boolean(snapshot.draftRefine);
  if (snapshot.draft_source !== undefined) patch.draftSource = snapshot.draft_source;
  else if (snapshot.draftSource !== undefined) patch.draftSource = snapshot.draftSource;
  if (snapshot.draft_style !== undefined) patch.draftStyle = snapshot.draft_style;
  else if (snapshot.draftStyle !== undefined) patch.draftStyle = snapshot.draftStyle;
  if (snapshot.palette_mode !== undefined) patch.paletteMode = String(snapshot.palette_mode);
  else if (snapshot.paletteMode !== undefined) patch.paletteMode = String(snapshot.paletteMode);
  if (snapshot.native_reference !== undefined) patch.nativeReference = Boolean(snapshot.native_reference);
  else if (snapshot.nativeReference !== undefined) patch.nativeReference = Boolean(snapshot.nativeReference);
  if (snapshot.panel_mode !== undefined) patch.panelMode = Boolean(snapshot.panel_mode);
  else if (snapshot.panelMode !== undefined) patch.panelMode = Boolean(snapshot.panelMode);
  if (snapshot.panel_upscale !== undefined) patch.panelUpscale = Boolean(snapshot.panel_upscale);
  else if (snapshot.panelUpscale !== undefined) patch.panelUpscale = Boolean(snapshot.panelUpscale);
  if (snapshot.output_format !== undefined) patch.outputFormat = snapshot.output_format;
  else if (snapshot.outputFormat !== undefined) patch.outputFormat = snapshot.outputFormat;
  if (snapshot.watermark !== undefined) patch.watermark = Boolean(snapshot.watermark);
  if (snapshot.use_ref !== undefined) patch.useRefEnabled = Boolean(snapshot.use_ref);
  else if (snapshot.useRefEnabled !== undefined) patch.useRefEnabled = Boolean(snapshot.useRefEnabled);
  if (snapshot.auto_ref !== undefined) patch.autoRef = Boolean(snapshot.auto_ref);
  else if (snapshot.autoRef !== undefined) patch.autoRef = Boolean(snapshot.autoRef);
  if (snapshot.restoration_variant !== undefined) patch.restorationVariant = snapshot.restoration_variant || '';
  const hasV2Snapshot = [snapshot.evaluations, snapshot.strength, snapshot.draft_chroma,
    snapshot.f2_evaluations, snapshot.f2_strength, snapshot.f2_draft_chroma]
    .some((v) => v !== undefined && v !== null && v !== '');
  if (hasV2Snapshot) {
    const restoreNum = (primary, alias) => {
      const pick = primary !== undefined && primary !== null && primary !== '' ? primary : alias;
      return pick !== undefined && pick !== null && pick !== '' ? Number(pick) : null;
    };
    const restoreStr = (primary, alias) => {
      const pick = [primary, alias].find((v) => v !== undefined && v !== null && v !== '');
      return pick !== undefined ? String(pick) : '';
    };
    patch.v2Spec = {
      evaluations: restoreNum(snapshot.evaluations, snapshot.f2_evaluations),
      strength: restoreStr(snapshot.strength, snapshot.f2_strength),
      draft_chroma: restoreNum(snapshot.draft_chroma, snapshot.f2_draft_chroma),
    };
  }
  return patch;
}
