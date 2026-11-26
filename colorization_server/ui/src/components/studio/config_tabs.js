// Configuration tab model: each tab owns its live config (the single editor
// source of truth) and derives frozen job records and form payloads from it.
// Frozen jobs snapshot page contents and reference content at enqueue time.
import { v2SubmissionReadiness } from './v2_sampling.js';
import {
  parseRestorationCatalog, restorationVariantFormFields,
  restorationVariantReadiness, restorationWired,
} from './restoration_variant.js';

export const CONFIG_DEFAULTS = {
  // User directive "never undo what FLUX did": new tabs start on pipeline_v1,
  // whose unset restoration variant resolves to the raw_flux delivery
  // default. legacy_v0 stays explicitly selectable as the historical baseline.
  pipeline: 'pipeline_v1',
  v2Spec: null,
  restorationVariant: '',
  seedMode: 'random',
  pinnedSeed: '42',
  prompt: 'colour, high-quality, high-definition, high-resolution, accuracy, consistency',
  steps: 2,
  cfg: 1.0,
  megapixels: 1.0,
  selectedEngine: 'nvfp4',
  selectedEncoder: 'fp4',
  draftRefine: false,
  draftSource: 'mcv2enh',
  draftStyle: 'neutral',
  paletteMode: 'legacy',
  nativeReference: false,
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
  return {
    pipeline: config.pipeline,
    seed: config.seedMode === 'pinned' ? (String(config.pinnedSeed).trim() !== '' ? Number(String(config.pinnedSeed).trim()) : null) : null,
    prompt: config.prompt,
    steps: config.steps,
    cfg: config.cfg,
    megapixels: config.megapixels,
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
  formData.append('use_ref', config.useRefEnabled);
  formData.append('folder_name', job.sessionName);
  formData.append('steps', config.steps);
  formData.append('auto_ref', config.autoRef);
  formData.append('cfg', config.cfg);
  formData.append('megapixels', config.megapixels);
  formData.append('watermark', config.watermark);
  formData.append('output_format', config.outputFormat);
  formData.append('unet_name', engineFiles[config.selectedEngine] || '');
  formData.append('encoder_name', encoderFiles[config.selectedEncoder] || '');
  formData.append('panel_mode', config.panelMode);
  formData.append('panel_upscale', config.panelUpscale);
  formData.append('draft_refine', config.draftRefine);
  formData.append('draft_source', config.draftSource);
  formData.append('draft_style', config.draftStyle);
  formData.append('f2_palette_mode', config.paletteMode);
  formData.append('f2_native_reference', config.nativeReference);

  if (ref?.blob) {
    formData.append('ref_file', ref.blob, ref.name || 'reference');
  } else if (ref?.path) {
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
export function restoreConfigFromSnapshot(snapshot) {
  if (!snapshot) return {};
  const patch = {};
  if (snapshot.pipeline !== undefined) patch.pipeline = snapshot.pipeline;
  if (snapshot.seed !== undefined && snapshot.seed !== null) {
    patch.seedMode = 'pinned';
    patch.pinnedSeed = String(snapshot.seed);
  }
  if (snapshot.prompt !== undefined) patch.prompt = snapshot.prompt;
  if (snapshot.steps !== undefined) patch.steps = Number(snapshot.steps);
  if (snapshot.cfg !== undefined) patch.cfg = Number(snapshot.cfg);
  if (snapshot.megapixels !== undefined) patch.megapixels = Number(snapshot.megapixels);
  if (snapshot.selectedEngine !== undefined) patch.selectedEngine = snapshot.selectedEngine;
  if (snapshot.selectedEncoder !== undefined) patch.selectedEncoder = snapshot.selectedEncoder;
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
