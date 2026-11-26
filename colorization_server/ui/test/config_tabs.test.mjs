import test from 'node:test';
import assert from 'node:assert/strict';

import {
  CONFIG_DEFAULTS, buildJobFormData, buildJobRecord, buildRunSnapshotConfig,
  createTab, duplicateTab, initialTabs, releaseJobSources, removeTab, renameTab,
  restoreConfigFromSnapshot, tabsEqualConfig, updateTabConfig, validateConfigForQueue,
} from '../src/components/studio/config_tabs.js';

const v2Caps = {
  refine_pass_v2: {
    evaluations_bounds: [1, 4],
    backbone_bounds: [1, 8],
  },
};

const baseCatalog = [
  { id: 'legacy_v0', available: true },
  { id: 'pipeline_v1', available: true, experimental: true },
  { id: 'pipeline_v2', available: true, sampling_capabilities: v2Caps },
];

// ============================================================================ 
// Tab model
// ============================================================================

test('tabs: initialTabs provides one active tab with shipped defaults', () => {
  const tabs = initialTabs();
  assert.equal(tabs.length, 1);
  assert.equal(tabs[0].name, 'Config A');
  for (const [key, value] of Object.entries(CONFIG_DEFAULTS)) {
    assert.deepEqual(tabs[0].config[key], value, `default ${key}`);
  }
});

test('tabs: updateTabConfig patches only the target tab and mutates nothing', () => {
  const tabs = initialTabs();
  const next = updateTabConfig(tabs, tabs[0].id, { prompt: 'hello' });
  assert.equal(next[0].config.prompt, 'hello');
  assert.equal(tabs[0].config.prompt, CONFIG_DEFAULTS.prompt);
  assert.notEqual(next[0].config, tabs[0].config);
});

test('tabs: duplicateTab deep-copies config so later edits never leak across tabs', () => {
  const tabs = initialTabs();
  const source = updateTabConfig(tabs, tabs[0].id, {
    prompt: 'base', v2Spec: { evaluations: 2, strength: 'sigma:0.5', draft_chroma: 0.5 },
  })[0];
  const doubled = duplicateTab([source], source.id);
  assert.equal(doubled.length, 2);
  assert.equal(doubled[1].name, 'Config A copy');
  doubled[1].config.prompt = 'changed';
  doubled[1].config.v2Spec.evaluations = 4;
  assert.equal(source.config.prompt, 'base');
  assert.equal(source.config.v2Spec.evaluations, 2);
});

test('tabs: duplicateTab shares File references (content is not copied)', () => {
  const file = new Blob(['bytes']);
  file.name = 'ref.png';
  const tabs = initialTabs();
  const source = updateTabConfig(tabs, tabs[0].id, { refFile: file })[0];
  const doubled = duplicateTab([source], source.id);
  assert.equal(doubled[1].config.refFile, file);
});

test('tabs: renameTab changes only the target name', () => {
  const tabs = initialTabs();
  const next = renameTab(tabs, tabs[0].id, 'Grainy look');
  assert.equal(next[0].name, 'Grainy look');
});

test('tabs: removeTab refuses the last tab and activates a neighbor otherwise', () => {
  const single = initialTabs();
  const refused = removeTab(single, single[0].id);
  assert.equal(refused.removed, false);
  assert.equal(refused.tabs.length, 1);

  const a = createTab('A');
  const b = createTab('B');
  const c = createTab('C');
  const removed = removeTab([a, b, c], b.id);
  assert.equal(removed.removed, true);
  assert.deepEqual(removed.tabs.map((tab) => tab.name), ['A', 'C']);
  assert.equal(removed.nextActiveId, c.id);
});

test('tabs: tabsEqualConfig compares field-wise, deeply for v2Spec, by identity for files', () => {
  const config = { ...CONFIG_DEFAULTS, v2Spec: { evaluations: 2 } };
  assert.equal(tabsEqualConfig(config, { ...CONFIG_DEFAULTS, v2Spec: { evaluations: 2 } }), true);
  assert.equal(tabsEqualConfig(config, { ...CONFIG_DEFAULTS, v2Spec: { evaluations: 3 } }), false);
  assert.equal(tabsEqualConfig(config, { ...CONFIG_DEFAULTS, prompt: 'x' }), false);
  const file = new Blob(['x']);
  assert.equal(tabsEqualConfig({ refFile: file }, { refFile: file }), true);
  assert.equal(tabsEqualConfig({ refFile: file }, { refFile: new Blob(['x']) }), false);
});

// ============================================================================
// Queue-time validation + snapshots
// ============================================================================

test('validateConfigForQueue: legacy config with no variant is queueable (explicit baseline)', () => {
  const result = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, pipeline: 'legacy_v0' }, catalog: baseCatalog,
  });
  assert.equal(result.ok, true);
  assert.deepEqual(result.errors, []);
});

test('new-tab default: pipeline_v1 with unset variant — raw_flux resolves server-side', () => {
  assert.equal(CONFIG_DEFAULTS.pipeline, 'pipeline_v1');
  assert.equal(CONFIG_DEFAULTS.restorationVariant, '');
  assert.equal(validateConfigForQueue({ config: CONFIG_DEFAULTS, catalog: baseCatalog }).ok, true);
});

test('validateConfigForQueue: unwired catalog drops the variant from the wire and stays queueable', () => {
  const config = { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v1', restorationVariant: 'shipped' };
  const result = validateConfigForQueue({ config, catalog: [{ id: 'pipeline_v1' }] });
  assert.equal(result.ok, true);
  const snapshot = buildRunSnapshotConfig({ config, catalog: [{ id: 'pipeline_v1' }] });
  assert.equal(snapshot.restoration_variant, null);
});

test('validateConfigForQueue: wired catalog blocks an unknown variant and passes a known one', () => {
  const wiredEntry = {
    id: 'pipeline_v1',
    restoration_variants: {
      default: 'shipped',
      variants: [
        { key: 'shipped', status: 'default' },
        { key: 'ink_boost', status: 'experimental' },
      ],
    },
  };
  const blocked = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v1', restorationVariant: 'does_not_exist' },
    catalog: [wiredEntry],
  });
  assert.equal(blocked.ok, false);
  assert.ok(blocked.errors.some((reason) => reason.includes("unknown restoration variant 'does_not_exist'")));

  const passes = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v1', restorationVariant: 'ink_boost' },
    catalog: [wiredEntry],
  });
  assert.equal(passes.ok, true);
  const snapshot = buildRunSnapshotConfig({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v1', restorationVariant: 'ink_boost' },
    catalog: [wiredEntry],
  });
  assert.equal(snapshot.restoration_variant, 'ink_boost');
});

test('validateConfigForQueue: v2 incomplete spec blocks queueing', () => {
  const result = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v2', v2Spec: { evaluations: 2 } },
    catalog: baseCatalog,
  });
  assert.equal(result.ok, false);
});

test('validateConfigForQueue: v2 complete spec within advertised bounds passes', () => {
  const result = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v2', v2Spec: { evaluations: 2, strength: 'sigma:0.5', draft_chroma: 0.5 } },
    catalog: baseCatalog,
  });
  assert.equal(result.ok, true, result.errors.join(' '));
});

test('runSnapshot: legacy config mirrors the historical submission snapshot exactly', () => {
  const snapshot = buildRunSnapshotConfig({
    config: { ...CONFIG_DEFAULTS, pipeline: 'legacy_v0', seedMode: 'random', refDigest: null },
    catalog: baseCatalog,
  });
  assert.deepEqual(snapshot, {
    pipeline: 'legacy_v0',
    seed: null,
    prompt: CONFIG_DEFAULTS.prompt,
    steps: 2,
    cfg: 1.0,
    megapixels: 1.0,
    selectedEngine: 'nvfp4',
    selectedEncoder: 'fp4',
    draftRefine: false,
    draftSource: 'mcv2enh',
    draftStyle: 'neutral',
    palette_mode: 'legacy',
    native_reference: false,
    panelMode: false,
    panelUpscale: false,
    outputFormat: 'png',
    watermark: true,
    restoration_variant: null,
    useRef: false,
    useRefEnabled: false,
    autoRef: false,
    ref_path: '',
    refs_sha256: [],
  });
});

test('runSnapshot: records submitted values, not server-effective clamps', () => {
  const snapshot = buildRunSnapshotConfig({
    config: { ...CONFIG_DEFAULTS, draftRefine: true, steps: 9, megapixels: 1.4 },
    catalog: baseCatalog,
  });
  assert.equal(snapshot.steps, 9);
  assert.equal(snapshot.megapixels, 1.4);
  assert.equal(snapshot.draftRefine, true);
});

test('validateConfigForQueue: malformed pinned seed blocks before capture', () => {
  const result = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, seedMode: 'pinned', pinnedSeed: '4x2' },
    catalog: baseCatalog,
  });
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((reason) => reason.includes("seed must be an integer (got '4x2')")));
});

test('validateConfigForQueue: integer and blank pinned seeds pass; random is untouched', () => {
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, seedMode: 'pinned', pinnedSeed: '42' }, catalog: baseCatalog,
  }).ok, true);
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, seedMode: 'pinned', pinnedSeed: '  ' }, catalog: baseCatalog,
  }).ok, true);
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, seedMode: 'random', pinnedSeed: 'not-a-number' }, catalog: baseCatalog,
  }).ok, true);
});

// ============================================================================
// FLUX palette_mode / native_reference controls (verbatim backend mirrors)
// ============================================================================

test('validateConfigForQueue: dominant palette passes; unknown palette_mode uses backend wording', () => {
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, paletteMode: 'dominant' }, catalog: baseCatalog,
  }).ok, true);
  const blocked = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, paletteMode: 'vivid' }, catalog: baseCatalog,
  });
  assert.equal(blocked.ok, false);
  assert.ok(blocked.errors.includes("unknown palette_mode 'vivid' (expected 'legacy' or 'dominant')"));
});

test('validateConfigForQueue: native_reference + panel mode is refused with backend wording', () => {
  const result = validateConfigForQueue({
    config: {
      ...CONFIG_DEFAULTS, useRefEnabled: true, refFile: new Blob(['r']), nativeReference: true, panelMode: true,
    },
    catalog: baseCatalog,
  });
  assert.equal(result.ok, false);
  assert.ok(result.errors.includes('native_reference does not support panel mode'));
});

test('validateConfigForQueue: native_reference needs guidance on AND an explicit reference', () => {
  const refFile = new Blob(['r']);
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, useRefEnabled: true, refFile, nativeReference: true },
    catalog: baseCatalog,
  }).ok, true);
  assert.equal(validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, useRefEnabled: true, refPath: '/refs/p.png', nativeReference: true },
    catalog: baseCatalog,
  }).ok, true);

  const wording = 'native_reference requires explicit reference images; none were submitted with the run';
  const noRef = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, useRefEnabled: true, nativeReference: true }, catalog: baseCatalog,
  });
  assert.equal(noRef.ok, false);
  assert.ok(noRef.errors.includes(wording));
  const guidanceOff = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, refFile, nativeReference: true }, catalog: baseCatalog,
  });
  assert.equal(guidanceOff.ok, false);
  assert.ok(guidanceOff.errors.includes(wording));
  const autoChainOnly = validateConfigForQueue({
    config: { ...CONFIG_DEFAULTS, useRefEnabled: true, autoRef: true, nativeReference: true },
    catalog: baseCatalog,
  });
  assert.equal(autoChainOnly.ok, false, 'auto-chain alone never satisfies the explicit-reference rule');
});

test('form builder: f2_palette_mode and f2_native_reference ride every submission', () => {
  const job = buildJobRecord({
    tabId: 't',
    label: 'L',
    config: { ...CONFIG_DEFAULTS, paletteMode: 'dominant', nativeReference: true, useRefEnabled: true },
    catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p']), name: 'p.png' }] },
    ref: { blob: new Blob(['r']), name: 'ref.png', path: '', digest: null },
    sessionName: 's',
  });
  const fd = buildJobFormData({
    job,
    engineFiles: { nvfp4: 'flux-nvfp4.safetensors' },
    encoderFiles: { fp4: 'qwen-fp4.safetensors' },
  });
  assert.equal(String(fd.get('f2_palette_mode')), 'dominant');
  assert.equal(String(fd.get('f2_native_reference')), 'true');
  const legacyFd = buildJobFormData({
    job: buildJobRecord({
      tabId: 't', label: 'L', config: CONFIG_DEFAULTS, catalog: baseCatalog,
      input: { files: [] }, ref: { blob: null, name: '', path: '', digest: null }, sessionName: 's',
    }),
    engineFiles: {}, encoderFiles: {},
  });
  assert.equal(String(legacyFd.get('f2_palette_mode')), 'legacy');
  assert.equal(String(legacyFd.get('f2_native_reference')), 'false');
});

test('run snapshot: palette_mode/native_reference recorded; restore maps both aliases back', () => {
  const config = { ...CONFIG_DEFAULTS, paletteMode: 'dominant', nativeReference: true };
  const snapshot = buildRunSnapshotConfig({ config, catalog: baseCatalog });
  assert.equal(snapshot.palette_mode, 'dominant');
  assert.equal(snapshot.native_reference, true);

  const snake = restoreConfigFromSnapshot({ palette_mode: 'dominant', native_reference: true });
  assert.deepEqual(snake, { paletteMode: 'dominant', nativeReference: true });
  const camel = restoreConfigFromSnapshot({ paletteMode: 'legacy', nativeReference: false });
  assert.deepEqual(camel, { paletteMode: 'legacy', nativeReference: false });
  assert.deepEqual(restoreConfigFromSnapshot({}), {}, 'old runs without the keys restore nothing');
});

test('releaseJobSources: drops captured blobs, keeps display fields and retry flags', () => {
  const job = buildJobRecord({
    tabId: 't', label: 'L', config: minimalJobConfig(), catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p']), name: 'p.png' }] },
    ref: { blob: new Blob(['r']), name: 'ref.png', path: '/refs/p.png', digest: 'd' },
    sessionName: 's',
  });
  const released = releaseJobSources(job);
  assert.deepEqual(released.input.files, []);
  assert.equal(released.ref.blob, null);
  assert.equal(released.ref.name, 'ref.png');
  assert.equal(released.ref.path, '/refs/p.png');
  assert.equal(released.ref.digest, 'd');
  assert.equal(released.dataReleased, true);
  assert.equal(released.config, job.config);
});

test('runSnapshot: seed is pinned only when non-blank', () => {
  assert.equal(buildRunSnapshotConfig({ config: { ...CONFIG_DEFAULTS, seedMode: 'pinned', pinnedSeed: '42' }, catalog: baseCatalog }).seed, 42);
  assert.equal(buildRunSnapshotConfig({ config: { ...CONFIG_DEFAULTS, seedMode: 'pinned', pinnedSeed: '  ' }, catalog: baseCatalog }).seed, null);
  assert.equal(buildRunSnapshotConfig({ config: { ...CONFIG_DEFAULTS }, catalog: baseCatalog }).seed, null);
});

test('runSnapshot: v2 fields spread unprefixed from the submitted spec', () => {
  const snapshot = buildRunSnapshotConfig({
    config: { ...CONFIG_DEFAULTS, pipeline: 'pipeline_v2', v2Spec: { evaluations: 2, strength: 'sigma:0.5', draft_chroma: 0.5 } },
    catalog: baseCatalog,
  });
  assert.equal(snapshot.evaluations, '2');
  assert.equal(snapshot.strength, 'sigma:0.5');
  assert.equal(snapshot.draft_chroma, '0.5');
});

test('runSnapshot: digest recorded as refs_sha256 when present', () => {
  const snapshot = buildRunSnapshotConfig({ config: { ...CONFIG_DEFAULTS, refDigest: 'abc123' }, catalog: baseCatalog });
  assert.deepEqual(snapshot.refs_sha256, ['abc123']);
});

// ============================================================================
// Job records + form payloads (the frozen-queue seam)
// ============================================================================

function minimalJobConfig() {
  // The historical wire-parity pins target the legacy_v0 wire format
  // explicitly; the tab default is pipeline_v1 since the raw_flux flip.
  return { ...CONFIG_DEFAULTS, pipeline: 'legacy_v0' };
}

test('job record: freezes config, served capability slices, and submission snapshot', () => {
  const config = { ...CONFIG_DEFAULTS, prompt: 'frozen' };
  const job = buildJobRecord({
    tabId: 'tab1', label: 'A · 1 page', config, catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p']), name: 'page.png' }] },
    ref: { blob: null, name: '', path: '', digest: null },
    sessionName: 'chapter_01',
  });
  config.prompt = 'mutated later';
  assert.equal(job.config.prompt, 'frozen');
  assert.deepEqual(job.v2Caps, v2Caps);
  assert.equal(job.restorationCatalogEntry.id, 'pipeline_v1');
  assert.equal(job.runSnapshot.prompt, 'frozen');
});

test('job form data: legacy field parity with the historical wire format', () => {
  const job = buildJobRecord({
    tabId: 't', label: 'L', config: minimalJobConfig(), catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p1']), name: 'p1.png' }, { blob: new Blob(['p2']), name: 'p2.png' }] },
    ref: { blob: null, name: '', path: '', digest: null },
    sessionName: 'chapter_01',
  });
  const fd = buildJobFormData({
    job,
    engineFiles: { nvfp4: 'flux-nvfp4.safetensors' },
    encoderFiles: { fp4: 'qwen-fp4.safetensors' },
  });
  const get = (key) => fd.get(key);
  assert.equal(String(get('pipeline')), 'legacy_v0');
  assert.equal(String(get('seed')), '');
  assert.equal(String(get('prompt')), CONFIG_DEFAULTS.prompt);
  assert.equal(String(get('use_ref')), 'false');
  assert.equal(String(get('folder_name')), 'chapter_01');
  assert.equal(String(get('steps')), '2');
  assert.equal(String(get('auto_ref')), 'false');
  assert.equal(String(get('cfg')), '1');
  assert.equal(String(get('megapixels')), '1');
  assert.equal(String(get('watermark')), 'true');
  assert.equal(String(get('output_format')), 'png');
  assert.equal(String(get('unet_name')), 'flux-nvfp4.safetensors');
  assert.equal(String(get('encoder_name')), 'qwen-fp4.safetensors');
  assert.equal(String(get('use_folder_mode')), 'false');
  assert.equal(String(get('folder_path_input')), '');
  const files = fd.getAll('files');
  assert.equal(files.length, 2);
  assert.deepEqual(files.map((f) => f.name), ['p1.png', 'p2.png']);
  assert.equal(fd.get('ref_file'), null);
  assert.equal(fd.get('ref_path'), null);
});

test('job form data: captured reference content is sent as ref_file, path mode as ref_path', () => {
  const base = {
    tabId: 't', label: 'L', config: minimalJobConfig(), catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p']), name: 'p.png' }] },
    sessionName: 's',
  };
  const blobRef = buildJobFormData({
    job: buildJobRecord({ ...base, ref: { blob: new Blob(['r']), name: 'ref.png', path: '', digest: 'd' } }),
    engineFiles: {}, encoderFiles: {},
  });
  assert.equal(blobRef.get('ref_file').name, 'ref.png');
  const pathRef = buildJobFormData({
    job: buildJobRecord({ ...base, ref: { blob: null, name: '', path: '/refs/palette.png', digest: null } }),
    engineFiles: {}, encoderFiles: {},
  });
  assert.equal(String(pathRef.get('ref_path')), '/refs/palette.png');
  assert.equal(pathRef.get('ref_file'), null);
});

test('frozen queue seam: editing the tab after queueing cannot change the queued payload', () => {
  const config = { ...CONFIG_DEFAULTS, prompt: 'before', v2Spec: null };
  const job = buildJobRecord({
    tabId: 't', label: 'L', config, catalog: baseCatalog,
    input: { files: [{ blob: new Blob(['p']), name: 'p.png' }] },
    ref: { blob: null, name: '', path: '', digest: null },
    sessionName: 's',
  });
  const before = buildJobFormData({ job, engineFiles: {}, encoderFiles: {} }).get('prompt');

  // The user edits everything on the tab after queueing.
  config.prompt = 'after';
  config.steps = 99;
  config.pipeline = 'pipeline_v2';
  const after = buildJobFormData({ job, engineFiles: {}, encoderFiles: {} }).get('prompt');
  const jobAgain = buildJobFormData({ job, engineFiles: {}, encoderFiles: {} });
  assert.equal(String(before), 'before');
  assert.equal(String(after), 'before');
  assert.equal(String(jobAgain.get('steps')), '2');
  assert.equal(String(jobAgain.get('pipeline')), 'pipeline_v1', 'the frozen default is the new-tab default');
});

// ============================================================================
// Snapshot restore (config-tab patch mapper)
// ============================================================================

test('restore: mirrors legacy alias semantics and never invents values', () => {
  const patch = restoreConfigFromSnapshot({
    pipeline: 'legacy_v0',
    seed: 7,
    steps: '6',
    draft_refine: true,
    panelMode: true,
    output_format: 'jpg',
    useRefEnabled: true,
    auto_ref: true,
    restoration_variant: '',
    f2_evaluations: 3,
    f2_strength: 'native_grid:4',
  });
  assert.equal(patch.pipeline, 'legacy_v0');
  assert.equal(patch.seedMode, 'pinned');
  assert.equal(patch.pinnedSeed, '7');
  assert.equal(patch.steps, 6);
  assert.equal(patch.draftRefine, true);
  assert.equal(patch.panelMode, true);
  assert.equal(patch.outputFormat, 'jpg');
  assert.equal(patch.useRefEnabled, true);
  assert.equal(patch.autoRef, true);
  assert.equal(patch.restorationVariant, '');
  assert.deepEqual(patch.v2Spec, { evaluations: 3, strength: 'native_grid:4', draft_chroma: null });
  assert.equal('prompt' in patch, false);
  assert.equal('megapixels' in patch, false);
  assert.equal('selectedEngine' in patch, false);
});

test('restore: seed null (random run) does not force pinned mode', () => {
  const patch = restoreConfigFromSnapshot({ seed: null });
  assert.equal('seedMode' in patch, false);
  assert.equal('pinnedSeed' in patch, false);
});

test('restore: empty snapshot produces an empty patch', () => {
  assert.deepEqual(restoreConfigFromSnapshot(null), {});
  assert.deepEqual(restoreConfigFromSnapshot({}), {});
});
