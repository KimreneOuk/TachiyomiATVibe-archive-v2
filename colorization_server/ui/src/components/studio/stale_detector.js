import { readAppliedVariant } from './restoration_variant.js';
import { STOCK_PROMPTS } from './config_tabs.js';

// Stale detection: sidebar parameters vs the recorded run snapshot,
// with verification disclosure for unverified fingerprints/references.
export function computeStaleDetection({ selectedGalleryItem, sidebarSettings }) {
  const runSnapshot = selectedGalleryItem?.run;
  const submitted = runSnapshot?.submitted;

  // Unknown fingerprint guard: flagged whenever an item is selected whose run input_sha256 was not recorded
  const unknownFingerprint = Boolean(selectedGalleryItem && !runSnapshot?.input_sha256);

  if (!selectedGalleryItem || !submitted || !sidebarSettings) {
    return {
      isStale: false,
      reasons: [],
      unknownFingerprint,
      unknownReference: false,
      unknownSampling: false,
      unknownRestoration: false
    };
  }

  const diffs = [];
  const submittedIsFlux3 = submitted.engine === 'flux3pdd' || submitted.pipeline === 'flux3pdd' || runSnapshot?.pipeline === 'flux3pdd';
  const sidebarIsFlux3 = sidebarSettings.selectedEngine === 'flux3pdd' || sidebarSettings.pipeline === 'flux3pdd';

  // Run reference usage check (needed for auto_ref default prompt verification too)
  const runRefsSha = runSnapshot?.refs_sha256;
  const hasRunRefsRecord = Array.isArray(runRefsSha);
  const runUsedRef = hasRunRefsRecord
    ? runRefsSha.length > 0
    : Boolean(runSnapshot?.fingerprints?.refs_used);

  // Prompt (supports FLUX.3 per-page auto-chain default switching when unmodified)
  if (sidebarSettings.prompt !== undefined && submitted.prompt !== undefined) {
    const stockPrompts = sidebarSettings.stockPrompts || STOCK_PROMPTS;
    const isUnmodifiedAutoChainFlux3 =
      submittedIsFlux3 &&
      sidebarIsFlux3 &&
      sidebarSettings.promptDirty === false &&
      Boolean(sidebarSettings.autoRef) &&
      Boolean(submitted.auto_ref ?? submitted.autoRef) &&
      (submitted.prompt_is_default === true ||
        String(submitted.prompt).trim() === stockPrompts.flux3_no_ref.trim() ||
        String(submitted.prompt).trim() === stockPrompts.flux3_with_ref.trim());
    if (isUnmodifiedAutoChainFlux3) {
      const expectedPerPageStock = runUsedRef ? stockPrompts.flux3_with_ref : stockPrompts.flux3_no_ref;
      if (String(submitted.prompt).trim() !== String(expectedPerPageStock).trim()) {
        diffs.push('Prompt text modified');
      }
    } else if (sidebarSettings.prompt.trim() !== String(submitted.prompt).trim()) {
      diffs.push('Prompt text modified');
    }
  }

  // Steps & Resolution (model-family aware)
  if (submittedIsFlux3 && sidebarIsFlux3) {
    const submittedF3Steps = submitted.f3_steps ?? submitted.steps;
    if (
      sidebarSettings.f3Steps !== undefined &&
      submittedF3Steps !== undefined &&
      submittedF3Steps !== null &&
      String(sidebarSettings.f3Steps) !== String(submittedF3Steps)
    ) {
      diffs.push(`PDD steps changed: ${submittedF3Steps} → ${sidebarSettings.f3Steps}`);
    }
    const currentF3Mp = sidebarSettings.f3Megapixels;
    if (
      currentF3Mp !== undefined &&
      currentF3Mp !== null &&
      submitted.megapixels !== undefined &&
      submitted.megapixels !== null &&
      Number(currentF3Mp).toFixed(2) !== Number(submitted.megapixels).toFixed(2)
    ) {
      diffs.push(`Resolution changed: ${Number(submitted.megapixels).toFixed(2)} MP → ${Number(currentF3Mp).toFixed(2)} MP`);
    }
  } else if (!submittedIsFlux3 && !sidebarIsFlux3) {
    // FLUX.2 Steps
    if (
      sidebarSettings.steps !== undefined &&
      submitted.steps !== undefined &&
      Number(sidebarSettings.steps) !== Number(submitted.steps)
    ) {
      diffs.push(`Steps changed: ${submitted.steps} → ${sidebarSettings.steps}`);
    }

    // FLUX.2 CFG
    if (
      sidebarSettings.cfg !== undefined &&
      submitted.cfg !== undefined &&
      Number(sidebarSettings.cfg).toFixed(2) !== Number(submitted.cfg).toFixed(2)
    ) {
      diffs.push(`CFG changed: ${submitted.cfg} → ${sidebarSettings.cfg}`);
    }

    // FLUX.2 Megapixels
    if (
      sidebarSettings.megapixels !== undefined &&
      submitted.megapixels !== undefined &&
      Number(sidebarSettings.megapixels).toFixed(1) !== Number(submitted.megapixels).toFixed(1)
    ) {
      diffs.push(`Resolution changed: ${submitted.megapixels} MP → ${sidebarSettings.megapixels} MP`);
    }

    // FLUX.2 Pipeline
    if (
      sidebarSettings.pipeline !== undefined &&
      submitted.pipeline !== undefined &&
      sidebarSettings.pipeline !== submitted.pipeline
    ) {
      diffs.push(`Pipeline changed: ${submitted.pipeline} → ${sidebarSettings.pipeline}`);
    }
  } else if (
    sidebarSettings.pipeline !== undefined &&
    submitted.pipeline !== undefined &&
    sidebarSettings.pipeline !== submitted.pipeline
  ) {
    // Cross-family switch (e.g. FLUX.2 run vs FLUX.3 sidebar or vice versa)
    diffs.push(`Pipeline changed: ${submitted.pipeline} → ${sidebarSettings.pipeline}`);
  }

  // Engine / Quantization / Encoder
  if (
    sidebarSettings.selectedEngine !== undefined &&
    submitted.engine !== undefined &&
    sidebarSettings.selectedEngine !== submitted.engine
  ) {
    diffs.push(`FLUX engine changed: ${submitted.engine} → ${sidebarSettings.selectedEngine}`);
  }
  if (
    sidebarSettings.quantization !== undefined &&
    submitted.quantization !== undefined &&
    String(sidebarSettings.quantization) !== String(submitted.quantization)
  ) {
    diffs.push(`Quantization changed: ${submitted.quantization} → ${sidebarSettings.quantization}`);
  }
  if (
    !submittedIsFlux3 &&
    !sidebarIsFlux3 &&
    sidebarSettings.selectedEncoder !== undefined &&
    submitted.encoder !== undefined &&
    sidebarSettings.selectedEncoder !== submitted.encoder
  ) {
    diffs.push(`Text encoder changed: ${submitted.encoder} → ${sidebarSettings.selectedEncoder}`);
  }

  // V2 sampling (FLUX.2 only): compared only when the run actually recorded v2 fields -
  // studio unprefixed names are authoritative; empty/None counts as absent,
  // so absence never creates a comparison (legacy v0 runs carry null keys).
  const pickSubmitted = (primary, alias) => {
    const clean = (v) => (v === undefined || v === null || v === '' ? undefined : v);
    return clean(primary) !== undefined ? clean(primary) : clean(alias);
  };
  const submittedV2 = {
    evaluations: pickSubmitted(submitted.evaluations, submitted.f2_evaluations),
    strength: pickSubmitted(submitted.strength, submitted.f2_strength),
    draft_chroma: pickSubmitted(submitted.draft_chroma, submitted.f2_draft_chroma),
  };
  const submittedHasV2 = submittedV2.evaluations !== undefined ||
    submittedV2.strength !== undefined || submittedV2.draft_chroma !== undefined;
  if (!submittedIsFlux3 && !sidebarIsFlux3 && submittedHasV2) {
    const v2 = sidebarSettings.v2Spec || null;
    if (!v2 || typeof v2.strength !== 'string' || v2.strength === '') {
      diffs.push('V2 sampling removed or no longer complete');
    } else {
      if (submittedV2.strength !== undefined && v2.strength !== String(submittedV2.strength)) {
        diffs.push(`V2 strength changed: ${submittedV2.strength} → ${v2.strength}`);
      }
      if (submittedV2.evaluations !== undefined) {
        const submittedEvals = Number(submittedV2.evaluations);
        const currentEvals = Number(v2.evaluations);
        if (!Number.isFinite(submittedEvals)) {
          diffs.push(`V2 evaluations recorded unparseable (${String(submittedV2.evaluations)})`);
        } else if (!Number.isFinite(currentEvals) || currentEvals !== submittedEvals) {
          diffs.push(`V2 evaluations changed: ${submittedEvals} → ${String(v2.evaluations)}`);
        }
      }
      if (submittedV2.draft_chroma !== undefined) {
        const submittedChroma = Number(submittedV2.draft_chroma);
        const currentChroma = Number(v2.draft_chroma);
        if (!Number.isFinite(submittedChroma)) {
          diffs.push(`V2 draft_chroma recorded unparseable (${String(submittedV2.draft_chroma)})`);
        } else if (!Number.isFinite(currentChroma) || currentChroma !== submittedChroma) {
          diffs.push(`V2 draft_chroma changed: ${submittedChroma} → ${String(v2.draft_chroma)}`);
        }
      }
    }
  }

  if (!submittedIsFlux3 && !sidebarIsFlux3) {
    // Draft refine
    if (
      sidebarSettings.draftRefine !== undefined &&
      submitted.draft_refine !== undefined &&
      Boolean(sidebarSettings.draftRefine) !== Boolean(submitted.draft_refine)
    ) {
      diffs.push(`Draft refine ${sidebarSettings.draftRefine ? 'enabled' : 'disabled'}`);
    }

    // Draft source
    if (
      sidebarSettings.draftSource !== undefined &&
      submitted.draft_source !== undefined &&
      sidebarSettings.draftSource !== submitted.draft_source
    ) {
      diffs.push(`Draft source changed: ${submitted.draft_source} → ${sidebarSettings.draftSource}`);
    }

    // Draft style
    if (
      sidebarSettings.draftStyle !== undefined &&
      submitted.draft_style !== undefined &&
      sidebarSettings.draftStyle !== submitted.draft_style
    ) {
      diffs.push(`Draft style changed: ${submitted.draft_style} → ${sidebarSettings.draftStyle}`);
    }

    // Palette extraction (server records palette_mode on every vars() snapshot;
    // older runs without the key are never compared — absence is not evidence).
    if (
      sidebarSettings.paletteMode !== undefined &&
      submitted.palette_mode !== undefined &&
      String(sidebarSettings.paletteMode) !== String(submitted.palette_mode)
    ) {
      diffs.push(`Palette extraction changed: ${submitted.palette_mode} → ${sidebarSettings.paletteMode}`);
    }

    // Native reference conditioning
    if (
      sidebarSettings.nativeReference !== undefined &&
      submitted.native_reference !== undefined &&
      Boolean(sidebarSettings.nativeReference) !== Boolean(submitted.native_reference)
    ) {
      diffs.push(`Native reference conditioning ${sidebarSettings.nativeReference ? 'enabled' : 'disabled'}`);
    }

    // Panel mode
    if (
      sidebarSettings.panelMode !== undefined &&
      submitted.panel_mode !== undefined &&
      Boolean(sidebarSettings.panelMode) !== Boolean(submitted.panel_mode)) {
      diffs.push(`Panel mode ${sidebarSettings.panelMode ? 'enabled' : 'disabled'}`);
    }

    // Panel upscale
    if (
      sidebarSettings.panelUpscale !== undefined &&
      submitted.panel_upscale !== undefined &&
      Boolean(sidebarSettings.panelUpscale) !== Boolean(submitted.panel_upscale)
    ) {
      diffs.push(`Panel upscale ${sidebarSettings.panelUpscale ? 'enabled' : 'disabled'}`);
    }
  }

  // Input page digest comparison (if both editor and run hash are available)
  if (sidebarSettings.inputDigest && runSnapshot?.input_sha256) {
    if (sidebarSettings.inputDigest !== runSnapshot.input_sha256) {
      diffs.push('Input page image content modified');
    }
  }

  // Comprehensive seed check: distinguishes 0 from null/undefined/empty
  const currentSeed =
    sidebarSettings.seed !== undefined && sidebarSettings.seed !== null && sidebarSettings.seed !== ''
      ? Number(sidebarSettings.seed)
      : null;
  const submittedSeed =
    submitted.seed !== undefined && submitted.seed !== null && submitted.seed !== ''
      ? Number(submitted.seed)
      : null;

  if (currentSeed !== submittedSeed) {
    if (currentSeed === null && submittedSeed !== null) {
      diffs.push(`Seed pinned (${submittedSeed}) → Random`);
    } else if (currentSeed !== null && submittedSeed === null) {
      diffs.push(`Seed Random → Pinned (${currentSeed})`);
    } else {
      diffs.push(`Seed changed: ${submittedSeed} → ${currentSeed}`);
    }
  }

  // Reference checks
  const currentUseRef = Boolean(sidebarSettings.useRefEnabled ?? sidebarSettings.useRef);
  const currentAutoRef = Boolean(sidebarSettings.autoRef);
  const hasCurrentManualRef = Boolean(sidebarSettings.refDigest || sidebarSettings.refPath);

  const hasSubmittedUseRef =
    submitted.use_ref !== undefined ||
    submitted.useRef !== undefined ||
    submitted.useRefEnabled !== undefined;
  const hasSubmittedAutoRef =
    submitted.auto_ref !== undefined ||
    submitted.autoRef !== undefined;

  let unknownReference = false;

  // 1. User Intent checks (evaluated strictly when intent was recorded in submitted)
  let submittedUseRef = null;
  if (hasSubmittedUseRef) {
    submittedUseRef = Boolean(
      submitted.use_ref ?? submitted.useRef ?? submitted.useRefEnabled
    );
    if (currentUseRef !== submittedUseRef) {
      diffs.push(`Palette reference ${currentUseRef ? 'enabled' : 'disabled'}`);
    }
  }

  let submittedAutoRef = null;
  if (hasSubmittedAutoRef) {
    submittedAutoRef = Boolean(submitted.auto_ref ?? submitted.autoRef);
    if (currentAutoRef !== submittedAutoRef) {
      diffs.push(`Auto reference switch ${currentAutoRef ? 'enabled' : 'disabled'}`);
    }
  }

  // 2. Reference Consumption checks (inspecting actual snapshot refs_sha256 and fingerprints)
  const runRefHash = hasRunRefsRecord && runRefsSha.length > 0 ? runRefsSha[0] : '';

  const isAutoChainActive = currentAutoRef && (hasSubmittedAutoRef ? submittedAutoRef : true);

  if (currentUseRef) {
    if (runUsedRef) {
      // Previous run consumed a reference
      if (hasCurrentManualRef) {
        // Active sidebar has a manual reference specified
        if (sidebarSettings.refDigest) {
          if (runRefHash) {
            if (sidebarSettings.refDigest !== runRefHash) {
              diffs.push('Reference image content modified');
            }
          } else {
            unknownReference = true;
          }
        } else if (sidebarSettings.refPath) {
          const submittedRefPath = submitted.ref_path || '';
          if (submittedRefPath && sidebarSettings.refPath !== submittedRefPath) {
            diffs.push('Reference image source path changed');
          } else if (!submittedRefPath && !runRefHash) {
            unknownReference = true;
          }
        }
      } else {
        // Active sidebar has NO manual reference specified
        if (isAutoChainActive) {
          // Expected subsequent page in auto-chain mode
          if (runRefsSha && runRefsSha.length > 1) {
            // Multi-ref cannot be automatically proven in auto-chain
            unknownReference = true;
          } else if (!selectedGalleryItem?.reference_url && !selectedGalleryItem?.reference_path && !submitted.ref_path) {
            // Predecessor reference locator missing on legacy/unrecorded item
            unknownReference = true;
          }
        } else {
          // Not in auto-chain mode, but previous run consumed a reference that is now removed
          diffs.push('Reference image removed');
        }
      }
    } else {
      // Previous run consumed NO reference (e.g. first page in auto-chain, or run with no ref file)
      if (hasCurrentManualRef) {
        // Active sidebar now has a manual reference attached, which was not used in previous run
        diffs.push('Manual reference image attached (previous run consumed no reference)');
      }
    }
  } else {
    // Current has reference disabled
    if (!hasSubmittedUseRef && runUsedRef) {
      diffs.push('Reference image removed (previous run used reference)');
    }
  }

  // Unverified reference status when intent was unrecorded and reference data cannot be proven:
  // Whenever the active sidebar has a reference enabled (whether manual ref or auto-ref without manual ref)
  // and the older run record lacks submitted use_ref and refs_sha256, report unknownReference rather than claiming clean/verified.
  if (!hasSubmittedUseRef && !hasRunRefsRecord && currentUseRef) {
    unknownReference = true;
  }

  // v2 selected on both sides but the run recorded no sampling fields at all:
  // identity unverifiable — unknown, never a clean claim.
  const unknownSampling = Boolean(
    !submittedIsFlux3 &&
    !sidebarIsFlux3 &&
    submitted.pipeline === 'pipeline_v2' &&
    sidebarSettings.pipeline === 'pipeline_v2' &&
    !submittedHasV2
  );

  const submittedPipeline = submitted.pipeline ?? runSnapshot?.pipeline;
  const compareRestoration = !submittedIsFlux3 &&
    !sidebarIsFlux3 &&
    sidebarSettings.pipeline === 'pipeline_v1' &&
    submittedPipeline === 'pipeline_v1' &&
    sidebarSettings.restorationVariant !== undefined;
  let unknownRestoration = false;
  if (compareRestoration) {
    const normalize = (value) => (value === undefined || value === null
      ? ''
      : String(value).trim().toLowerCase());
    const defaultVariant = normalize(sidebarSettings.restorationDefaultVariant);
    const normalizeSelection = (value) => {
      const normalized = normalize(value);
      return normalized === defaultVariant ? '' : normalized;
    };
    const appliedVariant = readAppliedVariant(runSnapshot);
    const hasSubmittedVariant = submitted.restoration_variant !== undefined;
    const requestedVariant = hasSubmittedVariant
      ? normalizeSelection(submitted.restoration_variant)
      : undefined;
    const previousVariant = appliedVariant
      ? normalizeSelection(appliedVariant.name)
      : requestedVariant;
    if (appliedVariant && requestedVariant !== undefined && requestedVariant !== previousVariant) {
      diffs.push(`Restoration variant requested ${requestedVariant || '(default)'} but applied ${previousVariant || '(default)'}`);
    }
    if (previousVariant === undefined) {
      unknownRestoration = true;
    } else if (normalizeSelection(sidebarSettings.restorationVariant) !== previousVariant) {
      diffs.push(`Restoration variant changed: ${previousVariant || '(default)'} → ${normalizeSelection(sidebarSettings.restorationVariant) || '(default)'}`);
    }
  }

  return {
    isStale: diffs.length > 0,
    reasons: diffs,
    unknownFingerprint,
    unknownReference,
    unknownSampling,
    unknownRestoration
  };
}

// Field-wise diff between two run-submitted snapshots; unset = undefined/null/''
// on either side. Keys follow the server `submitted` shape (params.engine /
// params.encoder, no format/watermark), with aliases for client-side snapshots.
const isUnset = (v) => v === undefined || v === null || v === '';
const normalize = (v) => (isUnset(v) ? undefined : String(v).trim());
const pickField = (source, primary, alias) => {
  const primaryValue = normalize(source[primary]);
  return primaryValue !== undefined ? primaryValue : normalize(source[alias]);
};

const DIFF_FIELDS = [
  ['pipeline', null, 'Pipeline'],
  ['quantization', null, 'Quantization'],
  ['prompt', null, 'Prompt'],
  ['steps', null, 'Steps'],
  ['f3_steps', 'f3Steps', 'PDD steps'],
  ['cfg', null, 'CFG'],
  ['megapixels', null, 'Resolution'],
  ['seed', null, 'Seed'],
  ['engine', 'unet_name', 'FLUX engine'],
  ['encoder', 'encoder_name', 'Text encoder'],
  ['ref_path', null, 'Reference source'],
  ['use_ref', 'useRef', 'Reference'],
  ['auto_ref', 'autoRef', 'Auto-chain'],
  ['restoration_variant', 'restorationVariant', 'Restoration variant'],
  ['output_format', 'outputFormat', 'Output format'],
  ['draft_refine', 'draftRefine', 'Draft refine'],
  ['draft_source', 'draftSource', 'Draft source'],
  ['draft_style', 'draftStyle', 'Draft style'],
  ['palette_mode', 'paletteMode', 'Palette extraction'],
  ['native_reference', 'nativeReference', 'Native reference'],
  ['panel_mode', 'panelMode', 'Panel mode'],
  ['panel_upscale', 'panelUpscale', 'Panel upscale'],
];

export function diffRunConfigs(submittedA, submittedB) {
  const left = submittedA || {};
  const right = submittedB || {};
  const diffs = [];
  for (const [primary, alias, label] of DIFF_FIELDS) {
    const a = pickField(left, primary, alias);
    const b = pickField(right, primary, alias);
    if (a !== b && !(a === undefined && b === undefined)) {
      diffs.push({ field: primary, label, a: a ?? '(unset)', b: b ?? '(unset)' });
    }
  }
  const v2Keys = [['evaluations', 'f2_evaluations', 'V2 evaluations'], ['strength', 'f2_strength', 'V2 strength'], ['draft_chroma', 'f2_draft_chroma', 'V2 draft chroma']];
  for (const [primary, alias, label] of v2Keys) {
    const a = pickField(left, primary, alias);
    const b = pickField(right, primary, alias);
    if (a !== b && !(a === undefined && b === undefined)) {
      diffs.push({ field: primary, label, a: a ?? '(unset)', b: b ?? '(unset)' });
    }
  }
  return diffs;
}
