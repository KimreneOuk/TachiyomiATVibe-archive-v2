import React, { useState, useEffect, useRef } from 'react';
import {
  Wand2, BookOpen, Library, Database, ShieldCheck, FlaskConical,
  Moon, Sun, Globe, PanelLeftOpen, PanelRightOpen
} from 'lucide-react';

import MangaReaderView from './components/MangaReaderView';
import LibraryView from './components/LibraryView';
import BackupView from './components/BackupView';
import WatermarkView from './components/WatermarkView';
import BenchView from './components/BenchView';
import AssetDrawer from './components/studio/AssetDrawer';
import PipelineConfigSidebar from './components/studio/PipelineConfigSidebar';
import ComparisonCanvas from './components/studio/ComparisonCanvas';
import BatchProgressFloating from './components/studio/BatchProgressFloating';
import BottomDock from './components/studio/BottomDock';
import GalleryStrip from './components/studio/GalleryStrip';
import { MeasuredStageDurations, UnavailableStages } from './components/studio/StageMetrics';
import ConfigTabsBar from './components/studio/ConfigTabsBar';
import { useDockLayout } from './components/studio/useDockLayout';
import { isTerminalSseError, readSseStream } from './components/studio/sse_parser';
import { resolveRebuildFile, resolvePredecessorReference } from './components/studio/rebuild_resolver';
import { mergeGalleryEvents, galleryItemsMatch } from './components/studio/gallery_merge';
import { computeSha256Hex } from './components/studio/crypto_utils';
import {
  parseRestorationCatalog,
} from './components/studio/restoration_variant';
import {
  buildJobFormData, buildJobRecord, buildRunSnapshotConfig, releaseJobSources,
  duplicateTab, initialTabs, removeTab, renameTab, restoreConfigFromSnapshot,
  updateTabConfig, validateConfigForQueue,
} from './components/studio/config_tabs';
import {
  clearFinishedJobs, confirmJobCancelled, confirmServerIdle, createQueueState,
  enqueueJobs, hasUnconfirmedStop, markJobDone, markJobFailed, markJobRunning,
  markRebuildDetached, nextPendingJob, removePendingJob, requestCancel,
  retryJob, resumeQueue, skipJob,
} from './components/studio/queue_runner';
import { describeGenerateRejection } from './components/studio/generate_rejection';
import { TRANSLATIONS } from './i18n';

// Server may keep processing after a cancel request; wait this long for the
// job's stream to end before pausing with an explicit uncertainty disclosure.
const CANCEL_CONFIRM_TIMEOUT_MS = 30000;

// Checkpoints disponibles en ComfyUI/models/diffusion_models (server.py los resuelve por nombre)
const ENGINE_FILES = {
  fp8: 'flux-2-klein-4b-fp8.safetensors',
  nvfp4: 'flux-2-klein-4b-nvfp4.safetensors',
};

// Text encoders disponibles en ComfyUI/models/text_encoders (server.py los resuelve por nombre)
const ENCODER_FILES = {
  fp4: 'qwen_3_4b_fp4_flux2.safetensors',
  bf16: 'qwen_3_4b.safetensors',
};

export default function App() {
  const [activeTab, setActiveTab] = useState('studio');

  // Drawer / Panel Toggles
  const [isLeftOpen, setIsLeftOpen] = useState(true);
  const [isRightOpen, setIsRightOpen] = useState(true);

  // Source & Asset State
  const [inputMode, setInputMode] = useState('files');
  const [inputFiles, setInputFiles] = useState([]);
  const [folderPath, setFolderPath] = useState('');
  const [folderScannedImages, setFolderScannedImages] = useState([]);
  const [inputViewMode, setInputViewMode] = useState('list');
  const [selectedInputIndex, setSelectedInputIndex] = useState(0);
  const [currentOriginalUrl, setCurrentOriginalUrl] = useState(null);
  const [sessionName, setSessionName] = useState('manga_chapter_01');

  // Configuration tabs: each tab owns its live config (single editor source).
  const [configTabsState, setConfigTabsState] = useState(() => {
    const tabs = initialTabs();
    return { tabs, activeId: tabs[0].id };
  });
  const configTabs = configTabsState.tabs;
  const activeConfigTabId = configTabsState.activeId;
  const activeConfigTab = configTabs.find((tab) => tab.id === activeConfigTabId) || configTabs[0];
  const activeConfig = activeConfigTab.config;
  const setConfigTabs = (updater) => setConfigTabsState((prev) => ({ ...prev, tabs: updater(prev.tabs, prev.activeId) }));
  const updateActiveConfig = (patch) => setConfigTabs((tabs) => updateTabConfig(tabs, activeConfigTabId, patch));

  // Active-tab aliases keep the historical render-scope names for JSX and
  // helpers; all edits flow back through the wrapper setters above.
  const pipeline = activeConfig.pipeline;
  const v2Spec = activeConfig.v2Spec;
  const restorationVariant = activeConfig.restorationVariant;
  const seedMode = activeConfig.seedMode;
  const pinnedSeed = activeConfig.pinnedSeed;
  const prompt = activeConfig.prompt;
  const steps = activeConfig.steps;
  const cfg = activeConfig.cfg;
  const megapixels = activeConfig.megapixels;
  const selectedEngine = activeConfig.selectedEngine;
  const selectedEncoder = activeConfig.selectedEncoder;
  const draftRefine = activeConfig.draftRefine;
  const draftSource = activeConfig.draftSource;
  const draftStyle = activeConfig.draftStyle;
  const panelMode = activeConfig.panelMode;
  const panelUpscale = activeConfig.panelUpscale;
  const outputFormat = activeConfig.outputFormat;
  const watermark = activeConfig.watermark;
  const useRefEnabled = activeConfig.useRefEnabled;
  const autoRef = activeConfig.autoRef;
  const refFile = activeConfig.refFile;
  const refPath = activeConfig.refPath;
  const refDigest = activeConfig.refDigest;

  // Wrapper setters keep the historical per-field names, so every child
  // component contract stays unchanged while edits land in the active tab.
  const setPipeline = (v) => updateActiveConfig({ pipeline: v });
  const setV2Spec = (v) => updateActiveConfig({ v2Spec: v });
  const setRestorationVariant = (v) => updateActiveConfig({ restorationVariant: v });
  const setSeedMode = (v) => updateActiveConfig({ seedMode: v });
  const setPinnedSeed = (v) => updateActiveConfig({ pinnedSeed: v });
  const setPrompt = (v) => updateActiveConfig({ prompt: v });
  const setSteps = (v) => updateActiveConfig({ steps: v });
  const setCfg = (v) => updateActiveConfig({ cfg: v });
  const setMegapixels = (v) => updateActiveConfig({ megapixels: v });
  const setSelectedEngine = (v) => updateActiveConfig({ selectedEngine: v });
  const setSelectedEncoder = (v) => updateActiveConfig({ selectedEncoder: v });
  const setDraftRefine = (v) => updateActiveConfig({ draftRefine: v });
  const setDraftSource = (v) => updateActiveConfig({ draftSource: v });
  const setDraftStyle = (v) => updateActiveConfig({ draftStyle: v });
  const setPaletteMode = (v) => updateActiveConfig({ paletteMode: v });
  const setNativeReference = (v) => updateActiveConfig({ nativeReference: v });
  const setPanelMode = (v) => updateActiveConfig({ panelMode: v });
  const setPanelUpscale = (v) => updateActiveConfig({ panelUpscale: v });
  const setOutputFormat = (v) => updateActiveConfig({ outputFormat: v });
  const setWatermark = (v) => updateActiveConfig({ watermark: v });
  const setUseRefEnabled = (v) => updateActiveConfig({ useRefEnabled: v });
  const setAutoRef = (v) => updateActiveConfig({ autoRef: v });
  const setRefFile = (v) => updateActiveConfig({ refFile: v });
  const setRefPath = (v) => updateActiveConfig({ refPath: v });

  const [catalog, setCatalog] = useState([
    {
      id: 'legacy_v0',
      name: 'Legacy (shipped FLUX.2 Klein)',
      available: true,
      experimental: false,
      summary: 'Shipped FLUX.2 Klein pipeline: palette/chapter refs, optional MCV2 draft refine, ComfyUI generation, restore_native_ink, optional panel stitch.',
      stage_differences: '',
      unavailable_reason: ''
    },
    {
      id: 'pipeline_v1',
      name: 'Clean post',
      available: true,
      experimental: true,
      summary: 'Clean post — delivers raw FLUX output unless a restoration variant is selected.',
      stage_differences: 'Experimental Stage 6 isolation adapter: preserves legacy_v0 draft, FLUX pass, and refine-only restoration scope; supports configurable guided-filter and ink/luminance profiles without mutating vendored globals. Unset restoration variant delivers raw FLUX output (raw_flux delivery default); named variants are experimental selections. Subject to the baseline comparison gate.',
      unavailable_reason: ''
    },
    {
      id: 'pipeline_v2',
      name: 'Decoupled FLUX',
      available: false,
      experimental: true,
      summary: 'Experimental decoupled refine sampler: exact 1-4 evaluations x separate strength (gated).',
      stage_differences: 'Implemented in this build; availability gated on baseline approval. Selecting it is rejected; legacy_v0 and pipeline_v1 are untouched.',
      unavailable_reason: 'implemented in this build; experimental — availability gated on baseline approval (no unmeasured defaults)'
    },
    {
      id: 'pipeline_v3',
      name: 'MAGIv2 cast',
      available: false,
      experimental: false,
      summary: 'MAGIv2 cast pipeline.',
      stage_differences: 'User-described intent: MAGIv2 cast pipeline. Not implemented in this build.',
      unavailable_reason: 'not implemented in this build'
    }
  ]);

  // Canvas & Comparison State
  const [comparisonMode, setComparisonMode] = useState('slider');
  const [gallery, setGallery] = useState([]);
  const [selectedGalleryItem, setSelectedGalleryItem] = useState(null);
  const [compareItem, setCompareItem] = useState(null);

  // Batch Progress & Connection State
  const [isGenerating, setIsGenerating] = useState(false);
  const [isCapturingJob, setIsCapturingJob] = useState(false);
  const [refPreviewUrl, setRefPreviewUrl] = useState(null);
  const [batchProgress, setBatchProgress] = useState({
    status: '',
    stats: { done: 0, total: 0, percent: 0, elapsed: '00:00', eta: '--:--', stage: '', current_file: '' }
  });
  const [comfyConnected, setComfyConnected] = useState(false);
  const [comfyAddr, setComfyAddr] = useState('127.0.0.1:8188');

  // UI / Localization / Notifications
  const [lang, setLang] = useState(() => localStorage.getItem('manga-lang') || 'en');
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem('cozy-dm-pub-global') === '1');
  const [toasts, setToasts] = useState([]);

  const activeRunSnapshotRef = useRef(null);
  const currentRunIdRef = useRef(0);
  const queueStateRef = useRef(createQueueState());
  const [queueState, setQueueStateOnly] = useState(createQueueState());
  const drainGuardRef = useRef(false);
  const cancelWatchRef = useRef(null);

  // Ref mirrors for the async drain loop: the loop never reads render-scope
  // state, so no stale closure can observe a superseded queue or config.
  const setQueueState = (updater) => setQueueStateOnly((prev) => {
    const next = typeof updater === 'function' ? updater(prev) : updater;
    queueStateRef.current = next;
    return next;
  });

  // Reference preview follows the active tab's captured File; revoked on change.
  useEffect(() => {
    const file = activeConfig.refFile;
    if (!file) {
      setRefPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setRefPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [activeConfig.refFile, activeConfigTabId]);

  // Bottom dock layout behavior (collapse/resize/auto-open) lives in the
  // useDockLayout hook; App supplies only the live content count.
  const dockLayout = useDockLayout({
    contentCount: gallery.length + queueState.jobs.length + (isGenerating ? 1 : 0),
  });
  const { tab: dockTab, setTab: setDockTab, collapsed: dockCollapsed, setCollapsed: setDockCollapsed, height: dockHeight, setHeight: setDockHeight, openTab: openDockTab } = dockLayout;
  const dockActiveCount = queueState.jobs.filter(
    (job) => job.status === 'pending' || job.status === 'running'
  ).length;
  const dockBusy = isGenerating || queueState.status === 'running' || queueState.status === 'cancelling';

  // Reference digest is derived content identity, recomputed for the tab that
  // owns the File; the captured tabId guards against a mid-hash tab switch.
  useEffect(() => {
    const tabId = activeConfigTabId;
    const file = activeConfig.refFile;
    let isMounted = true;
    if (file) {
      computeSha256Hex(file)
        .then((hash) => {
          if (isMounted) setConfigTabs((tabs) => updateTabConfig(tabs, tabId, { refDigest: hash }));
        })
        .catch(() => {
          if (isMounted) setConfigTabs((tabs) => updateTabConfig(tabs, tabId, { refDigest: null }));
        });
    } else {
      setConfigTabs((tabs) => updateTabConfig(tabs, tabId, { refDigest: null }));
    }
    return () => {
      isMounted = false;
    };
  }, [activeConfig.refFile, activeConfigTabId]);

  const t = TRANSLATIONS[lang] || TRANSLATIONS.en;
  const restorationCatalog = parseRestorationCatalog(catalog.find((entry) => entry.id === 'pipeline_v1') || null);
  // Cancel must stay reachable for rebuilds and possibly-stale server work.
  const cancelVisible = isGenerating || ['cancelling', 'paused'].includes(queueState.status);

  const toggleLanguage = () => {
    const nextLang = lang === 'en' ? 'es' : 'en';
    setLang(nextLang);
    localStorage.setItem('manga-lang', nextLang);
  };

  const addToast = (message, type = 'info') => {
    const id = Date.now();
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 4000);
  };

  const checkStatus = async () => {
    try {
      const resp = await fetch('/api/status');
      if (resp.ok) {
        const data = await resp.json();
        setComfyConnected(data.comfy_connected);
        setComfyAddr(data.comfy_address);
      }
    } catch {
      setComfyConnected(false);
    }
  };

  // Fetch pipeline catalog from backend capabilities (actual route: /api/lan/v1/capabilities or /api/bench/engines)
  const fetchCatalog = async () => {
    try {
      let resp = await fetch('/api/lan/v1/capabilities');
      if (!resp.ok) {
        resp = await fetch('/api/bench/engines');
      }
      if (resp.ok) {
        const data = await resp.json();
        if (Array.isArray(data.pipelines) && data.pipelines.length > 0) {
          setCatalog(data.pipelines);
        }
      }
    } catch {
      // Keep shipped fallback catalog on transient capability fetch error
    }
  };

  useEffect(() => {
    checkStatus();
    fetchCatalog();
    const interval = setInterval(checkStatus, 15000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (darkMode) {
      document.body.classList.add('dark');
      document.body.classList.remove('light');
      localStorage.setItem('cozy-dm-pub-global', '1');
    } else {
      document.body.classList.remove('dark');
      document.body.classList.add('light');
      localStorage.setItem('cozy-dm-pub-global', '0');
    }
  }, [darkMode]);

  // Folder scanning
  useEffect(() => {
    if (inputMode === 'folder' && folderPath.trim()) {
      const timer = setTimeout(async () => {
        try {
          const resp = await fetch(`/api/scan_folder?folder_path=${encodeURIComponent(folderPath.trim())}`);
          if (resp.ok) {
            const data = await resp.json();
            const imgs = data.images || [];
            setFolderScannedImages(imgs);
            setSelectedInputIndex(0);
            if (imgs.length > 0) {
              setCurrentOriginalUrl(imgs[0].url);
            } else {
              setCurrentOriginalUrl(null);
            }
          }
        } catch (e) {
          console.error('Error scanning folder:', e);
        }
      }, 400);
      return () => clearTimeout(timer);
    } else if (inputMode === 'folder') {
      setFolderScannedImages([]);
      setCurrentOriginalUrl(null);
    }
  }, [inputMode, folderPath]);

  // Object URL lifecycle cleanup
  const prevObjectUrlsRef = useRef([]);
  const trackObjectUrl = (url) => {
    if (url && url.startsWith('blob:')) {
      prevObjectUrlsRef.current.push(url);
    }
    return url;
  };

  const cleanupObjectUrls = () => {
    prevObjectUrlsRef.current.forEach((u) => {
      try {
        URL.revokeObjectURL(u);
      } catch {}
    });
    prevObjectUrlsRef.current = [];
  };

  useEffect(() => {
    return () => cleanupObjectUrls();
  }, []);

  const handleInputFilesChange = (files) => {
    cleanupObjectUrls();
    const fileList = files ? Array.from(files) : [];
    setInputFiles(fileList);
    setSelectedInputIndex(0);
    if (fileList.length > 0) {
      const firstUrl = trackObjectUrl(URL.createObjectURL(fileList[0]));
      setCurrentOriginalUrl(firstUrl);
    } else {
      setCurrentOriginalUrl(null);
    }
  };

  const handleRemoveInputFile = (indexToRemove) => {
    const updated = inputFiles.filter((_, idx) => idx !== indexToRemove);
    setInputFiles(updated);
    if (updated.length > 0) {
      const nextIndex = Math.min(selectedInputIndex, updated.length - 1);
      setSelectedInputIndex(nextIndex);
      setCurrentOriginalUrl(trackObjectUrl(URL.createObjectURL(updated[nextIndex])));
    } else {
      setSelectedInputIndex(0);
      setCurrentOriginalUrl(null);
    }
  };

  const handleClearInputFiles = () => {
    cleanupObjectUrls();
    setInputFiles([]);
    setSelectedInputIndex(0);
    setCurrentOriginalUrl(null);
  };

  const handleSelectInputItem = (idx) => {
    setSelectedInputIndex(idx);
    if (inputMode === 'files' && inputFiles[idx]) {
      setCurrentOriginalUrl(trackObjectUrl(URL.createObjectURL(inputFiles[idx])));
    } else if (inputMode === 'folder' && folderScannedImages[idx]) {
      setCurrentOriginalUrl(folderScannedImages[idx].url);
    }
  };

  // Cast v3 analyze needs the current page's bytes; files mode already holds
  // the File, folder mode re-fetches the served preview URL.
  const handleCastResolvePageBlob = async () => {
    const file = inputMode === 'files' ? inputFiles[selectedInputIndex] : null;
    if (file) return file;
    if (!currentOriginalUrl) throw new Error('No page is selected');
    const resp = await fetch(currentOriginalUrl);
    if (!resp.ok) throw new Error(`Could not load page image (${resp.status})`);
    return await resp.blob();
  };

  const handleRefFileChange = (file) => {
    setRefFile(file);
    if (file) {
      setRefPath('');
      setUseRefEnabled(true);
    }
  };

  const handleClearRef = () => {
    setRefFile(null);
    setRefPath('');
  };

  const handlePickFolder = async () => {
    try {
      const resp = await fetch('/api/pick_folder');
      if (resp.ok) {
        const data = await resp.json();
        if (data.folder_path) {
          setInputMode('folder');
          setFolderPath(data.folder_path);
          addToast(t.toastFolderOk, 'success');
        }
      }
    } catch {
      addToast(t.toastFolderErr, 'error');
    }
  };

  const handleReapplyConfig = (cfgSnapshot) => {
    if (!cfgSnapshot) return;
    const patch = restoreConfigFromSnapshot(cfgSnapshot);
    if (Object.keys(patch).length === 0) return;
    updateActiveConfig(patch);
    addToast('Run parameters restored to settings panel', 'success');
  };

  const handlePinSeed = (seedValue) => {
    if (seedValue === undefined || seedValue === null) return;
    setSeedMode('pinned');
    setPinnedSeed(String(seedValue));
    addToast(`Pinned seed ${seedValue} for reproducible generation`, 'success');
  };

  const handleCompareWith = (item) => {
    setCompareItem((prev) => (galleryItemsMatch(prev, item) ? null : item));
  };

  // Frozen-content capture for queued jobs: uploaded File objects are already
  // in memory; folder pages and path references are fetched at enqueue time,
  // because a path or folder alone can change between queueing and running.
  const captureJobInput = async () => {
    if (inputMode === 'files') {
      return { files: inputFiles.map((file) => ({ blob: file, name: file.name })) };
    }
    const files = [];
    for (const img of folderScannedImages) {
      const resp = await fetch(img.url);
      if (!resp.ok) {
        throw new Error(`Could not capture page '${img.name}' (HTTP ${resp.status}) — queueing refused`);
      }
      files.push({ blob: await resp.blob(), name: img.name });
    }
    return { files };
  };

  const captureJobRef = async () => {
    if (!activeConfig.useRefEnabled) return { blob: null, name: '', path: '', digest: null };
    if (activeConfig.refFile) {
      return { blob: activeConfig.refFile, name: activeConfig.refFile.name, path: '', digest: activeConfig.refDigest };
    }
    if (activeConfig.refPath) {
      const resp = await fetch(`/api/media?path=${encodeURIComponent(activeConfig.refPath)}`);
      if (!resp.ok) {
        throw new Error(`Could not capture reference content (HTTP ${resp.status}) — queueing refused`);
      }
      return {
        blob: await resp.blob(),
        name: activeConfig.refPath.split(/[\\/]/).pop() || 'reference',
        path: activeConfig.refPath,
        digest: activeConfig.refDigest,
      };
    }
    return { blob: null, name: '', path: '', digest: null };
  };

  // Rebuild ONLY the selected gallery page — preserving verified predecessor reference or user manual ref
  const handleRebuildPage = async (itemToRebuild) => {
    if (!itemToRebuild) return;
    if (isGenerating || ['running', 'cancelling'].includes(queueStateRef.current.status)) {
      addToast('A generation is in progress — wait for it to finish or cancel before rebuilding', 'warning');
      return;
    }

    const validation = validateConfigForQueue({ config: activeConfig, catalog });
    if (!validation.ok) {
      addToast(validation.errors.join(' '), 'warning');
      return;
    }

    // Admission gate: the server slot must be provably free before a rebuild.
    const availability = await probeServerAvailability();
    if (availability !== 'idle') {
      addToast(availability === 'busy'
        ? 'Server reports an active generation — rebuild refused'
        : 'Server availability unknown — rebuild refused to avoid concurrent batches', 'warning');
      return;
    }

    let resolvedRefFile = null;

    if (!activeConfig.useRefEnabled) {
      // Reference explicitly disabled by user in sidebar:
      // Must not resolve or attach predecessor or claim reference used; respect explicit unguided request.
      addToast(`Rebuilding page: ${itemToRebuild.name}...`, 'info');
    } else {
      const hasManualRef = Boolean(activeConfig.refFile || activeConfig.refPath);
      if (hasManualRef) {
        // 1. User has an active manual reference explicitly configured in sidebar:
        // Respect explicit current manual reference changes as user intent and accurately disclose it.
        resolvedRefFile = activeConfig.refFile;
        addToast(`Rebuilding '${itemToRebuild.name}' with manual reference override...`, 'info');
      } else {
        // 2. Reference enabled, but no manual reference in sidebar: check if item originally consumed a predecessor reference
        const { refFile: predecessorFile, error: refError } = await resolvePredecessorReference({
          itemToRebuild,
          gallery
        });

        if (refError) {
          addToast(refError, 'warning');
          return;
        }

        if (predecessorFile) {
          resolvedRefFile = predecessorFile;
          addToast(`Rebuilding '${itemToRebuild.name}' with verified predecessor reference...`, 'info');
        } else {
          addToast(`Rebuilding page: ${itemToRebuild.name}...`, 'info');
        }
      }
    }

    const { targetFile, error } = await resolveRebuildFile({
      itemToRebuild,
      inputMode,
      inputFiles
    });

    if (error || !targetFile) {
      addToast(error || 'Cannot rebuild: original page file is unavailable', 'warning');
      return;
    }

    const formData = buildRebuildFormData(targetFile, resolvedRefFile);
    executeRebuild(formData, itemToRebuild);
  };

  const buildRebuildFormData = (targetFile, resolvedRefFile) => {
    const job = buildJobRecord({
      tabId: activeConfigTabId,
      label: `rebuild ${targetFile.name}`,
      config: activeConfig,
      catalog,
      input: { files: [{ blob: targetFile, name: targetFile.name }] },
      ref: resolvedRefFile
        ? { blob: resolvedRefFile, name: resolvedRefFile.name || 'reference', path: '', digest: null }
        : { blob: null, name: '', path: activeConfig.refPath, digest: null },
      sessionName,
    });
    return buildJobFormData({ job, engineFiles: ENGINE_FILES, encoderFiles: ENCODER_FILES });
  };

  const handleStartGenerate = async () => {
    if (isCapturingJob) {
      addToast('Still capturing sources for the previous queue request', 'warning');
      return;
    }
    const queueOwnsGeneration = ['running', 'cancelling'].includes(queueStateRef.current.status);
    if (isGenerating && !queueOwnsGeneration) {
      addToast('A rebuild is running — wait for it to finish before queueing', 'warning');
      return;
    }
    if (queueStateRef.current.status === 'cancelling') {
      addToast('Waiting for server cancellation to confirm — queueing is paused', 'warning');
      return;
    }
    if (inputMode === 'files' && !inputFiles.length) {
      addToast(t.toastReqPages, 'warning');
      return;
    }
    if (inputMode === 'folder') {
      if (!folderPath.trim()) {
        addToast(t.toastReqFolder, 'warning');
        return;
      }
      if (!folderScannedImages.length) {
        addToast('Folder has no scanned pages — queueing captures page contents at enqueue time', 'warning');
        return;
      }
    }
    const validation = validateConfigForQueue({ config: activeConfig, catalog });
    if (!validation.ok) {
      addToast(validation.errors.join(' '), 'warning');
      return;
    }
    if (activeConfig.useRefEnabled && !activeConfig.refFile && !activeConfig.refPath && !activeConfig.autoRef) {
      addToast(t.toastReqRef, 'warning');
      return;
    }

    // Admission gate: when this start is not dispatched by our own queue, the
    // server slot must be provably free — fail-closed when it cannot be shown.
    if (!queueOwnsGeneration) {
      const availability = await probeServerAvailability();
      if (availability === 'busy') {
        addToast('Server reports an active generation — START refused', 'warning');
        return;
      }
      if (availability === 'unknown') {
        addToast('Server availability unknown (no studio_busy flag) — START refused to avoid concurrent batches', 'warning');
        return;
      }
    }

    setIsCapturingJob(true);
    try {
      const input = await captureJobInput();
      const ref = await captureJobRef();
      const pageLabel = `${input.files.length} page${input.files.length === 1 ? '' : 's'} captured`;
      const job = buildJobRecord({
        tabId: activeConfigTabId,
        label: `${activeConfigTab.name} · ${pageLabel}`,
        config: activeConfig,
        catalog,
        input,
        ref,
        sessionName,
      });
      setQueueState((s) => enqueueJobs(s, [job]));
      ensureDraining();
      const pausedNotice = queueStateRef.current.status === 'paused' ? ' (queue paused — Resume to start)' : '';
      addToast(`Queued '${activeConfigTab.name}' — ${pageLabel}${pausedNotice}`, 'success');
    } catch (err) {
      addToast(err?.message || 'Could not capture job sources — nothing was queued', 'error');
    } finally {
      setIsCapturingJob(false);
    }
  };

  const executeRebuild = async (formData, itemToRebuild) => {
    setIsGenerating(true);
    const thisRunId = ++currentRunIdRef.current;
    const controller = new AbortController();
    cancelWatchRef.current = { jobId: null, controller, timer: null, terminal: false };
    const watch = cancelWatchRef.current;
    const rebuildState = { lastReplacedIndex: -1, stableRebuiltId: null };
    const runSnapshot = buildRunSnapshotConfig({ config: activeConfig, catalog });
    activeRunSnapshotRef.current = runSnapshot;

    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      // 400 is a preflight refusal; 409 is the single-flight conflict; the
      // server's message passes through verbatim either way.
      if (!response.ok) {
        let errDetail = `Generation request rejected (HTTP ${response.status})`;
        try {
          const errJson = await response.json();
          errDetail = errJson.error || errDetail;
        } catch {}
        addToast(describeGenerateRejection(response.status, errDetail), 'error');
        setIsGenerating(false);
        return;
      }

      // Robust buffered SSE streaming with multi-byte UTF-8 boundary & late event guards
      await readSseStream(response, (data) => {
        if (watch.terminal) return;
        setBatchProgress({
          status: data.status || '',
          stats: data.stats || {},
        });
        if (data.status && data.status.includes('❌')) {
          addToast(data.status, 'error');
        }
        if (data.gallery && data.gallery.length) {
          setGallery((prevGallery) => {
            const { updatedGallery, merged } = mergeGalleryEvents({
              prevGallery,
              incomingGallery: data.gallery,
              isSingleRebuild: true,
              itemToRebuild,
              activeSnapshot: activeRunSnapshotRef.current,
              rebuildState
            });
            const latest = merged[merged.length - 1];
            setSelectedGalleryItem(latest);
            if (latest?.original_url) {
              setCurrentOriginalUrl(latest.original_url);
            }
            return updatedGallery;
          });
        }
      }, {
        signal: controller.signal,
        runToken: thisRunId,
        isCurrentRun: (token) => token === currentRunIdRef.current
      });
      // Stream ended before the watchdog fired: any pending cancel request is
      // confirmed by this server-side stop.
      if (cancelWatchRef.current === watch && !watch.terminal) {
        watch.terminal = true;
        if (watch.timer) clearTimeout(watch.timer);
      }
    } catch {
      if (controller.signal.aborted) return;
      addToast(t.toastGenError || 'Server connection error during generation', 'error');
    } finally {
      if (cancelWatchRef.current === watch) cancelWatchRef.current = null;
      if (thisRunId === currentRunIdRef.current) {
        setIsGenerating(false);
      }
    }
  };

  // Queue executor: one immutable job record per run; all data comes from the
  // record (never render-scope state), so a stale closure cannot drift it.
  const runJob = async (job) => {
    setQueueState((s) => markJobRunning(s, job.id));
    const thisRunId = ++currentRunIdRef.current;
    const controller = new AbortController();
    cancelWatchRef.current = { jobId: job.id, controller, timer: null, terminal: false };
    setIsGenerating(true);
    activeRunSnapshotRef.current = job.runSnapshot;
    try {
      const formData = buildJobFormData({ job, engineFiles: ENGINE_FILES, encoderFiles: ENCODER_FILES });
      let terminalError = null;
      const response = await fetch('/api/generate', { method: 'POST', body: formData, signal: controller.signal });
      if (!response.ok) {
        let errDetail = `Generation request rejected (HTTP ${response.status})`;
        try {
          const errJson = await response.json();
          errDetail = errJson.error || errDetail;
        } catch {}
        const reason = describeGenerateRejection(response.status, errDetail);
        setQueueState((s) => markJobFailed(s, job.id, reason));
        addToast(`${reason} (${job.label})`, 'error');
        return;
      }
      await readSseStream(response, (data) => {
        const watch = cancelWatchRef.current;
        if (watch?.jobId === job.id && watch.terminal) return;
        setBatchProgress({ status: data.status || '', stats: data.stats || {} });
        if (data.status && data.status.includes('❌')) {
          if (isTerminalSseError(data)) terminalError = data.status;
          addToast(data.status, 'error');
        }
        if (data.gallery && data.gallery.length) {
          setGallery((prevGallery) => {
            const { updatedGallery, merged } = mergeGalleryEvents({
              prevGallery,
              incomingGallery: data.gallery,
              activeSnapshot: activeRunSnapshotRef.current,
              mergeMode: 'accumulate',
            });
            const latest = merged[merged.length - 1];
            setSelectedGalleryItem(latest);
            if (latest?.original_url) {
              setCurrentOriginalUrl(latest.original_url);
            }
            return updatedGallery;
          });
        }
      }, {
        signal: controller.signal,
        runToken: thisRunId,
        isCurrentRun: (token) => token === currentRunIdRef.current
      });
      // Stream ended: a pending cancel request makes this the server-side stop
      // confirmation; a terminal server error fails the job verbatim; sources
      // are released only for terminal-accepted states that cannot re-run.
      const watch = cancelWatchRef.current;
      if (watch?.jobId === job.id && !watch.terminal) {
        if (watch.timer) clearTimeout(watch.timer);
        watch.terminal = true;
        if (queueStateRef.current.status === 'cancelling') {
          setQueueState((s) => confirmJobCancelled(s, job.id, false));
          addToast(`Cancellation confirmed — queue paused at '${job.label}'`, 'warning');
        } else if (terminalError) {
          setQueueState((s) => markJobFailed(s, job.id, terminalError));
        } else {
          setQueueState((s) => transitionAndRelease(s, job.id, markJobDone));
        }
      }
    } catch {
      if (controller.signal.aborted) return;
      setQueueState((s) => markJobFailed(s, job.id, 'Server connection error during generation'));
      addToast(`Connection error (${job.label}) — queue paused`, 'error');
    } finally {
      if (cancelWatchRef.current?.jobId === job.id) cancelWatchRef.current = null;
      if (thisRunId === currentRunIdRef.current) setIsGenerating(false);
    }
  };

  const drainQueue = async () => {
    if (drainGuardRef.current) return;
    drainGuardRef.current = true;
    try {
      while (queueStateRef.current.status === 'running') {
        const job = nextPendingJob(queueStateRef.current);
        if (!job) {
          setQueueState((s) => ({ ...s, status: 'idle' }));
          break;
        }
        await runJob(job);
      }
    } finally {
      drainGuardRef.current = false;
    }
  };

  const ensureDraining = () => {
    if (!drainGuardRef.current) drainQueue();
  };

  const startCancelWatchdog = (jobId) => {
    const watch = cancelWatchRef.current;
    if (!watch || watch.jobId !== jobId) return;
    watch.timer = setTimeout(() => {
      if (cancelWatchRef.current !== watch || watch.terminal) return;
      watch.terminal = true;
      watch.controller.abort();
      if (jobId === null) {
        // Rebuild run: no job record — the disclosure lives at queue level.
        setQueueState((s) => markRebuildDetached(s));
        addToast('Server did not confirm cancellation in 30s — rebuild detached; verify the server is idle before starting anything', 'warning');
      } else {
        setQueueState((s) => confirmJobCancelled(s, jobId, true));
        addToast('Server did not confirm cancellation in 30s — job detached; verify the server is idle before resuming', 'warning');
      }
    }, CANCEL_CONFIRM_TIMEOUT_MS);
  };

  // Applies a queue transition, then releases that one job's captured
  // sources at the job level — never at queue-state level.
  const transitionAndRelease = (state, jobId, transition) => {
    const next = transition(state, jobId);
    return { ...next, jobs: next.jobs.map((j) => (j.id === jobId ? releaseJobSources(j) : j)) };
  };

  // Server availability probe: 'idle' | 'busy' | 'unknown'. Admissions are
  // fail-closed on 'unknown' — a backend that cannot prove the slot is free
  // (older process, no studio_busy flag) must not start concurrent batches.
  const probeServerAvailability = async () => {
    try {
      const resp = await fetch('/api/status');
      if (resp.ok) {
        const data = await resp.json().catch(() => ({}));
        if (data.studio_busy === false) return 'idle';
        if (data.studio_busy === true) return 'busy';
      }
    } catch {}
    return 'unknown';
  };

  // After an unconfirmed stop the server may still be processing; the queue
  // may only resume once the server reports idle (studio_busy flag; absent
  // flags or unreachable servers keep the queue paused with honest reasons).
  const confirmServerIdleThenResume = async () => {
    const availability = await probeServerAvailability();
    if (availability === 'idle') {
      setQueueState((s) => confirmServerIdle(s));
      return true;
    }
    if (availability === 'busy') {
      addToast('Server reports it is still busy — queue stays paused', 'warning');
    } else {
      addToast('Server did not report an idle state — queue stays paused until availability is confirmed', 'warning');
    }
    return false;
  };

  const handleQueueAction = async (action, jobId) => {
    const gatedByUnconfirmedStop = hasUnconfirmedStop(queueStateRef.current)
      && ['retry', 'skip', 'resume'].includes(action);
    if (gatedByUnconfirmedStop && !(await confirmServerIdleThenResume())) return;
    if (action === 'retry') {
      setQueueState((s) => retryJob(s, jobId));
      ensureDraining();
    } else if (action === 'skip') {
      setQueueState((s) => transitionAndRelease(s, jobId, skipJob));
      ensureDraining();
    } else if (action === 'resume') {
      setQueueState((s) => resumeQueue(s));
      ensureDraining();
    } else if (action === 'remove') {
      setQueueState((s) => removePendingJob(s, jobId));
    } else if (action === 'clearFinished') {
      setQueueState((s) => clearFinishedJobs(s));
    }
  };

  // Cancel always reaches the server (rebuilds and possibly-stale server work
  // included); pending jobs are never wiped here — per-job remove is explicit.
  const handleCancelGenerate = async () => {
    const current = queueStateRef.current;
    const runningJob = current.jobs.find((job) => job.status === 'running');
    if (runningJob && current.status === 'running') {
      setQueueState((s) => requestCancel(s));
      startCancelWatchdog(runningJob.id);
    } else if (isGenerating) {
      // A rebuild owns the server slot — arm the same watchdog against it.
      startCancelWatchdog(null);
    }
    try {
      const resp = await fetch('/api/cancel', { method: 'POST' });
      if (resp.ok) {
        const data = await resp.json().catch(() => ({}));
        addToast(data.message || t.toastCancelReq || 'Cancellation requested', 'warning');
      } else {
        addToast('Cancellation request could not be delivered to server', 'warning');
      }
    } catch {
      addToast('Network error while requesting cancellation — waiting for the current job to end', 'error');
    }
  };

  // Keyboard shortcut Ctrl+Enter to start generation
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        handleStartGenerate();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [inputMode, inputFiles, folderPath, folderScannedImages, sessionName, activeConfig, catalog, activeConfigTab, queueState.status, isCapturingJob, isGenerating]);

  // Bottom dock content composition: existing gallery strip, the queue panel,
  // and run-reported stage telemetry. Null content shows the dock's honest
  // empty text; no invented logs, metrics or banks.
  const dockTabs = [
    {
      id: 'history',
      label: t?.galleryTitle || 'History',
      count: gallery.length,
      content: (
        <GalleryStrip
          gallery={gallery}
          selectedGalleryItem={selectedGalleryItem}
          onSelectGalleryItem={(item) => {
            setSelectedGalleryItem(item);
            if (item.original_url) {
              setCurrentOriginalUrl(item.original_url);
            }
          }}
          onUseAsReference={(item) => {
            setRefPath(item.full_path);
            setRefFile(null);
            setUseRefEnabled(true);
            addToast(t.toastRefPinned, 'success');
          }}
          onCompareWith={handleCompareWith}
          compareItem={compareItem}
          t={t}
        />
      ),
      emptyText: 'No results yet — completed runs appear here.',
    },
    {
      id: 'queue',
      label: 'Queue',
      count: dockActiveCount,
      dot: dockBusy,
      content: (isGenerating || batchProgress.status || queueState.jobs.length > 0 || queueState.rebuildUnconfirmed) ? (
        <BatchProgressFloating
          isGenerating={isGenerating}
          batchProgress={batchProgress}
          sessionName={sessionName}
          queueStatus={queueState.status}
          queueJobs={queueState.jobs}
          rebuildUnconfirmed={queueState.rebuildUnconfirmed}
          onQueueAction={handleQueueAction}
          t={t}
        />
      ) : null,
      emptyText: 'No active or queued jobs.',
    },
    {
      id: 'stages',
      label: 'Stages',
      content: (selectedGalleryItem?.artifacts?.wall_secs || selectedGalleryItem?.artifacts?.unavailable) ? (
        <div className="space-y-3">
          <MeasuredStageDurations artifacts={selectedGalleryItem.artifacts} />
          <UnavailableStages artifacts={selectedGalleryItem.artifacts} />
        </div>
      ) : null,
      emptyText: selectedGalleryItem
        ? 'This run reported no measured stage timings.'
        : 'Select a completed result to see its measured stage durations.',
    },
  ];

  return (
    <div className="h-screen w-screen flex flex-col bg-[var(--bg-root)] text-[var(--text-main)] overflow-hidden font-sans">
      {/* Top Header */}
      <header className="h-14 border-b border-[var(--border)] bg-[var(--bg-panel)] flex items-center justify-between px-5 shrink-0 z-40 shadow-xs">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-emerald-500 via-teal-600 to-indigo-600 flex items-center justify-center text-white font-black text-base shadow-sm">
            🎨
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="font-bold text-base text-[var(--text-main)] leading-tight tracking-tight">
                {t.title}
              </h1>
              <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 text-[10px] font-bold font-mono border border-emerald-500/20">
                Studio
              </span>
              <span className="text-[var(--text-dim)] font-mono text-xs" aria-hidden="true">›</span>
              <span className="text-xs font-mono text-[var(--text-soft)] truncate max-w-[220px]" title={sessionName}>
                {sessionName}
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            onClick={() => openDockTab('queue')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border transition-all cursor-pointer ${
              dockBusy
                ? 'bg-[var(--accent-glow)] text-[var(--accent)] border-[var(--accent)]/30'
                : 'bg-[var(--bg-input)] text-[var(--text-soft)] border-[var(--border)] hover:text-[var(--text-main)]'
            }`}
            title="Open queue in bottom dock"
          >
            <span className={`w-2 h-2 rounded-full ${dockBusy ? 'bg-[var(--accent)] animate-pulse' : 'bg-[var(--text-dim)]'}`} />
            <span className="font-mono">Queue {dockActiveCount}</span>
          </button>

          <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border transition-all ${
            comfyConnected ? 'bg-emerald-500/10 text-emerald-600 border-emerald-500/20' : 'bg-rose-500/10 text-rose-600 border-rose-500/20'
          }`}>
            <span className={`w-2 h-2 rounded-full ${comfyConnected ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`} />
            <span>{comfyConnected ? `${t.comfyConnected} (${comfyAddr})` : t.comfyDisconnected}</span>
          </div>

          <button
            onClick={toggleLanguage}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[var(--accent)]/10 text-[var(--accent)] border border-[var(--accent)]/30 hover:bg-[var(--accent)] hover:text-white transition-all cursor-pointer text-xs font-bold"
            title="Toggle Language"
          >
            <Globe size={14} />
            <span>{lang === 'en' ? 'EN' : 'ES'}</span>
          </button>

          <button
            onClick={() => setDarkMode(!darkMode)}
            className="p-2 rounded-xl bg-[var(--bg-input)] hover:bg-[var(--bg-card)] border border-[var(--border)] text-[var(--text-soft)] hover:text-[var(--text-main)] transition-all cursor-pointer"
            title="Toggle theme"
          >
            {darkMode ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </header>

      {/* Main Studio Body */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Navigation Rail */}
        <aside className="w-16 border-r border-[var(--border)] bg-[var(--bg-panel)] flex flex-col items-center py-4 justify-between shrink-0 select-none">
          <div className="space-y-2">
            {[
              { id: 'studio', icon: Wand2, label: 'Studio' },
              { id: 'reader', icon: BookOpen, label: 'Reader' },
              { id: 'library', icon: Library, label: 'Library' },
              { id: 'backup', icon: Database, label: 'Backups' },
              { id: 'watermark', icon: ShieldCheck, label: 'Protect' },
              { id: 'bench', icon: FlaskConical, label: 'Bench' },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`w-11 h-11 rounded-2xl flex flex-col items-center justify-center transition-all cursor-pointer group relative ${
                    isActive
                      ? 'bg-[var(--accent)] text-white shadow-md'
                      : 'text-[var(--text-soft)] hover:text-[var(--text-main)] hover:bg-[var(--bg-input)]'
                  }`}
                  title={tab.label}
                >
                  <Icon size={19} />
                  <span className="text-[9px] mt-0.5 font-bold tracking-tight">{tab.label}</span>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Content Area */}
        <main className="flex-1 flex overflow-hidden relative">
          {activeTab === 'studio' && (
            <div className="flex-1 flex overflow-hidden">
              {/* Asset Drawer (Left) */}
              <AssetDrawer
                inputMode={inputMode}
                setInputMode={setInputMode}
                inputFiles={inputFiles}
                folderPath={folderPath}
                setFolderPath={setFolderPath}
                folderScannedImages={folderScannedImages}
                selectedInputIndex={selectedInputIndex}
                onSelectInputItem={handleSelectInputItem}
                handleInputFilesChange={handleInputFilesChange}
                handleRemoveInputFile={handleRemoveInputFile}
                handleClearInputFiles={handleClearInputFiles}
                inputViewMode={inputViewMode}
                setInputViewMode={setInputViewMode}
                handlePickFolder={handlePickFolder}
                refFile={refFile}
                refPath={refPath}
                refPreviewUrl={refPreviewUrl}
                handleRefFileChange={handleRefFileChange}
                handleClearRef={handleClearRef}
                useRefEnabled={useRefEnabled}
                setUseRefEnabled={setUseRefEnabled}
                autoRef={autoRef}
                setAutoRef={setAutoRef}
                nativeReference={activeConfig.nativeReference}
                setNativeReference={setNativeReference}
                panelMode={activeConfig.panelMode}
                sessionName={sessionName}
                setSessionName={setSessionName}
                isOpen={isLeftOpen}
                onClose={() => setIsLeftOpen(false)}
                t={t}
              />

              {/* Central Comparison & Instant Viewport Area */}
              <div className="flex-1 flex flex-col overflow-hidden bg-black/5 relative">
                {!isLeftOpen && (
                  <button
                    onClick={() => setIsLeftOpen(true)}
                    className="absolute top-4 left-4 z-20 px-3 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--bg-panel)] text-[var(--text-soft)] hover:text-[var(--accent)] shadow-md transition-all cursor-pointer flex items-center gap-1.5 text-xs font-bold"
                  >
                    <PanelLeftOpen size={15} />
                    <span>{t.tabPages || 'Assets'}</span>
                  </button>
                )}

                {!isRightOpen && (
                  <button
                    onClick={() => setIsRightOpen(true)}
                    className="absolute top-4 right-4 z-20 px-3 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--bg-panel)] text-[var(--text-soft)] hover:text-[var(--accent)] shadow-md transition-all cursor-pointer flex items-center gap-1.5 text-xs font-bold"
                  >
                    <PanelRightOpen size={15} />
                    <span>{t.pipelineTitle || 'Settings'}</span>
                  </button>
                )}

                {/* Configuration Tabs */}
                <ConfigTabsBar
                  tabs={configTabs}
                  activeTabId={activeConfigTabId}
                  queueJobs={queueState.jobs}
                  onSelectTab={(id) => { setActiveConfigTabId(id); setCompareItem(null); }}
                  onDuplicateTab={(id) => setConfigTabs((tabs) => duplicateTab(tabs, id))}
                  onRenameTab={(id, name) => setConfigTabs((tabs) => renameTab(tabs, id, name))}
                  onRemoveTab={(id) => {
                    const result = removeTab(configTabs, id);
                    if (!result.removed) {
                      addToast('At least one configuration tab is required', 'warning');
                      return;
                    }
                    setConfigTabsState((prev) => ({ tabs: result.tabs, activeId: prev.activeId === id ? result.nextActiveId : prev.activeId }));
                  }}
                  t={t}
                />

                {/* Central Canvas */}
                <ComparisonCanvas
                  beforeImage={selectedGalleryItem ? (selectedGalleryItem.original_url || currentOriginalUrl) : currentOriginalUrl}
                  afterImage={selectedGalleryItem ? selectedGalleryItem.url : null}
                  comparisonMode={comparisonMode}
                  setComparisonMode={setComparisonMode}
                  compareItem={compareItem}
                  onClearCompare={() => setCompareItem(null)}
                  stages={selectedGalleryItem?.stages || []}
                  selectedGalleryItem={selectedGalleryItem}
                  onReapplyConfig={handleReapplyConfig}
                  onRebuildPage={handleRebuildPage}
                  onPinSeed={handlePinSeed}
                  currentFilename={selectedGalleryItem?.name || (inputMode === 'files' ? inputFiles[selectedInputIndex]?.name : folderScannedImages[selectedInputIndex]?.name)}
                  sidebarSettings={{
                    pipeline,
                    prompt,
                    steps,
                    cfg,
                    megapixels,
                    selectedEngine,
                    selectedEncoder,
                    draftRefine,
                    draftSource,
                    draftStyle,
                    panelMode,
                    panelUpscale,
                    seed: seedMode === 'pinned' ? (pinnedSeed.trim() !== '' ? Number(pinnedSeed.trim()) : null) : null,
                    v2Spec,
                    restorationVariant,
                    restorationDefaultVariant: restorationCatalog.defaultVariant,
                    useRefEnabled,
                    autoRef,
                    refPath,
                    refDigest
                  }}
                  t={t}
                />

                {/* Bottom Dock: history strip, queue, measured stage info */}
                <BottomDock
                  tabs={dockTabs}
                  activeTabId={dockTab}
                  onTabChange={setDockTab}
                  collapsed={dockCollapsed}
                  onToggleCollapsed={setDockCollapsed}
                  height={dockHeight}
                  onHeightChange={setDockHeight}
                />
              </div>

              {/* Pipeline Settings Sidebar (Right — Source of Truth) */}
              <PipelineConfigSidebar
                pipeline={pipeline}
                setPipeline={setPipeline}
                catalog={catalog}
                v2Spec={v2Spec}
                setV2Spec={setV2Spec}
                v2Effective={selectedGalleryItem?.run?.sampling || null}
                restorationVariant={restorationVariant}
                setRestorationVariant={setRestorationVariant}
                restorationAppliedProfile={selectedGalleryItem?.run?.restoration_profile || null}
                hasSelectedRun={Boolean(selectedGalleryItem?.run)}
                seedMode={seedMode}
                setSeedMode={setSeedMode}
                pinnedSeed={pinnedSeed}
                setPinnedSeed={setPinnedSeed}
                prompt={prompt}
                setPrompt={setPrompt}
                steps={steps}
                setSteps={setSteps}
                cfg={cfg}
                setCfg={setCfg}
                megapixels={megapixels}
                setMegapixels={setMegapixels}
                selectedEngine={selectedEngine}
                setSelectedEngine={setSelectedEngine}
                selectedEncoder={selectedEncoder}
                setSelectedEncoder={setSelectedEncoder}
                draftRefine={draftRefine}
                setDraftRefine={setDraftRefine}
                draftSource={draftSource}
                setDraftSource={setDraftSource}
                draftStyle={draftStyle}
                setDraftStyle={setDraftStyle}
                paletteMode={activeConfig.paletteMode}
                setPaletteMode={setPaletteMode}
                panelMode={panelMode}
                setPanelMode={setPanelMode}
                panelUpscale={panelUpscale}
                setPanelUpscale={setPanelUpscale}
                outputFormat={outputFormat}
                setOutputFormat={setOutputFormat}
                watermark={watermark}
                setWatermark={setWatermark}
                castPageUrl={currentOriginalUrl}
                castResolvePageBlob={handleCastResolvePageBlob}
                castBankScope={sessionName}
                isGenerating={isGenerating}
                handleStartGenerate={handleStartGenerate}
                handleCancelGenerate={handleCancelGenerate}
                cancelVisible={cancelVisible}
                isOpen={isRightOpen}
                onClose={() => setIsRightOpen(false)}
                t={t}
              />
            </div>
          )}

          {activeTab === 'reader' && <MangaReaderView t={t} />}
          {activeTab === 'library' && <LibraryView t={t} />}
          {activeTab === 'backup' && <BackupView t={t} />}
          {activeTab === 'watermark' && <WatermarkView t={t} />}
          {activeTab === 'bench' && <BenchView t={t} />}
        </main>
      </div>

      {/* Global Toast Notifications Container */}
      <div className="fixed bottom-5 right-5 z-50 flex flex-col gap-2 max-w-sm pointer-events-none">
        {toasts.map((toast) => (
          <div
            key={toast.id}
            className={`px-4 py-2.5 rounded-xl shadow-xl text-xs font-semibold backdrop-blur-md border animate-fade-in pointer-events-auto flex items-center justify-between gap-3 ${
              toast.type === 'error'
                ? 'bg-rose-500/90 text-white border-rose-600'
                : toast.type === 'success'
                ? 'bg-emerald-600/90 text-white border-emerald-700'
                : toast.type === 'warning'
                ? 'bg-amber-500/90 text-white border-amber-600'
                : 'bg-zinc-800/90 text-white border-zinc-700'
            }`}
          >
            <span>{toast.message}</span>
            <button
              onClick={() => setToasts((prev) => prev.filter((it) => it.id !== toast.id))}
              className="text-white/80 hover:text-white cursor-pointer"
            >
              ✕
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}




