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
import { mergeRunVersions, readRunVersions, runVersionKey, sameRunSource, writeRunVersions } from './components/studio/run_versions';
import BatchProgressFloating from './components/studio/BatchProgressFloating';
import BottomDock from './components/studio/BottomDock';
import GalleryStrip from './components/studio/GalleryStrip';
import { MeasuredStageDurations, UnavailableStages } from './components/studio/StageMetrics';
import ConfigTabsBar from './components/studio/ConfigTabsBar';
import { useDockLayout } from './components/studio/useDockLayout';
import { useAutoCast } from './components/studio/useAutoCast';
import { captureCastGuidance } from './components/studio/cast_guidance';
import { isTerminalSseError, readSseStream } from './components/studio/sse_parser';
import { resolveRebuildFile, resolvePredecessorReference } from './components/studio/rebuild_resolver';
import { mergeGalleryEvents } from './components/studio/gallery_merge';
import { computeSha256Hex } from './components/studio/crypto_utils';
import {
  parseRestorationCatalog,
} from './components/studio/restoration_variant';
import {
  FLUX3_MODEL, STOCK_PROMPTS,
  buildJobFormData, buildJobRecord, buildModelFamilyPatch,
  buildPromptEditPatch, buildPromptResetPatch, buildQuantizationPatch,
  buildRefTogglePatch, buildRunSnapshotConfig, releaseJobSources,
  duplicateTab, getPromptStateInfo, getQuantization, initialTabs,
  removeTab, renameTab, resolveStockPrompt, restoreConfigFromSnapshot,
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

const RunComparison = React.lazy(() => import('./components/studio/RunComparison'));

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
  const [referenceWorkspaceRequested, setReferenceWorkspaceRequested] = useState(false);
  const [pageNavigation, setPageNavigation] = useState(0);

  function openReferenceWorkspace() {
    setIsRightOpen(true);
    setReferenceWorkspaceRequested(true);
  }

  // Source & Asset State
  const [inputMode, setInputMode] = useState('files');
  const [inputFiles, setInputFiles] = useState([]);
  const [folderPath, setFolderPath] = useState('');
  const [folderScannedImages, setFolderScannedImages] = useState([]);
  const [inputViewMode, setInputViewMode] = useState('list');
  const [selectedInputIndex, setSelectedInputIndex] = useState(0);
  const [currentOriginalUrl, setCurrentOriginalUrl] = useState(null);
  const [sessionName, setSessionName] = useState('manga_chapter_01');
  const [stockPrompts, setStockPrompts] = useState(STOCK_PROMPTS);

  // Configuration tabs: each tab owns its live config (single editor source).
  const [configTabsState, setConfigTabsState] = useState(() => {
    const tabs = initialTabs();
    return { tabs, activeId: tabs[0].id };
  });
  const configTabs = configTabsState.tabs;
  const activeConfigTabId = configTabsState.activeId;
  const setActiveConfigTabId = (id) => setConfigTabsState((prev) => ({ ...prev, activeId: id }));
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
  const promptDirty = activeConfig.promptDirty;
  const steps = activeConfig.steps;
  const cfg = activeConfig.cfg;
  const megapixels = activeConfig.megapixels;
  const selectedEngine = activeConfig.selectedEngine;
  const selectedEncoder = activeConfig.selectedEncoder;
  const f3Steps = activeConfig.f3Steps;
  const f3Megapixels = activeConfig.f3Megapixels;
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

  const quantization = getQuantization(activeConfig);
  const promptStateInfo = getPromptStateInfo(activeConfig, stockPrompts);
  const pageCount = inputMode === 'files' ? inputFiles.length : folderScannedImages.length;

  // Wrapper setters keep the historical per-field names, so every child
  // component contract stays unchanged while edits land in the active tab.
  const setPipeline = (v) => updateActiveConfig({ pipeline: v });
  const setV2Spec = (v) => updateActiveConfig({ v2Spec: v });
  const setRestorationVariant = (v) => updateActiveConfig({ restorationVariant: v });
  const setSeedMode = (v) => updateActiveConfig({ seedMode: v });
  const setPinnedSeed = (v) => updateActiveConfig({ pinnedSeed: v });
  const setSteps = (v) => updateActiveConfig({ steps: v });
  const setCfg = (v) => updateActiveConfig({ cfg: v });
  const setMegapixels = (v) => updateActiveConfig({ megapixels: v });
  const setSelectedEncoder = (v) => updateActiveConfig({ selectedEncoder: v });
  const setF3Steps = (v) => updateActiveConfig({ f3Steps: v });
  const setF3Megapixels = (v) => updateActiveConfig({ f3Megapixels: v });
  const setDraftRefine = (v) => updateActiveConfig({ draftRefine: v });
  const setDraftSource = (v) => updateActiveConfig({ draftSource: v });
  const setDraftStyle = (v) => updateActiveConfig({ draftStyle: v });
  const setPaletteMode = (v) => updateActiveConfig({ paletteMode: v });
  const setNativeReference = (v) => updateActiveConfig({ nativeReference: v });
  const setPanelMode = (v) => updateActiveConfig({ panelMode: v });
  const setPanelUpscale = (v) => updateActiveConfig({ panelUpscale: v });
  const setOutputFormat = (v) => updateActiveConfig({ outputFormat: v });
  const setWatermark = (v) => updateActiveConfig({ watermark: v });
  const setUseRefEnabled = (v) => updateActiveConfig(buildRefTogglePatch(activeConfig, { useRefEnabled: v }, stockPrompts));
  const setAutoRef = (v) => updateActiveConfig(buildRefTogglePatch(activeConfig, { autoRef: v }, stockPrompts));

  const onSelectModelFamily = (family) => updateActiveConfig(buildModelFamilyPatch(activeConfig, family, stockPrompts));
  const onSelectQuantization = (quant) => updateActiveConfig(buildQuantizationPatch(activeConfig, quant));
  const onPromptChange = (val) => updateActiveConfig(buildPromptEditPatch(val));
  const onResetPrompt = () => updateActiveConfig(buildPromptResetPatch(activeConfig, stockPrompts));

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
  const galleryRef = useRef([]);
  const [selectedGalleryItem, setSelectedGalleryItem] = useState(null);
  const [comparePair, setComparePair] = useState(null);
  const previewRevisionRef = useRef(0);
  const displayedOriginalUrl = selectedGalleryItem ? selectedGalleryItem.original_url || null : currentOriginalUrl;
  const [runVersions, setRunVersions] = useState(readRunVersions);
  const [loadingSavedRuns, setLoadingSavedRuns] = useState(false);
  useEffect(() => {
    if (gallery.length) setRunVersions((previous) => mergeRunVersions(previous, gallery));
  }, [gallery]);
  useEffect(() => writeRunVersions(undefined, runVersions), [runVersions]);
  const availableRuns = React.useMemo(() => mergeRunVersions(runVersions, gallery), [runVersions, gallery]);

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
  const [flux3Connected, setFlux3Connected] = useState(false);
  const [flux3Addr, setFlux3Addr] = useState('127.0.0.1:8189');

  // UI / Localization / Notifications
  const [lang, setLang] = useState(() => localStorage.getItem('manga-lang') || 'en');
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem('cozy-dm-pub-global') === '1');
  const [toasts, setToasts] = useState([]);

  const currentRunIdRef = useRef(0);
  const queueStateRef = useRef(createQueueState());
  const [queueState, setQueueStateOnly] = useState(createQueueState());
  const drainGuardRef = useRef(false);
  const cancelWatchRef = useRef(null);

  // Publish transitions before the drain loop reads them, even if React batches rendering.
  const setQueueState = (transition) => {
    const next = transition(queueStateRef.current);
    queueStateRef.current = next;
    setQueueStateOnly(next);
  };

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
  const autoCast = useAutoCast({
    pageUrl: activeTab === 'studio' && !selectedGalleryItem && !comparePair ? displayedOriginalUrl : null,
    scope: sessionName,
    paused: dockBusy,
  });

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

  const activeIsFlux3 = selectedEngine === FLUX3_MODEL;
  const activeBackendConnected = activeIsFlux3 ? flux3Connected : comfyConnected;
  const activeBackendAddr = activeIsFlux3 ? flux3Addr : comfyAddr;
  const activeBackendName = activeIsFlux3 ? 'ComfyUI Desktop' : 'ComfyUI Portable';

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
        setComfyConnected(Boolean(data.comfy_connected));
        if (data.comfy_address) setComfyAddr(data.comfy_address);
        if (data.flux3_connected !== undefined) setFlux3Connected(Boolean(data.flux3_connected));
        if (data.flux3_address) setFlux3Addr(data.flux3_address);
        if (data.default_prompts && typeof data.default_prompts === 'object') {
          const mergedPrompts = { ...STOCK_PROMPTS, ...data.default_prompts };
          setStockPrompts(mergedPrompts);
          setConfigTabs((tabs) => tabs.map((tab) => {
            if (tab.config.promptDirty) return tab;
            const nextPrompt = resolveStockPrompt(tab.config, mergedPrompts);
            return nextPrompt !== tab.config.prompt
              ? { ...tab, config: { ...tab.config, prompt: nextPrompt } }
              : tab;
          }));
        }
      }
    } catch {
      setComfyConnected(false);
      setFlux3Connected(false);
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
      const controller = new AbortController();
      const timer = setTimeout(async () => {
        try {
          const resp = await fetch(`/api/scan_folder?folder_path=${encodeURIComponent(folderPath.trim())}`, { signal: controller.signal });
          if (resp.ok) {
            const data = await resp.json();
            if (controller.signal.aborted) return;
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
          if (!controller.signal.aborted) console.error('Error scanning folder:', e);
        }
      }, 400);
      return () => {
        clearTimeout(timer);
        controller.abort();
      };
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

  const showInputPreview = () => {
    previewRevisionRef.current += 1;
    setSelectedGalleryItem(null);
    setComparePair(null);
  };

  const handleInputModeChange = (mode) => {
    if (mode === inputMode) return;
    showInputPreview();
    setInputMode(mode);
    setSelectedInputIndex(0);
    setCurrentOriginalUrl(mode === 'files' && inputFiles[0]
      ? trackObjectUrl(URL.createObjectURL(inputFiles[0]))
      : null);
    setFolderScannedImages([]);
  };

  const handleFolderPathChange = (path) => {
    if (path === folderPath) return;
    showInputPreview();
    setFolderPath(path);
    setFolderScannedImages([]);
    setSelectedInputIndex(0);
    setCurrentOriginalUrl(null);
  };

  const handleInputFilesChange = (files) => {
    showInputPreview();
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
    if (indexToRemove !== selectedInputIndex) {
      if (indexToRemove < selectedInputIndex) setSelectedInputIndex(selectedInputIndex - 1);
      return;
    }
    showInputPreview();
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
    showInputPreview();
    cleanupObjectUrls();
    setInputFiles([]);
    setSelectedInputIndex(0);
    setCurrentOriginalUrl(null);
  };

  const handleSelectInputItem = (idx) => {
    showInputPreview();
    setSelectedInputIndex(idx);
    if (inputMode === 'files' && inputFiles[idx]) {
      setCurrentOriginalUrl(trackObjectUrl(URL.createObjectURL(inputFiles[idx])));
    } else if (inputMode === 'folder' && folderScannedImages[idx]) {
      setCurrentOriginalUrl(folderScannedImages[idx].url);
    }
  };

  const handleCastResolvePageBlob = async () => {
    const file = !selectedGalleryItem && inputMode === 'files' ? inputFiles[selectedInputIndex] : null;
    if (file) return file;
    if (!displayedOriginalUrl) throw new Error('No page is selected');
    const resp = await fetch(displayedOriginalUrl);
    if (!resp.ok) throw new Error(`Could not load page image (${resp.status})`);
    return await resp.blob();
  };

  const handleRefFileChange = (file, enableImageReference = true) => {
    if (file) {
      updateActiveConfig(buildRefTogglePatch(activeConfig, { refFile: file, refPath: '',
        useRefEnabled: enableImageReference || activeConfig.useRefEnabled }, stockPrompts));
    } else {
      updateActiveConfig(buildRefTogglePatch(activeConfig, { refFile: null }, stockPrompts));
    }
  };

  const handleClearRef = () => {
    updateActiveConfig(buildRefTogglePatch(activeConfig, { refFile: null, refPath: '' }, stockPrompts));
  };

  const handlePickFolder = async () => {
    try {
      const resp = await fetch('/api/pick_folder');
      if (resp.ok) {
        const data = await resp.json();
        if (data.folder_path) {
          handleInputModeChange('folder');
          handleFolderPathChange(data.folder_path);
          addToast(t.toastFolderOk, 'success');
        }
      }
    } catch {
      addToast(t.toastFolderErr, 'error');
    }
  };

  const handleReapplyConfig = (cfgSnapshot) => {
    if (!cfgSnapshot) return;
    const patch = restoreConfigFromSnapshot(cfgSnapshot, stockPrompts);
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

  const openRunComparison = (a, b) => {
    if (!a) return;
    previewRevisionRef.current += 1;
    const previous = availableRuns.find((item) => (
      runVersionKey(item) !== runVersionKey(a) && sameRunSource(item, a)
    ));
    setComparePair({ a, b: b || previous || null });
  };

  const handleCompareWith = (item) => {
    if (selectedGalleryItem && runVersionKey(selectedGalleryItem) !== runVersionKey(item)) {
      openRunComparison(selectedGalleryItem, item);
    } else {
      openRunComparison(item);
    }
  };

  const loadSavedRuns = async () => {
    setLoadingSavedRuns(true);
    try {
      const response = await fetch('/api/history');
      if (!response.ok) throw new Error('History could not be loaded.');
      const { history } = await response.json();
      const entries = (history || []).filter((entry) => (
        entry.session_name === sessionName.trim() && entry.num_images > 0 && entry.output_folder
      )).slice(0, 12);
      const results = await Promise.allSettled(entries.map(async (entry) => {
        const folder = await fetch('/api/scan_folder?' + new URLSearchParams({ folder_path: entry.output_folder }));
        if (!folder.ok) return [];
        const { images } = await folder.json();
        return (images || []).map((image) => ({
          ...image, savedAt: entry.timestamp, batch: entry.output_folder.split(/[\\/]/).pop(),
        }));
      }));
      const saved = results.flatMap((result) => result.status === 'fulfilled' ? result.value : []);
      if (saved.length) setRunVersions((previous) => mergeRunVersions(previous, saved));
      else addToast('No saved outputs found for this session name.', 'warning');
    } catch (error) {
      addToast(error.message, 'error');
    } finally {
      setLoadingSavedRuns(false);
    }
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
    if (activeConfig.castPrompt || !activeConfig.useRefEnabled) return { blob: null, name: '', path: '', digest: null };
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

    const previewRevision = previewRevisionRef.current;
    // Admission gate: the server slot must be provably free before a rebuild.
    const availability = await probeServerAvailability();
    if (availability !== 'idle') {
      addToast(availability === 'busy'
        ? 'Server reports an active generation — rebuild refused'
        : 'Server availability unknown — rebuild refused to avoid concurrent batches', 'warning');
      return;
    }

    let resolvedRefFile = null;

    if (activeConfig.castPrompt || !activeConfig.useRefEnabled) {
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

    setIsCapturingJob(true);
    try {
      const input = { files: [{ blob: targetFile, name: targetFile.name }] };
      if (activeConfig.castPrompt) input.castGuidance = await captureCastGuidance(sessionName, input.files, activeConfig.referenceSetId);
      const formData = buildRebuildFormData(targetFile, resolvedRefFile, input);
      executeRebuild(formData, itemToRebuild, previewRevision);
    } catch (err) {
      addToast(err.message, 'error');
    } finally {
      setIsCapturingJob(false);
    }
  };

  const buildRebuildFormData = (targetFile, resolvedRefFile, input) => {
    const job = buildJobRecord({
      tabId: activeConfigTabId,
      label: `rebuild ${targetFile.name}`,
      config: activeConfig,
      catalog,
      input,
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
    if (!activeConfig.castPrompt && activeConfig.useRefEnabled && !activeConfig.refFile && !activeConfig.refPath && !activeConfig.autoRef) {
      addToast(t.toastReqRef, 'warning');
      return;
    }

    const previewRevision = previewRevisionRef.current;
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
      if (activeConfig.castPrompt) input.castGuidance = await captureCastGuidance(sessionName, input.files, activeConfig.referenceSetId);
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
      setQueueState((s) => enqueueJobs(s, [{ ...job, previewRevision }]));
      ensureDraining();
      const pausedNotice = queueStateRef.current.status === 'paused' ? ' (queue paused — Resume to start)' : '';
      addToast(`Queued '${activeConfigTab.name}' — ${pageLabel}${pausedNotice}`, 'success');
    } catch (err) {
      addToast(err?.message || 'Could not capture job sources — nothing was queued', 'error');
    } finally {
      setIsCapturingJob(false);
    }
  };

  const applyGalleryEvent = (incomingGallery, previewRevision, options) => {
    if (!incomingGallery?.length) return;
    const { updatedGallery, merged } = mergeGalleryEvents({
      prevGallery: galleryRef.current,
      incomingGallery,
      ...options,
    });
    galleryRef.current = updatedGallery;
    setGallery(updatedGallery);
    // A result may take over only if the viewer stayed where the run started.
    if (previewRevision === previewRevisionRef.current) {
      setSelectedGalleryItem(merged[merged.length - 1]);
      setComparePair(null);
    }
  };

  const executeRebuild = async (formData, itemToRebuild, previewRevision) => {
    setIsGenerating(true);
    const thisRunId = ++currentRunIdRef.current;
    const controller = new AbortController();
    cancelWatchRef.current = { jobId: null, controller, timer: null, terminal: false };
    const watch = cancelWatchRef.current;
    const rebuildState = { lastReplacedIndex: -1, stableRebuiltId: null };
    const runSnapshot = buildRunSnapshotConfig({ config: activeConfig, catalog });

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
        applyGalleryEvent(data.gallery, previewRevision, {
          isSingleRebuild: true,
          itemToRebuild,
          activeSnapshot: runSnapshot,
          rebuildState,
        });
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
        applyGalleryEvent(data.gallery, job.previewRevision, {
          activeSnapshot: job.runSnapshot,
          mergeMode: 'accumulate',
        });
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
      count: availableRuns.length,
      content: (
        <GalleryStrip
          gallery={availableRuns}
          onLoadSavedRuns={loadSavedRuns}
          loadingSavedRuns={loadingSavedRuns}
          selectedGalleryItem={selectedGalleryItem}
          onSelectGalleryItem={(item) => {
            previewRevisionRef.current += 1;
            setComparePair(null);
            setSelectedGalleryItem(item);
          }}
          onUseAsReference={(item) => {
            updateActiveConfig(buildRefTogglePatch(activeConfig, { refPath: item.full_path, refFile: null, useRefEnabled: true }, stockPrompts));
            addToast(t.toastRefPinned, 'success');
            if (activeConfig.castPrompt && !isGenerating) openReferenceWorkspace();
          }}
          onCompareWith={handleCompareWith}
          compareItem={comparePair?.b}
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

          <div
            data-testid="header-backend-status"
            className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border transition-all ${
              activeBackendConnected ? 'bg-emerald-500/10 text-emerald-600 border-emerald-500/20' : 'bg-rose-500/10 text-rose-600 border-rose-500/20'
            }`}
            title={`FLUX.3 Desktop: ${flux3Connected ? 'connected' : 'offline'} (${flux3Addr}) · FLUX.2 Portable: ${comfyConnected ? 'connected' : 'offline'} (${comfyAddr})`}
          >
            <span className={`w-2 h-2 rounded-full ${activeBackendConnected ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`} />
            <span>
              {activeBackendConnected
                ? `${activeBackendName} (${activeBackendAddr})`
                : `${activeBackendName} Offline (${activeBackendAddr})`}
            </span>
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
                setInputMode={handleInputModeChange}
                inputFiles={inputFiles}
                folderPath={folderPath}
                setFolderPath={handleFolderPathChange}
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
                onOpenReferenceWorkspace={openReferenceWorkspace}
                pageNavigation={pageNavigation}
                castPrompt={activeConfig.castPrompt}
                useRefEnabled={useRefEnabled}
                autoRef={autoRef}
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
                  onSelectTab={(id) => { setActiveConfigTabId(id); setComparePair(null); }}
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
                {comparePair ? (
                  <React.Suspense
                    key={JSON.stringify([runVersionKey(comparePair.a), runVersionKey(comparePair.b)])}
                    fallback={<p role="status" className="flex-1 p-3">Loading run comparison…</p>}
                  >
                    <RunComparison
                      runs={availableRuns}
                      initialA={comparePair.a}
                      initialB={comparePair.b}
                      onClose={() => setComparePair(null)}
                    />
                  </React.Suspense>
                ) : (
                  <ComparisonCanvas
                    beforeImage={displayedOriginalUrl}
                    afterImage={selectedGalleryItem ? selectedGalleryItem.url : null}
                    autoCast={autoCast}
                    comparisonMode={comparisonMode}
                    setComparisonMode={setComparisonMode}
                    onCompareRuns={() => openRunComparison(selectedGalleryItem)}
                    stages={selectedGalleryItem?.stages || []}
                    selectedGalleryItem={selectedGalleryItem}
                    onReapplyConfig={handleReapplyConfig}
                    onRebuildPage={handleRebuildPage}
                    onPinSeed={handlePinSeed}
                    currentFilename={selectedGalleryItem?.name || (inputMode === 'files' ? inputFiles[selectedInputIndex]?.name : folderScannedImages[selectedInputIndex]?.name)}
                    sidebarSettings={{
                      pipeline: selectedEngine === FLUX3_MODEL ? FLUX3_MODEL : pipeline,
                      prompt,
                      promptDirty,
                      stockPrompts,
                      steps,
                      cfg,
                      megapixels,
                      f3Megapixels,
                      selectedEngine,
                      quantization,
                      selectedEncoder,
                      f3Steps,
                      draftRefine,
                      draftSource,
                      draftStyle,
                      paletteMode: activeConfig.paletteMode,
                      nativeReference: activeConfig.nativeReference,
                      panelMode,
                      panelUpscale,
                      seed: seedMode === 'pinned' ? (pinnedSeed.trim() !== '' ? Number(pinnedSeed.trim()) : null) : null,
                      v2Spec,
                      restorationVariant,
                      restorationDefaultVariant: restorationCatalog.defaultVariant,
                      useRefEnabled,
                      autoRef,
                      refPath,
                      refDigest,
                      backendLabel: `${activeBackendName} (${activeBackendAddr})`,
                    }}
                    t={t}
                  />
                )}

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
                activeTabName={activeConfigTab.name}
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
                promptDirty={promptDirty}
                onPromptChange={onPromptChange}
                onResetPrompt={onResetPrompt}
                promptStateInfo={promptStateInfo}
                steps={steps}
                setSteps={setSteps}
                cfg={cfg}
                setCfg={setCfg}
                megapixels={megapixels}
                setMegapixels={setMegapixels}
                selectedEngine={selectedEngine}
                onSelectModelFamily={onSelectModelFamily}
                quantization={quantization}
                onSelectQuantization={onSelectQuantization}
                selectedEncoder={selectedEncoder}
                setSelectedEncoder={setSelectedEncoder}
                f3Steps={f3Steps}
                setF3Steps={setF3Steps}
                f3Megapixels={f3Megapixels}
                setF3Megapixels={setF3Megapixels}
                useRefEnabled={useRefEnabled}
                setUseRefEnabled={setUseRefEnabled}
                autoRef={autoRef}
                setAutoRef={setAutoRef}
                refFile={refFile}
                refPath={refPath}
                handleRefFileChange={handleRefFileChange}
                handleClearRef={handleClearRef}
                nativeReference={activeConfig.nativeReference}
                setNativeReference={setNativeReference}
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
                pageCount={pageCount}
                castPageUrl={displayedOriginalUrl}
                castResolvePageBlob={handleCastResolvePageBlob}
                castBankScope={sessionName}
                referenceWorkspaceRequested={referenceWorkspaceRequested}
                onReferenceWorkspaceOpened={() => setReferenceWorkspaceRequested(false)}
                onNavigateToPages={() => { setIsLeftOpen(true); setPageNavigation((value) => value + 1); }}
                refPreviewUrl={refPreviewUrl}
                castPrompt={activeConfig.castPrompt}
                referenceSetId={activeConfig.referenceSetId}
                onReferenceSetChange={(referenceSetId) => updateActiveConfig({ referenceSetId })}
                onCastPromptChange={(castPrompt) => updateActiveConfig(buildRefTogglePatch(activeConfig, { castPrompt }, stockPrompts))}
                autoCast={autoCast}
                isGenerating={isGenerating}
                cancelVisible={cancelVisible}
                handleStartGenerate={handleStartGenerate}
                handleCancelGenerate={handleCancelGenerate}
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
