import React, { useState, useEffect } from 'react';
import {
  Image as ImageIcon, Palette, FolderUp, List, LayoutGrid, X, Trash2
} from 'lucide-react';

export default function AssetDrawer({
  inputMode,
  setInputMode,
  inputFiles,
  handleInputFilesChange,
  handleRemoveInputFile,
  handleClearInputFiles,
  folderPath,
  setFolderPath,
  handlePickFolder,
  folderScannedImages,
  inputViewMode,
  setInputViewMode,
  selectedInputIndex,
  onSelectInputItem,
  refFile,
  refPath,
  refPreviewUrl,
  handleRefFileChange,
  handleClearRef,
  useRefEnabled,
  setUseRefEnabled,
  autoRef,
  setAutoRef,
  nativeReference = false,
  setNativeReference = () => {},
  panelMode = false,
  sessionName,
  setSessionName,
  isOpen,
  onClose,
  t
}) {
  const [activeTab, setActiveTab] = useState('pages');
  const [filePreviews, setFilePreviews] = useState([]);

  useEffect(() => {
    if (inputMode !== 'files' || !inputFiles || inputFiles.length === 0) {
      setFilePreviews([]);
      return;
    }
    const created = Array.from(inputFiles).map((file) => ({
      name: file.name,
      url: URL.createObjectURL(file),
    }));
    setFilePreviews(created);
    return () => {
      created.forEach((item) => URL.revokeObjectURL(item.url));
    };
  }, [inputFiles, inputMode]);

  if (!isOpen) {
    return null;
  }

  const pagesCount = inputMode === 'files' ? inputFiles.length : folderScannedImages.length;

  return (
    <aside className="w-[300px] border-r border-[var(--border)] bg-[var(--bg-panel)] flex flex-col shrink-0 transition-all select-none">
      {/* Drawer Header with Segmented Toggle */}
      <div className="p-3 border-b border-[var(--border)] space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
            {t?.assetDrawerTitle || 'Assets'}
          </span>
          <button
            onClick={onClose}
            className="p-1 rounded-lg hover:bg-black/5 dark:hover:bg-white/10 text-[var(--text-dim)] hover:text-[var(--text-main)] transition-colors cursor-pointer"
            title={t?.hidePanel || 'Close'}
          >
            <X size={15} />
          </button>
        </div>

        {/* Pages vs Reference Segmented Switch */}
        <div className="grid grid-cols-2 p-1 rounded-xl bg-[var(--bg-input)] border border-[var(--border)] gap-1">
          <button
            onClick={() => setActiveTab('pages')}
            className={`py-1.5 px-2 rounded-lg text-xs font-bold transition-all flex items-center justify-center gap-1.5 cursor-pointer ${
              activeTab === 'pages'
                ? 'bg-[var(--accent)] text-white shadow-xs'
                : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
            }`}
          >
            <ImageIcon size={14} />
            <span>{t?.tabPages || 'Pages'}</span>
            <span className={`text-[10px] px-1.5 py-0.2 rounded-full font-mono ${
              activeTab === 'pages' ? 'bg-white/20 text-white' : 'bg-black/10 dark:bg-white/10 text-[var(--text-dim)]'
            }`}>
              {pagesCount}
            </span>
          </button>

          <button
            onClick={() => setActiveTab('reference')}
            className={`py-1.5 px-2 rounded-lg text-xs font-bold transition-all flex items-center justify-center gap-1.5 cursor-pointer ${
              activeTab === 'reference'
                ? 'bg-[var(--accent)] text-white shadow-xs'
                : 'text-[var(--text-soft)] hover:text-[var(--text-main)]'
            }`}
          >
            <Palette size={14} />
            <span>{t?.tabReference || 'Palette Ref'}</span>
            {(refFile || refPath || refPreviewUrl) && (
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
            )}
          </button>
        </div>
      </div>

      {/* Drawer Body */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {activeTab === 'pages' ? (
          <>
            {/* Input Mode Selector */}
            <div className="grid grid-cols-2 gap-1.5">
              <button
                onClick={() => setInputMode('files')}
                className={`py-2 px-2.5 rounded-xl text-xs font-bold border transition-all flex items-center justify-center gap-1.5 cursor-pointer ${
                  inputMode === 'files'
                    ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                    : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                }`}
              >
                <ImageIcon size={14} /> {t?.pagesMode || 'Loose Files'}
              </button>

              <button
                onClick={() => setInputMode('folder')}
                className={`py-2 px-2.5 rounded-xl text-xs font-bold border transition-all flex items-center justify-center gap-1.5 cursor-pointer ${
                  inputMode === 'folder'
                    ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                    : 'border-[var(--border)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
                }`}
              >
                <FolderUp size={14} /> {t?.folderMode || 'Folder Scan'}
              </button>
            </div>

            {/* File upload or folder path */}
            {inputMode === 'files' ? (
              <label className="w-full flex items-center justify-between p-2.5 rounded-xl border border-dashed border-[var(--border)] bg-[var(--bg-card)] hover:border-[var(--accent)] cursor-pointer text-xs transition-all shadow-xs">
                <span className="font-medium text-[var(--text-soft)] truncate">
                  {inputFiles.length > 0 ? `${inputFiles.length} ${t?.filesSelected || 'files'}` : (t?.selectPages || 'Choose images...')}
                </span>
                <span className="px-2.5 py-1 rounded-lg bg-[var(--accent)] text-white font-bold text-xs shrink-0">
                  {t?.browseFiles || 'Browse'}
                </span>
                <input
                  type="file"
                  multiple
                  accept="image/*"
                  onChange={(e) => handleInputFilesChange(e.target.files)}
                  className="hidden"
                />
              </label>
            ) : (
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  placeholder="C:\\Manga\\Chapter01"
                  value={folderPath}
                  onChange={(e) => setFolderPath(e.target.value)}
                  className="flex-1 min-w-0 px-2.5 py-2 rounded-xl text-xs font-mono bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)]"
                />
                <button
                  onClick={handlePickFolder}
                  className="px-2.5 py-2 rounded-xl bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] text-xs font-bold flex items-center gap-1 shrink-0 cursor-pointer shadow-xs"
                  title={t?.browseFolder || 'Browse Folder'}
                >
                  <FolderUp size={14} />
                </button>
              </div>
            )}

            {/* Queue List / Grid */}
            {pagesCount > 0 && (
              <div className="space-y-2 pt-1 border-t border-[var(--border)]">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
                    {t?.queueLabel || 'Page Queue'} ({pagesCount})
                  </span>

                  <div className="flex items-center gap-1">
                    <button
                      onClick={() => setInputViewMode('list')}
                      className={`p-1 rounded-md cursor-pointer ${
                        inputViewMode === 'list' ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-dim)] hover:text-[var(--text-main)]'
                      }`}
                      title={t?.viewList || 'List'}
                    >
                      <List size={13} />
                    </button>
                    <button
                      onClick={() => setInputViewMode('grid')}
                      className={`p-1 rounded-md cursor-pointer ${
                        inputViewMode === 'grid' ? 'bg-[var(--accent)] text-white' : 'text-[var(--text-dim)] hover:text-[var(--text-main)]'
                      }`}
                      title={t?.viewGrid || 'Grid'}
                    >
                      <LayoutGrid size={13} />
                    </button>
                    {inputMode === 'files' && (
                      <button
                        onClick={handleClearInputFiles}
                        className="p-1 rounded-md text-[var(--text-dim)] hover:text-rose-500 cursor-pointer ml-1"
                        title={t?.clearAll || 'Clear Queue'}
                      >
                        <Trash2 size={13} />
                      </button>
                    )}
                  </div>
                </div>

                {inputViewMode === 'list' ? (
                  <div className="max-h-[360px] overflow-y-auto space-y-1.5 pr-0.5">
                    {inputMode === 'files' ? (
                      Array.from(inputFiles).map((file, idx) => {
                        const isSelected = selectedInputIndex === idx;
                        return (
                          <div
                            key={idx}
                            onClick={() => onSelectInputItem(idx)}
                            className={`flex items-center justify-between p-2 rounded-xl border text-xs cursor-pointer transition-all ${
                              isSelected
                                ? 'border-[var(--accent)] bg-[var(--accent-glow)] ring-1 ring-[var(--accent)]/40 font-semibold'
                                : 'border-[var(--border)] bg-[var(--bg-card)] hover:border-[var(--border-lit)]'
                            }`}
                          >
                            <div className="flex items-center gap-2 overflow-hidden min-w-0">
                              <span className={`w-5 h-5 rounded-md text-[10px] font-mono font-bold flex items-center justify-center shrink-0 ${
                                isSelected ? 'bg-[var(--accent)] text-white' : 'bg-[var(--bg-input)] text-[var(--text-dim)]'
                              }`}>
                                {idx + 1}
                              </span>
                              <span className="truncate font-mono text-xs text-[var(--text-main)]" title={file.name}>
                                {file.name}
                              </span>
                            </div>
                            <div className="flex items-center gap-1 shrink-0">
                              {isSelected && (
                                <span className="text-[10px] text-[var(--accent)] font-bold">Active</span>
                              )}
                              <button
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleRemoveInputFile(idx);
                                }}
                                className="p-1 rounded hover:bg-rose-500/10 text-[var(--text-dim)] hover:text-rose-500 transition-colors"
                              >
                                <X size={12} />
                              </button>
                            </div>
                          </div>
                        );
                      })
                    ) : (
                      folderScannedImages.map((img, idx) => {
                        const isSelected = selectedInputIndex === idx;
                        return (
                          <div
                            key={idx}
                            onClick={() => onSelectInputItem(idx)}
                            className={`flex items-center justify-between p-2 rounded-xl border text-xs cursor-pointer transition-all ${
                              isSelected
                                ? 'border-[var(--accent)] bg-[var(--accent-glow)] ring-1 ring-[var(--accent)]/40 font-semibold'
                                : 'border-[var(--border)] bg-[var(--bg-card)] hover:border-[var(--border-lit)]'
                            }`}
                          >
                            <div className="flex items-center gap-2 overflow-hidden min-w-0">
                              <span className={`w-5 h-5 rounded-md text-[10px] font-mono font-bold flex items-center justify-center shrink-0 ${
                                isSelected ? 'bg-[var(--accent)] text-white' : 'bg-[var(--bg-input)] text-[var(--text-dim)]'
                              }`}>
                                {idx + 1}
                              </span>
                              <span className="truncate font-mono text-xs text-[var(--text-main)]" title={img.name}>
                                {img.name}
                              </span>
                            </div>
                            {isSelected && (
                              <span className="text-[10px] text-[var(--accent)] font-bold shrink-0">Active</span>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                ) : (
                  <div className="max-h-[360px] overflow-y-auto grid grid-cols-3 gap-1.5 p-1 border border-[var(--border)] rounded-xl bg-[var(--bg-card)]">
                    {inputMode === 'files' ? (
                      Array.from(inputFiles).map((file, idx) => {
                        const isSelected = selectedInputIndex === idx;
                        const previewUrl = filePreviews[idx]?.url;
                        return (
                          <div
                            key={idx}
                            onClick={() => onSelectInputItem(idx)}
                            className={`relative rounded-lg overflow-hidden border cursor-pointer h-20 transition-all ${
                              isSelected ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/40' : 'border-[var(--border)]'
                            }`}
                          >
                            {previewUrl ? (
                              <img src={previewUrl} alt={file.name} className="w-full h-full object-cover" />
                            ) : (
                              <div className="w-full h-full bg-black/10 flex items-center justify-center">
                                <ImageIcon size={16} className="text-[var(--text-dim)]" />
                              </div>
                            )}
                            <span className="absolute bottom-1 left-1 px-1 rounded bg-black/70 text-white text-[9px] font-mono">
                              #{idx + 1}
                            </span>
                          </div>
                        );
                      })
                    ) : (
                      folderScannedImages.map((img, idx) => {
                        const isSelected = selectedInputIndex === idx;
                        return (
                          <div
                            key={idx}
                            onClick={() => onSelectInputItem(idx)}
                            className={`relative rounded-lg overflow-hidden border cursor-pointer h-20 transition-all ${
                              isSelected ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/40' : 'border-[var(--border)]'
                            }`}
                          >
                            <img src={img.url} alt={img.name} className="w-full h-full object-cover" />
                            <span className="absolute bottom-1 left-1 px-1 rounded bg-black/70 text-white text-[9px] font-mono">
                              #{idx + 1}
                            </span>
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Session Output Name */}
            <div className="pt-2 border-t border-[var(--border)]">
              <label className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)] block mb-1">
                {t?.sessionName || 'Session Name'}
              </label>
              <input
                type="text"
                value={sessionName}
                onChange={(e) => setSessionName(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-xl text-xs font-mono bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-main)]"
              />
            </div>
          </>
        ) : (
          /* Reference Palette View */
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-2 text-xs font-bold text-[var(--text-main)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={useRefEnabled}
                  onChange={(e) => setUseRefEnabled(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>{t?.enablePaletteRef || 'Enable Palette Guidance'}</span>
              </label>
            </div>

            <p className="text-[11px] text-[var(--text-dim)] leading-snug">
              {t?.refPaletteHint || 'Palette references steer color style and tone without altering the line art.'}
            </p>

            <div className="space-y-2">
              <input
                type="file"
                accept="image/*"
                onChange={(e) => handleRefFileChange(e.target.files?.[0] || null)}
                className="w-full text-xs text-[var(--text-soft)] file:mr-2 file:py-1 file:px-2.5 file:rounded-lg file:border-0 file:text-xs file:font-bold file:bg-[var(--accent)] file:text-white hover:file:bg-[var(--accent-hover)] file:cursor-pointer"
              />

              {(refPreviewUrl || refPath) ? (
                <div className="relative rounded-2xl overflow-hidden border border-[var(--border)] h-44 bg-black/20 group">
                  <img
                    src={refPreviewUrl || `/api/media?path=${encodeURIComponent(refPath)}`}
                    alt="Palette Reference"
                    className="w-full h-full object-contain"
                  />
                  <button
                    onClick={handleClearRef}
                    className="absolute top-2 right-2 p-1.5 rounded-full bg-black/75 text-white hover:bg-rose-600 transition-colors cursor-pointer"
                    title={t?.removeRef || 'Remove Reference'}
                  >
                    <X size={14} />
                  </button>
                  <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded-md bg-black/70 text-white text-[10px] font-mono">
                    {refFile ? refFile.name : (refPath ? refPath.split(/[\\/]/).pop() : 'Active Ref')}
                  </div>
                </div>
              ) : (
                <div className="h-32 rounded-2xl border-2 border-dashed border-[var(--border)] flex flex-col items-center justify-center p-4 text-center text-[var(--text-dim)]">
                  <Palette size={24} className="mb-1 text-[var(--text-dim)]" />
                  <span className="text-xs font-semibold">{t?.noRefLoaded || 'No Palette Reference'}</span>
                  <span className="text-[10px] text-[var(--text-dim)]">{t?.dropRefPrompt || 'Upload a colored cover or palette sample'}</span>
                </div>
              )}
            </div>

            <div className="pt-2 border-t border-[var(--border)] space-y-1.5">
              <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold">
                <input
                  type="checkbox"
                  checked={autoRef}
                  onChange={(e) => setAutoRef(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>{t?.autoRef || 'Auto-chain pages in batch'}</span>
              </label>
              <p className="text-[10px] text-[var(--text-dim)] leading-snug">
                {t?.autoRefNote || 'Uses each completed page as the reference for the subsequent page to maintain color harmony.'}
              </p>
            </div>

            <div className="pt-2 border-t border-[var(--border)] space-y-1.5">
              <label className="flex items-center gap-2 text-xs text-[var(--text-soft)] cursor-pointer font-semibold">
                <input
                  type="checkbox"
                  checked={nativeReference}
                  onChange={(e) => setNativeReference(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>{t?.nativeReference || 'Native reference conditioning (experimental)'}</span>
              </label>
              <p className="text-[10px] text-[var(--text-dim)] leading-snug">
                {t?.nativeReferenceNote || 'Explicit reference also conditions FLUX as latents, not only as palette. Opt-in; unproven until a real run. Not model-tested.'}
              </p>
              {nativeReference && panelMode && (
                <p className="text-[10px] text-rose-500 leading-snug">
                  {t?.nativeRefPanelConflict || 'Unavailable with panel (grid) mode — queueing is refused while panel mode is on.'}
                </p>
              )}
              {nativeReference && (!refFile && !refPath) && (
                <p className="text-[10px] text-amber-500 leading-snug">
                  {t?.nativeRefMissingRef || 'Needs an explicit reference image — auto-chain alone does not qualify.'}
                </p>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
