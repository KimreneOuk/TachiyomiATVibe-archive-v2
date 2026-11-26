import React, { useState, useEffect, useRef } from 'react';
import { Plus, X, Copy } from 'lucide-react';
import { tabsEqualConfig } from './config_tabs';

export default function ConfigTabsBar({
  tabs,
  activeTabId,
  queueJobs,
  onSelectTab,
  onDuplicateTab,
  onRenameTab,
  onRemoveTab,
  t
}) {
  const [editingId, setEditingId] = useState(null);
  const [draftName, setDraftName] = useState('');
  const inputRef = useRef(null);

  useEffect(() => {
    if (editingId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingId]);

  const activeJobsFor = (tabId) => queueJobs.filter(
    (job) => job.tabId === tabId && (job.status === 'pending' || job.status === 'running')
  ).length;
  const lastQueuedConfigFor = (tabId) => {
    for (let i = queueJobs.length - 1; i >= 0; i--) {
      if (queueJobs[i].tabId === tabId) return queueJobs[i].config;
    }
    return null;
  };
  const commitRename = () => {
    if (editingId && draftName.trim()) onRenameTab(editingId, draftName.trim());
    setEditingId(null);
  };

  return (
    <div className="px-4 pt-3 shrink-0">
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {tabs.map((tab) => {
          const isActive = tab.id === activeTabId;
          const queuedCount = activeJobsFor(tab.id);
          const dirty = lastQueuedConfigFor(tab.id)
            ? !tabsEqualConfig(tab.config, lastQueuedConfigFor(tab.id))
            : false;
          return (
            <div
              key={tab.id}
              onClick={() => onSelectTab(tab.id)}
              onDoubleClick={() => { setEditingId(tab.id); setDraftName(tab.name); }}
              className={`group flex items-center gap-1.5 pl-2.5 pr-1.5 py-1.5 rounded-xl border text-xs font-bold cursor-pointer transition-all shrink-0 ${
                isActive
                  ? 'border-[var(--accent)] bg-[var(--accent-glow)] text-[var(--accent)]'
                  : 'border-[var(--border)] bg-[var(--bg-card)] text-[var(--text-soft)] hover:border-[var(--border-lit)]'
              }`}
            >
              {editingId === tab.id ? (
                <input
                  ref={inputRef}
                  value={draftName}
                  onChange={(e) => setDraftName(e.target.value)}
                  onBlur={commitRename}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') commitRename();
                    if (e.key === 'Escape') setEditingId(null);
                  }}
                  onClick={(e) => e.stopPropagation()}
                  className="w-24 bg-transparent outline-none text-xs font-bold"
                />
              ) : (
                <span className="flex items-center gap-1.5">
                  {dirty && <span className="w-1.5 h-1.5 rounded-full bg-amber-400" title="Edited since last queue" />}
                  <span>{tab.name}</span>
                  {queuedCount > 0 && (
                    <span className="px-1.5 py-0.5 rounded-full bg-[var(--accent)] text-white text-[9px] font-mono">
                      {queuedCount}
                    </span>
                  )}
                </span>
              )}
              <button
                onClick={(e) => { e.stopPropagation(); onDuplicateTab(tab.id); }}
                className="p-0.5 rounded opacity-0 group-hover:opacity-100 text-[var(--text-dim)] hover:text-[var(--accent)] transition-all"
                title={t?.duplicateTabTitle || 'Duplicate configuration'}
              >
                <Copy size={12} />
              </button>
              {tabs.length > 1 && (
                <button
                  onClick={(e) => { e.stopPropagation(); onRemoveTab(tab.id); }}
                  className="p-0.5 rounded opacity-0 group-hover:opacity-100 text-[var(--text-dim)] hover:text-rose-500 transition-all"
                  title={t?.removeTabTitle || 'Remove configuration'}
                >
                  <X size={12} />
                </button>
              )}
            </div>
          );
        })}
        <button
          onClick={() => onDuplicateTab(activeTabId)}
          className="p-1.5 rounded-lg border border-dashed border-[var(--border)] text-[var(--text-dim)] hover:text-[var(--accent)] hover:border-[var(--accent)] transition-all shrink-0 cursor-pointer"
          title={t?.duplicateTabTitle || 'Duplicate active configuration'}
        >
          <Plus size={13} />
        </button>
      </div>
    </div>
  );
}
