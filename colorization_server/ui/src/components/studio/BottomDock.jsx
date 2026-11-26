import React, { useCallback } from 'react';
import { ChevronUp, ChevronDown } from 'lucide-react';
import { clampDockHeight, DOCK_MIN_HEIGHT, DOCK_MAX_HEIGHT, DOCK_HEIGHT_STEP } from './useDockLayout';

// Workspace bottom dock: owns only collapse, drag-resize and tab switching.
// Tab content is composed by App, so the shell stays domain-agnostic; tabs
// carry { id, label, count?, dot?, content?, emptyText? }.
export default function BottomDock({
  tabs,
  activeTabId,
  onTabChange,
  collapsed,
  onToggleCollapsed,
  height,
  onHeightChange
}) {
  const startResize = useCallback((e) => {
    e.preventDefault();
    const startY = e.clientY;
    const startHeight = height;
    const onMove = (ev) => {
      onHeightChange(clampDockHeight(startHeight + (startY - ev.clientY)));
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  }, [height, onHeightChange]);

  const resizeByKeyboard = useCallback((delta) => {
    onHeightChange(clampDockHeight(height + delta));
  }, [height, onHeightChange]);

  const onSeparatorKeyDown = useCallback((e) => {
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      resizeByKeyboard(DOCK_HEIGHT_STEP);
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      resizeByKeyboard(-DOCK_HEIGHT_STEP);
    } else if (e.key === 'Home') {
      e.preventDefault();
      onHeightChange(DOCK_MIN_HEIGHT);
    } else if (e.key === 'End') {
      e.preventDefault();
      onHeightChange(DOCK_MAX_HEIGHT);
    }
  }, [resizeByKeyboard, onHeightChange]);

  const activate = (id) => {
    onTabChange(id);
    if (collapsed) onToggleCollapsed(false);
  };

  if (collapsed) {
    return (
      <div className="shrink-0 border-t border-[var(--border)] bg-[var(--bg-panel)] h-8 flex items-center gap-1 px-2" data-testid="bottom-dock-collapsed">
        <button
          onClick={() => onToggleCollapsed(false)}
          className="p-1 rounded-md text-[var(--text-dim)] hover:text-[var(--text-main)] hover:bg-[var(--bg-input)] transition-all cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          title="Expand dock"
          aria-label="Expand dock"
        >
          <ChevronUp size={14} />
        </button>
        {tabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => activate(tab.id)}
            className={`px-2 py-0.5 rounded-md text-[10px] font-bold transition-all cursor-pointer flex items-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
              tab.id === activeTabId && tab.count !== undefined
                ? 'text-[var(--accent)]'
                : 'text-[var(--text-dim)] hover:text-[var(--text-main)] hover:bg-[var(--bg-input)]'
            }`}
          >
            <span>{tab.label}</span>
            {tab.count !== undefined && <span className="font-mono">({tab.count})</span>}
            {tab.dot && (
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse" aria-hidden="true" />
            )}
            {tab.dot && <span className="sr-only">(busy)</span>}
          </button>
        ))}
      </div>
    );
  }

  const active = tabs.find((tab) => tab.id === activeTabId) || tabs[0];
  const activeIndex = tabs.findIndex((tab) => tab.id === active?.id);
  return (
    <div
      className="shrink-0 border-t border-[var(--border)] bg-[var(--bg-panel)] flex flex-col"
      style={{ height }}
      data-testid="bottom-dock"
    >
      <div
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize dock height"
        tabIndex={0}
        aria-valuenow={height}
        aria-valuemin={DOCK_MIN_HEIGHT}
        aria-valuemax={DOCK_MAX_HEIGHT}
        onMouseDown={startResize}
        onKeyDown={onSeparatorKeyDown}
        className="h-1.5 cursor-row-resize bg-transparent hover:bg-[var(--accent)]/20 transition-colors shrink-0 focus-visible:outline-none focus-visible:bg-[var(--accent)]/40"
        title="Drag or press ArrowUp/ArrowDown to resize dock"
      />
      <div className="flex items-center justify-between px-2 shrink-0">
        <div className="flex items-center gap-1" role="tablist" aria-label="Dock sections">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              role="tab"
              id={`dock-tab-${tab.id}`}
              aria-selected={tab.id === active?.id}
              aria-controls={`dock-panel-${tab.id}`}
              tabIndex={tab.id === active?.id ? 0 : -1}
              onClick={() => onTabChange(tab.id)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                  e.preventDefault();
                  const offset = e.key === 'ArrowRight' ? 1 : -1;
                  const next = tabs[(activeIndex + offset + tabs.length) % tabs.length];
                  onTabChange(next.id);
                  // Roving focus follows selection per the ARIA tabs pattern.
                  requestAnimationFrame(() => {
                    const el = document.getElementById(`dock-tab-${next.id}`);
                    if (el) el.focus();
                  });
                }
              }}
              className={`px-2.5 py-1 rounded-t-md text-[10px] font-bold transition-all cursor-pointer flex items-center gap-1 border-b-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                tab.id === active?.id
                  ? 'text-[var(--accent)] border-[var(--accent)]'
                  : 'text-[var(--text-dim)] border-transparent hover:text-[var(--text-main)]'
              }`}
            >
              <span>{tab.label}</span>
              {tab.count !== undefined && <span className="font-mono">({tab.count})</span>}
              {tab.dot && (
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)] animate-pulse" aria-hidden="true" />
              )}
              {tab.dot && <span className="sr-only">(busy)</span>}
            </button>
          ))}
        </div>
        <button
          onClick={() => onToggleCollapsed(true)}
          className="p-1 rounded-md text-[var(--text-dim)] hover:text-[var(--text-main)] hover:bg-[var(--bg-input)] transition-all cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          title="Collapse dock"
          aria-label="Collapse dock"
        >
          <ChevronDown size={14} />
        </button>
      </div>
      <div
        role="tabpanel"
        id={`dock-panel-${active?.id}`}
        aria-labelledby={`dock-tab-${active?.id}`}
        tabIndex={0}
        className="flex-1 min-h-0 overflow-y-auto px-3 pb-2 pt-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--accent)]"
        data-testid="bottom-dock-content"
      >
        {active?.content || (
          <p className="text-[11px] text-[var(--text-dim)] font-mono pt-2">
            {active?.emptyText || 'Nothing here yet.'}
          </p>
        )}
      </div>
    </div>
  );
}
