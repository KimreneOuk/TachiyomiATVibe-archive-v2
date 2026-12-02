import { Wand2, Columns2 } from 'lucide-react';
import { describeRun, runVersionKey } from './run_versions';

export default function GalleryStrip({
  gallery,
  selectedGalleryItem,
  onSelectGalleryItem,
  onUseAsReference,
  onCompareWith,
  compareItem,
  onLoadSavedRuns,
  loadingSavedRuns,
  t
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
          {t?.galleryTitle || 'Session Gallery'} ({gallery.length})
        </span>
        <button type="button" onClick={onLoadSavedRuns} disabled={loadingSavedRuns}
          className="rounded-md border border-[var(--border)] px-2 py-1 text-xs font-medium text-[var(--text-main)] disabled:opacity-50">
          {loadingSavedRuns ? 'Loading saved runs…' : 'Load saved runs'}
        </button>
      </div>

      {gallery.length === 0 && <p className="text-xs text-[var(--text-soft)]">Run a page or load outputs saved under this session name.</p>}
      <div className="flex gap-2 overflow-x-auto pb-1">
        {gallery.map((item, idx) => {
          const itemKey = runVersionKey(item);
          const isSelected = itemKey && itemKey === runVersionKey(selectedGalleryItem);
          const settings = describeRun(item) || item.batch || 'Settings unavailable';
          return (
            <div
              key={itemKey || idx}
              className={`relative group shrink-0 rounded-xl overflow-hidden border transition-all ${
                isSelected
                  ? 'border-[var(--accent)] ring-2 ring-[var(--accent)]/40'
                  : 'border-[var(--border)] hover:border-[var(--border-lit)]'
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectGalleryItem(item)}
                aria-label={`Select ${item.name || `result #${idx + 1}`} · ${settings}`}
                aria-current={isSelected ? 'true' : undefined}
                className="block w-32 cursor-pointer text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--accent)]"
              >
                <img src={item.url} alt="" className="h-14 w-full object-cover" />
                <span className="block truncate px-2 pt-1 text-xs font-semibold">{item.name}</span>
                <span className="block truncate px-2 text-[10px] text-[var(--text-soft)]" title={settings}>{settings}</span>
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onUseAsReference(item);
                }}
                aria-label={t?.useAsRef || 'Use as Color Reference'}
                title={t?.useAsRef || 'Use as Color Reference'}
                className="absolute top-1 right-1 p-1 rounded-md bg-black/75 text-white opacity-0 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] group-hover:opacity-100 hover:bg-[var(--accent)] transition-all cursor-pointer"
              >
                <Wand2 size={11} />
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onCompareWith(item);
                }}
                aria-label={t?.compareWith || 'Compare with selected result'}
                title={t?.compareWith || 'Compare with selected result'}
                className={`mx-2 my-1 inline-flex items-center gap-1 rounded-md px-1 py-0.5 text-[10px] font-semibold transition-all cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  itemKey && runVersionKey(compareItem) === itemKey
                    ? 'bg-[var(--accent)] text-white'
                    : 'text-[var(--text-soft)] hover:bg-[var(--bg-input)]'
                }`}
              >
                <Columns2 size={11} /> Compare
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
