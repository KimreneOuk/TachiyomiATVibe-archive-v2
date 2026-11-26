import React from 'react';
import { Wand2, Columns2 } from 'lucide-react';

// Session result strip: thumbnails of this session's retained outputs with
// per-item select / use-as-reference / compare-with actions. Extracted
// verbatim from ComparisonCanvas so the bottom dock can host it.
export default function GalleryStrip({
  gallery,
  selectedGalleryItem,
  onSelectGalleryItem,
  onUseAsReference,
  onCompareWith,
  compareItem,
  t
}) {
  if (!gallery || gallery.length === 0) return null;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
          {t?.galleryTitle || 'Session Gallery'} ({gallery.length})
        </span>
        <span className="text-[10px] text-[var(--text-dim)]">
          Select page to compare layers & inspect configuration
        </span>
      </div>

      <div className="flex gap-2 overflow-x-auto pb-1">
        {gallery.map((item, idx) => {
          const itemKey = item.run?.id || item.url || item.full_path;
          const isSelected = selectedGalleryItem && (
            (selectedGalleryItem.run?.id && item.run?.id === selectedGalleryItem.run.id) ||
            (selectedGalleryItem.url && item.url === selectedGalleryItem.url) ||
            (selectedGalleryItem.full_path && item.full_path === selectedGalleryItem.full_path)
          );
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
                aria-label={`Select ${item.name || `result #${idx + 1}`}`}
                aria-current={isSelected ? 'true' : undefined}
                className="block cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[var(--accent)]"
              >
                <img src={item.url} alt={item.name} className="h-16 w-24 object-cover" />
              </button>
              <span className="absolute bottom-1 left-1 px-1 rounded bg-black/70 text-white text-[9px] font-mono pointer-events-none">
                #{idx + 1}
              </span>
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
                className={`absolute top-1 left-1 p-1 rounded-md transition-all cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  compareItem && (compareItem.run?.id === item.run?.id || compareItem.url === item.url)
                    ? 'bg-[var(--accent)] text-white opacity-100'
                    : 'bg-black/75 text-white opacity-0 focus-visible:opacity-100 group-hover:opacity-100 hover:bg-[var(--accent)]'
                }`}
              >
                <Columns2 size={11} />
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
