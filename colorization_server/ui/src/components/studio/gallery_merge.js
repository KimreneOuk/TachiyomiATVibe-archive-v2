// Merges SSE gallery events: rebuilds replace their target in place
// (idempotent), standard runs carry snapshots, 'accumulate' unions by
// identity so queued jobs keep prior results.
export function galleryItemsMatch(a, b) {
  if (!a || !b) return false;
  return Boolean(
    (a.run?.id && b.run?.id && a.run.id === b.run.id) ||
    (a.url && b.url && a.url === b.url) ||
    (a.full_path && b.full_path && a.full_path === b.full_path)
  );
}

export function mergeGalleryEvents({
  prevGallery = [],
  incomingGallery = [],
  isSingleRebuild = false,
  itemToRebuild = null,
  activeSnapshot = null,
  rebuildState = null, // mutable tracker: { lastReplacedIndex?: number, stableRebuiltId?: string }
  mergeMode = 'replace',
}) {
  const prevMap = new Map();
  (prevGallery || []).forEach((item) => {
    if (item.run?.id) prevMap.set(item.run.id, item);
    if (item.url) prevMap.set(item.url, item);
    if (item.full_path) prevMap.set(item.full_path, item);
  });

  const merged = (incomingGallery || []).map((it) => {
    const existing = (it.run?.id && prevMap.get(it.run.id)) ||
      (it.url && prevMap.get(it.url)) ||
      (it.full_path && prevMap.get(it.full_path));
    return {
      ...it,
      configSnapshot: it.run?.submitted || existing?.configSnapshot || activeSnapshot,
    };
  });

  if (isSingleRebuild && itemToRebuild) {
    const updated = [...prevGallery];
    const targetRunId = itemToRebuild.run?.id;
    const targetUrl = itemToRebuild.url;
    const targetFullPath = itemToRebuild.full_path;

    merged.forEach((newItem) => {
      let idx = -1;

      // 1. Check if newItem matches an already-inserted card from a previous SSE event in this rebuild
      if (newItem.run?.id) {
        idx = updated.findIndex((u) => u.run?.id === newItem.run.id);
      }
      if (idx < 0 && newItem.url) {
        idx = updated.findIndex((u) => u.url === newItem.url);
      }
      if (idx < 0 && newItem.full_path) {
        idx = updated.findIndex((u) => u.full_path === newItem.full_path);
      }
      if (idx < 0 && rebuildState?.stableRebuiltId) {
        idx = updated.findIndex((u) =>
          (u.run?.id && u.run.id === rebuildState.stableRebuiltId) ||
          (u.url && u.url === rebuildState.stableRebuiltId) ||
          (u.full_path && u.full_path === rebuildState.stableRebuiltId)
        );
      }

      // 2. If not yet matched, find the original target item to replace
      if (idx < 0) {
        if (targetRunId) {
          idx = updated.findIndex((u) => u.run?.id === targetRunId);
        }
        if (idx < 0 && targetUrl) {
          idx = updated.findIndex((u) => u.url === targetUrl);
        }
        if (idx < 0 && targetFullPath) {
          idx = updated.findIndex((u) => u.full_path === targetFullPath);
        }
        if (idx < 0) {
          idx = updated.indexOf(itemToRebuild);
        }
      }

      // 3. Fallback to lastReplacedIndex if tracked and within range
      if (
        idx < 0 &&
        rebuildState &&
        typeof rebuildState.lastReplacedIndex === 'number' &&
        rebuildState.lastReplacedIndex >= 0 &&
        rebuildState.lastReplacedIndex < updated.length
      ) {
        idx = rebuildState.lastReplacedIndex;
      }

      if (idx >= 0) {
        updated[idx] = newItem;
        if (rebuildState) {
          rebuildState.lastReplacedIndex = idx;
          if (newItem.run?.id) rebuildState.stableRebuiltId = newItem.run.id;
          else if (newItem.url) rebuildState.stableRebuiltId = newItem.url;
          else if (newItem.full_path) rebuildState.stableRebuiltId = newItem.full_path;
        }
      } else {
        updated.push(newItem);
        if (rebuildState) {
          rebuildState.lastReplacedIndex = updated.length - 1;
          if (newItem.run?.id) rebuildState.stableRebuiltId = newItem.run.id;
        }
      }
    });

    return { updatedGallery: updated, merged };
  }

  if (mergeMode === 'accumulate') {
    const superseded = new Set();
    merged.forEach((item) => {
      prevGallery.forEach((prev) => {
        if (galleryItemsMatch(prev, item)) superseded.add(prev);
      });
    });
    const retained = prevGallery.filter((prev) => !superseded.has(prev));
    const union = [...retained, ...merged];
    return { updatedGallery: union, merged: union };
  }

  return { updatedGallery: merged, merged };
}
