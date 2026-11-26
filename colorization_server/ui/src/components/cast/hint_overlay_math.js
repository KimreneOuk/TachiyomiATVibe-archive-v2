/**
 * Pure geometry for the hint-dot overlay: pointer -> normalized page coords,
 * dot -> display position/radius, and px hit-testing. No DOM access here so
 * Node tests can exercise every path with plain rect objects.
 */
import { clampUnit, dotKey } from './hint_contracts.js';

export function pointerToNormalized(clientX, clientY, rect) {
  const width = rect && rect.width > 0 ? rect.width : 0;
  const height = rect && rect.height > 0 ? rect.height : 0;
  const left = rect ? rect.left : 0;
  const top = rect ? rect.top : 0;
  return {
    x: width > 0 ? clampUnit((clientX - left) / width) : 0,
    y: height > 0 ? clampUnit((clientY - top) / height) : 0,
  };
}

/**
 * Display radius of a dot in screen px. The backend renders r = max(5, patch/4)
 * at page scale; the overlay keeps that proportion via the page/rect scale.
 */
export function displayRadius(dot, rect, pageW) {
  const patch = Number(dot && dot.patch) || 0;
  if (patch <= 0) return 0;
  const scale = pageW > 0 && rect && rect.width > 0 ? rect.width / pageW : 1;
  return Math.max(4, (patch / 4) * scale);
}

export function dotToDisplay(dot, rect, pageW) {
  if (!rect || rect.width <= 0 || rect.height <= 0) return null;
  return {
    key: dotKey(dot),
    cx: clampUnit(dot.x) * rect.width,
    cy: clampUnit(dot.y) * rect.height,
    r: displayRadius(dot, rect, pageW),
  };
}

/** Nearest enabled-or-disabled dot within tolerancePx of the point, or null. */
export function hitTestDot(px, py, dots, rect, pageW, tolerancePx = 12) {
  if (!rect || rect.width <= 0 || rect.height <= 0) return null;
  let best = null;
  let bestDist = Infinity;
  for (const dot of Array.isArray(dots) ? dots : []) {
    const pos = dotToDisplay(dot, rect, pageW);
    if (!pos) continue;
    const reach = Math.max(pos.r + 2, tolerancePx);
    const dist = Math.hypot(px - pos.cx, py - pos.cy);
    if (dist <= reach && dist < bestDist) {
      best = pos.key;
      bestDist = dist;
    }
  }
  return best;
}
