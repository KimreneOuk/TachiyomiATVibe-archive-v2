import { useEffect, useRef, useState } from 'react';

// Bottom dock layout behavior: collapsed/expanded, pixel height, active tab,
// and the one-shot auto-open on first content arrival. Pure clamping is
// exported for the Node suite; the React wiring is presentation-only.
export const DOCK_MIN_HEIGHT = 96;
export const DOCK_MAX_HEIGHT = 480;
export const DOCK_HEIGHT_STEP = 24;

export function clampDockHeight(px) {
  return Math.min(DOCK_MAX_HEIGHT, Math.max(DOCK_MIN_HEIGHT, px));
}

export function useDockLayout({ contentCount }) {
  const [tab, setTab] = useState('history');
  const [collapsed, setCollapsed] = useState(true);
  const [height, setHeight] = useState(160);
  const prevContentRef = useRef(0);
  useEffect(() => {
    if (prevContentRef.current === 0 && contentCount > 0) setCollapsed(false);
    prevContentRef.current = contentCount;
  }, [contentCount]);
  const openTab = (next) => {
    setCollapsed(false);
    setTab(next);
  };
  return { tab, setTab, collapsed, setCollapsed, height, setHeight, openTab };
}
