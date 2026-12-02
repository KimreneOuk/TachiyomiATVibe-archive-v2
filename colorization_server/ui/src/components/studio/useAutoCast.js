import { useEffect, useRef, useState } from 'react';
import { analyzeCastPage } from './cast_review_api';

const preference = 'studio-auto-cast';

export function useAutoCast({ pageUrl, scope, paused }) {
  const [enabled, setEnabled] = useState(() => localStorage.getItem(preference) !== 'off');
  const [result, setResult] = useState(null);
  const [revision, setRevision] = useState(0);
  const inFlight = useRef(Promise.resolve());
  const key = pageUrl && scope.trim() ? JSON.stringify([pageUrl, scope.trim(), revision]) : null;
  const current = key && result?.key === key ? result : null;

  useEffect(() => {
    localStorage.setItem(preference, enabled ? 'on' : 'off');
  }, [enabled]);

  useEffect(() => {
    if (!enabled || !key || paused || current) return;
    const controller = new AbortController();
    const { signal } = controller;
    const timer = setTimeout(() => {
      // Finish one server inference before uploading the latest page.
      inFlight.current = inFlight.current.then(async () => {
        if (signal.aborted) return;
        try {
          const page = await fetch(pageUrl, { signal });
          if (!page.ok) throw new Error(`Could not load the page (${page.status}).`);
          const image = await page.blob();
          if (signal.aborted) return;
          const analysis = await analyzeCastPage(scope.trim(), image);
          if (!signal.aborted) setResult({ key, analysis });
        } catch (error) {
          if (!signal.aborted) setResult({ key, error: error.message });
        }
      });
    }, 250);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [current, enabled, key, pageUrl, paused, scope]);

  function refresh() {
    setRevision((value) => value + 1);
  }

  return {
    enabled,
    setEnabled,
    refresh,
    analysis: enabled ? current?.analysis : null,
    error: enabled ? current?.error : null,
    pending: Boolean(enabled && key && !paused && !current),
  };
}
