import { useState, useEffect, useCallback, useRef } from 'react';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

/**
 * Fetches live JSON from the SkyAQI backend API with caching awareness,
 * manual force-refresh, safe non-JSON error reporting, and auto-polling.
 */
export function useLiveAPI(url, { refreshIntervalMs = 10 * 60 * 1000 } = {}) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const load = useCallback(
    async ({ force = false, background = false } = {}) => {
      if (!url) return;
      if (background || force) setRefreshing(true);
      else setLoading(true);
      setError(null);

      try {
        const sep = url.includes('?') ? '&' : '?';
        const fullUrl = url.startsWith('http') ? url : `${API_BASE}${url}`;
        const target = force ? `${fullUrl}${sep}force=true` : fullUrl;
        const res = await fetch(target, { cache: 'no-store' });
        const contentType = res.headers.get('content-type') || '';
        const text = await res.text();

        let json;
        try {
          json = JSON.parse(text);
        } catch {
          throw new Error(
            `HTTP ${res.status} (${contentType || 'unknown'}): expected JSON from ${url}, received ${text.slice(0, 80).replace(/\s+/g, ' ')}`
          );
        }

        if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
        if (mountedRef.current) {
          setData(json);
          setError(null);
        }
      } catch (err) {
        if (mountedRef.current) {
          setError(err.message || 'Unable to reach live API server');
        }
      } finally {
        if (mountedRef.current) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    },
    [url]
  );

  useEffect(() => {
    load({ force: false, background: false });
  }, [load]);

  useEffect(() => {
    if (!refreshIntervalMs) return undefined;
    const id = setInterval(() => load({ force: false, background: true }), refreshIntervalMs);
    return () => clearInterval(id);
  }, [load, refreshIntervalMs]);

  const refetch = useCallback((force = true) => load({ force, background: true }), [load]);

  return { data, loading, refreshing, error, refetch };
}
