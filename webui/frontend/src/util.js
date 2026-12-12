import { useEffect, useEffectEvent } from 'react';

export async function api(path, { method = 'GET', body } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      // The server refuses mutations without this content type (CSRF guard).
      headers: method === 'GET' ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(method === 'GET' ? 10_000 : 60_000),
    });
  } catch {
    throw Object.assign(new Error('The web UI server did not answer.'), { status: 0 });
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const message = data?.error || `Request failed (HTTP ${response.status}).`;
    throw Object.assign(new Error(message), { status: response.status });
  }
  return data;
}

export const profileUrl = (name) => `/api/profiles/${encodeURIComponent(name)}`;

/** Run `fn` now, then `ms` after each run finishes; a new `key` restarts. `fn` handles its own errors. */
export function usePoll(fn, ms, enabled = true, key = '') {
  const run = useEffectEvent(fn);
  useEffect(() => {
    if (!enabled) return undefined;
    let timer;
    let stopped = false;
    const loop = async () => {
      await run();
      if (!stopped) timer = setTimeout(loop, ms);
    };
    loop();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [ms, enabled, key]);
}

export const count = (n) => Number(n).toLocaleString('en-US', { maximumFractionDigits: 3 });

// Non-breaking spaces keep a number and its unit on one line.
export const gib = (bytes) => (bytes == null ? null : `${(bytes / 2 ** 30).toFixed(1)}\u00a0GiB`);

export const missingFiles = (keys) => `Missing ${keys.length > 1 ? 'files' : 'file'}: ${keys.join(', ')}`;

export function duration(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return `${s}\u00a0s`;
  if (s < 3600) return `${Math.floor(s / 60)}\u00a0min`;
  if (s < 86400) return `${Math.floor(s / 3600)}\u00a0h\u00a0${Math.floor((s % 3600) / 60)}\u00a0min`;
  return `${Math.floor(s / 86400)}\u00a0d\u00a0${Math.floor((s % 86400) / 3600)}\u00a0h`;
}

// Engine log formats: "date time ERR ...", journal "<3>...", or JSON with "level".
export function logLevel(line) {
  if (/^<[0-3]>|(^|\s)(ERR|ERROR|FATAL)\b|"level":"error"/.test(line)) return 'error';
  if (/^<4>|(^|\s)(WRN|WARN|WARNING)\b|"level":"warn"/.test(line)) return 'warning';
  return null;
}
