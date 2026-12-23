/**
 * Where the AI service's app API runs. VITE_API_BASE_URL wins when set. Otherwise the dev server (port 5180) talks to
 * the service on its default port, and a production build talks to the origin that serves it: the service serves
 * web/dist itself, so one process on port 8180 is UI and API.
 */
const configured = import.meta.env.VITE_API_BASE_URL?.trim();

export const API_BASE_URL = (configured || (import.meta.env.DEV ? 'http://localhost:8180' : '')).replace(/\/+$/, '');

/** What to call the service in messages: its address, or "this page's server" for a same-origin build. */
export const API_LABEL = API_BASE_URL || window.location.origin;

/** A full URL for a path the API gave (such as a run's `/media/...` video); absolute URLs are kept as they are. */
export function apiUrl(path: string): string {
  if (/^(https?:|blob:|data:)/i.test(path)) return path;
  return `${API_BASE_URL}${path.startsWith('/') ? '' : '/'}${path}`;
}
