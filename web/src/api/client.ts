import { API_BASE_URL, API_LABEL } from '@/config';

/** A failed call, with the readable message the API gave (FastAPI's `detail`) when there is one. */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const OFFLINE = `The AI service is not reachable at ${API_LABEL}. Start it, then try again.`;

/** The readable part of an error body: `detail` as text, FastAPI's list of validation errors, or `message`. */
function bodyMessage(body: unknown): string | null {
  if (!body || typeof body !== 'object') return null;
  const { detail, message } = body as { detail?: unknown; message?: unknown };
  if (typeof detail === 'string' && detail.trim()) return detail.trim();
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => (item && typeof item === 'object' && 'msg' in item ? String((item as { msg: unknown }).msg) : null))
      .filter((part): part is string => !!part);
    if (parts.length > 0) return parts.join(' ');
  }
  if (detail && typeof detail === 'object' && typeof (detail as { message?: unknown }).message === 'string') {
    return (detail as { message: string }).message;
  }
  if (typeof message === 'string' && message.trim()) return message.trim();
  return null;
}

function parse(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function failure(status: number, body: unknown, statusText = ''): ApiError {
  const code = [status, statusText].filter(Boolean).join(' ');
  const fallback = status === 404 ? 'Not found.' : status >= 500 ? `The AI service failed (${code}).` : `The request failed (${code}).`;
  // A short plain-text body is shown as it is; an HTML error page is not.
  const text = typeof body === 'string' && body.trim() && body.length < 300 && !body.trim().startsWith('<') ? body.trim() : null;
  return new ApiError(bodyMessage(body) ?? text ?? fallback, status);
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers = new Headers({ Accept: 'application/json' });
  let payload: BodyInit | undefined;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) {
    headers.set('Content-Type', 'application/json');
    payload = JSON.stringify(body);
  }
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { method, headers, body: payload, signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new ApiError(OFFLINE, 0);
  }
  const parsed = parse(await response.text());
  if (!response.ok) throw failure(response.status, parsed, response.statusText);
  return parsed as T;
}

export const http = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>('GET', path, undefined, signal),
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('POST', path, body, signal),
  delete: (path: string) => request<void>('DELETE', path),
};

/** Sends a form with upload progress (0..1), which fetch cannot report; abort with the signal. */
export function upload<T>(path: string, form: FormData, onProgress?: (share: number) => void, signal?: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE_URL}${path}`);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(Math.min(1, event.loaded / event.total));
    };
    xhr.onload = () => {
      const parsed = parse(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) resolve(parsed as T);
      else reject(failure(xhr.status, parsed, xhr.statusText));
    };
    xhr.onerror = () => reject(new ApiError(OFFLINE, 0));
    xhr.onabort = () => reject(new DOMException('The upload was cancelled.', 'AbortError'));
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException('The upload was cancelled.', 'AbortError'));
        return;
      }
      signal.addEventListener('abort', () => xhr.abort(), { once: true });
    }
    xhr.send(form);
  });
}

/** A message to show for a failed call. */
export function errorText(error: unknown, fallback: string): string {
  if (error instanceof ApiError) return error.message || fallback;
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

export const isAbort = (error: unknown): boolean => error instanceof DOMException && error.name === 'AbortError';
