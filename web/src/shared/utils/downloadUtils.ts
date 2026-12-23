/** Makes free text (e.g. a session title) safe to use as a filename part: strips illegal characters, spaces become underscores. */
export function toFileNamePart(value: string, fallback = 'Session'): string {
  const cleaned = value
    .replace(/[\\/:*?"<>|]/g, '')
    .trim()
    .replace(/\s+/g, '_')
    .replace(/_+/g, '_')
    .slice(0, 80);
  return cleaned || fallback;
}

/** Saves a Blob (e.g. a CSV/file response) to disk via a temporary anchor click. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
