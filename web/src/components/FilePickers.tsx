import React, { useEffect, useRef, useState } from 'react';
import { FileText, FileVideo, Paperclip, UploadCloud, X } from 'lucide-react';
import { Button } from '@/shared/components/themeComponents';
import { toast } from '@/shared/utils/toastUtils';
import { MAX_CONTEXT_BYTES, MAX_CONTEXT_FILES } from '@/api';
import { fileSize } from './presentation';

export const CHECKLIST_ACCEPT = '.pdf,.docx,.xlsx,.txt,.md,.csv,.png,.jpg,.jpeg,.webp';
export const CHECKLIST_EXTENSIONS = CHECKLIST_ACCEPT.split(',');
/** Context is read as text, so no photos. */
const CONTEXT_ACCEPT = '.pdf,.docx,.xlsx,.txt,.md,.csv';
const CONTEXT_EXTENSIONS = CONTEXT_ACCEPT.split(',');
export const VIDEO_ACCEPT = 'video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm';
export const VIDEO_EXTENSIONS = ['.mp4', '.mov', '.webm'];

export const extension = (name: string): string => (name.includes('.') ? name.slice(name.lastIndexOf('.')).toLowerCase() : '');
const fileKey = (file: File) => `${file.name}:${file.size}:${file.lastModified}`;

/** A file row: what was chosen (or what may be chosen) and the button that opens the picker. */
export const FilePicker: React.FC<{
  icon?: typeof FileText;
  file: File | null;
  hint: string;
  accept: string;
  buttonLabel: string;
  disabled: boolean;
  onChoose: (file: File) => void;
}> = ({ icon: Icon = FileText, file, hint, accept, buttonLabel, disabled, onChoose }) => {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <div className="flex min-h-[42px] flex-wrap items-center gap-3 rounded-lg border border-dashed border-gray-300 px-3 py-2">
      <Icon className="h-5 w-5 shrink-0 text-primary" aria-hidden="true" />
      <span className="min-w-0 flex-1 truncate text-sm text-gray-600" title={file?.name}>
        {file ? `${file.name} · ${fileSize(file.size)}` : hint}
      </span>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = '';
          if (chosen) onChoose(chosen);
        }}
      />
      <Button variant="outline-primary" size="sm" borderRadius="lg" disabled={disabled} onClick={() => inputRef.current?.click()}>
        {file ? 'Choose another' : buttonLabel}
      </Button>
    </div>
  );
};

/** Optional files that help the AI understand the checklist, such as a session plan or a list of skills. */
export const ContextFilesPicker: React.FC<{ files: File[]; disabled: boolean; onChange: (files: File[]) => void }> = ({ files, disabled, onChange }) => {
  const inputRef = useRef<HTMLInputElement>(null);

  const add = (chosen: File[]) => {
    const known = new Set(files.map(fileKey));
    const usable: File[] = [];
    chosen.forEach((file) => {
      if (!CONTEXT_EXTENSIONS.includes(extension(file.name))) toast.error(`${file.name} cannot be used as context: choose a PDF, Word (.docx), Excel (.xlsx) or text file.`);
      else if (file.size === 0) toast.error(`${file.name} is empty.`);
      else if (file.size > MAX_CONTEXT_BYTES) toast.error(`${file.name} is ${fileSize(file.size)}; a context file may be up to ${fileSize(MAX_CONTEXT_BYTES)}.`);
      else if (!known.has(fileKey(file))) {
        known.add(fileKey(file));
        usable.push(file);
      }
    });
    const room = MAX_CONTEXT_FILES - files.length;
    if (usable.length > room) toast.error(`Add at most ${MAX_CONTEXT_FILES} context files.`);
    if (usable.length > 0 && room > 0) onChange([...files, ...usable.slice(0, room)]);
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={CONTEXT_ACCEPT}
          className="hidden"
          onChange={(e) => {
            const chosen = Array.from(e.target.files ?? []);
            e.target.value = '';
            add(chosen);
          }}
        />
        <Button
          variant="outline-primary"
          size="sm"
          borderRadius="lg"
          icon={Paperclip}
          iconPosition="left"
          disabled={disabled || files.length >= MAX_CONTEXT_FILES}
          onClick={() => inputRef.current?.click()}
        >
          Add context files
        </Button>
        <span className="text-xs text-gray-500">Optional</span>
      </div>
      <p className="text-xs text-gray-500">
        Files that explain the checklist, such as the session plan or the list of skills. The AI uses them only to understand it;
        the items come from the checklist alone. Up to {MAX_CONTEXT_FILES} PDF, Word, Excel or text files, {fileSize(MAX_CONTEXT_BYTES)} each.
      </p>
      {files.length > 0 && (
        <ul className="flex flex-wrap gap-2">
          {files.map((file) => (
            <li key={fileKey(file)} className="flex max-w-full items-center gap-1 rounded-lg border border-gray-200 bg-gray-50 py-1 pl-2 pr-1 text-xs text-gray-700">
              <Paperclip className="h-3.5 w-3.5 shrink-0 text-primary" aria-hidden="true" />
              <span className="min-w-0 truncate" title={file.name}>
                {file.name}
              </span>
              <button
                type="button"
                title="Remove"
                aria-label={`Remove ${file.name}`}
                disabled={disabled}
                onClick={() => onChange(files.filter((other) => other !== file))}
                className="inline-flex shrink-0 items-center justify-center rounded-md p-0.5 text-gray-400 transition-colors hover:bg-red-50 hover:text-red-600 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};

/**
 * Where the video goes: drop it on the box or choose it. A native picker, never read into memory, so a long video is fine;
 * a chosen video plays in a small preview so the right one is sent.
 */
export const VideoDropZone: React.FC<{ file: File | null; hint: string; disabled: boolean; onChoose: (file: File) => void }> = ({
  file,
  hint,
  disabled,
  onChoose,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const drop = (event: React.DragEvent) => {
    event.preventDefault();
    setOver(false);
    if (disabled) return;
    const chosen = event.dataTransfer.files?.[0];
    if (chosen) onChoose(chosen);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={`rounded-xl border-2 border-dashed px-4 py-5 transition-colors ${
        over ? 'border-primary bg-primary/5' : 'border-gray-300 bg-white'
      } ${disabled ? 'opacity-60' : ''}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept={VIDEO_ACCEPT}
        className="hidden"
        onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = '';
          if (chosen) onChoose(chosen);
        }}
      />
      {file && preview ? (
        <div className="flex flex-wrap items-center gap-4">
          <video src={preview} controls muted playsInline preload="metadata" className="h-28 w-48 shrink-0 rounded-lg bg-black object-contain" />
          <div className="min-w-0 flex-1 space-y-1">
            <p className="flex items-center gap-2 truncate text-sm font-semibold text-gray-900" title={file.name}>
              <FileVideo className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
              {file.name}
            </p>
            <p className="text-xs text-gray-500">{fileSize(file.size)}</p>
          </div>
          <Button variant="outline-primary" size="sm" borderRadius="lg" disabled={disabled} onClick={() => inputRef.current?.click()}>
            Choose another
          </Button>
        </div>
      ) : (
        <div className="flex flex-col items-center gap-2 text-center">
          <UploadCloud className="h-8 w-8 text-primary" aria-hidden="true" />
          <p className="text-sm font-semibold text-gray-800">Drop the video here</p>
          <p className="text-xs text-gray-500">{hint}</p>
          <Button variant="outline-primary" size="sm" borderRadius="lg" disabled={disabled} onClick={() => inputRef.current?.click()}>
            Choose video
          </Button>
        </div>
      )}
    </div>
  );
};
