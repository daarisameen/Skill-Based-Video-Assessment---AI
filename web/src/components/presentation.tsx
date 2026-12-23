import React, { useState } from 'react';
import { AlertTriangle, ChevronDown, Hand, Lightbulb, MessageSquare } from 'lucide-react';
import { Badge, LoadingSpinner } from '@/shared/components/themeComponents';
import type { Outcome, RunStatus, ShownBy } from '@/api';

export type Tone = 'gray' | 'blue' | 'amber' | 'green' | 'red' | 'primary';

const BADGE_COLOR: Record<Tone, 'gray' | 'info' | 'warning' | 'success' | 'error' | 'primary'> = {
  gray: 'gray',
  blue: 'info',
  amber: 'warning',
  green: 'success',
  red: 'error',
  primary: 'primary',
};

/** The shared Badge's filled primary style is a strong fill; tint it instead. */
const PRIMARY_TINT = '!bg-primary-10 !text-primary';

/** Text-only status chip on the shared Badge. */
export const Pill: React.FC<{ tone?: Tone; children: string; title?: string }> = ({ tone = 'gray', children, title }) => (
  <span title={title} className="inline-flex shrink-0">
    <Badge
      color={BADGE_COLOR[tone]}
      size="sm"
      variant="filled"
      className={`whitespace-nowrap font-semibold ${tone === 'primary' ? PRIMARY_TINT : ''}`}
    >
      {children}
    </Badge>
  </span>
);

const RUN_STATUS: Record<RunStatus, { label: string; tone: Tone }> = {
  queued: { label: 'Waiting to start', tone: 'gray' },
  processing: { label: 'Checking video', tone: 'blue' },
  completed: { label: 'Completed', tone: 'green' },
  quality_failed: { label: 'Record again', tone: 'red' },
  failed: { label: 'Needs a retry', tone: 'red' },
  cancelled: { label: 'Cancelled', tone: 'gray' },
};

/** True while the service is still working on a run. */
export const isActive = (status: RunStatus): boolean => status === 'queued' || status === 'processing';

export const RunStatusPill: React.FC<{ status: RunStatus }> = ({ status }) => {
  const entry = RUN_STATUS[status] ?? { label: status, tone: 'gray' as Tone };
  return (
    <span className="inline-flex items-center gap-1.5">
      {isActive(status) && <LoadingSpinner size="xs" />}
      <Pill tone={entry.tone}>{entry.label}</Pill>
    </span>
  );
};

export const OUTCOME_LABEL: Record<Outcome, string> = {
  performed: 'Performed',
  not_performed: 'Not performed',
  not_assessable: 'Not assessable',
};

const OUTCOME_TONE: Record<Outcome, Tone> = {
  performed: 'green',
  not_performed: 'red',
  not_assessable: 'gray',
};

/** How an item of a skill-lab checklist is shown, where a mannequin stands in for the patient. */
export const SHOWN_BY: Record<ShownBy, { label: string; hint: string; icons: (typeof Hand)[] }> = {
  doing: { label: 'Do it', hint: 'Done on the mannequin and seen in the video. Explaining it does not count as doing it.', icons: [Hand] },
  saying: { label: 'Say it', hint: 'Said aloud, to the patient, the parent or the examiner.', icons: [MessageSquare] },
  explaining: { label: 'Explain it', hint: 'A mannequin cannot show this, so explaining what you would do counts.', icons: [Lightbulb] },
  doing_and_explaining: {
    label: 'Do and explain',
    hint: 'Done on the mannequin, with the part a mannequin cannot show explained.',
    icons: [Hand, Lightbulb],
  },
};

/** What the AI found for an item of a skill-lab checklist: how it is shown, and whether it was seen done and heard explained. */
export interface SkillLabFinding {
  shownBy?: ShownBy | null;
  done?: boolean | null;
  explained?: boolean | null;
}

/**
 * The label and colour of an AI outcome for an item of a skill-lab checklist, which say what was shown, since explaining
 * is knowledge and doing is skill: green when done, blue when credited for an explanation, amber when half shown, red
 * when not shown. Null when the plain outcome says it all (or the item is not from such a checklist).
 */
export function skillLabOutcome(outcome: Outcome, { shownBy, done, explained }: SkillLabFinding): { label: string; tone: Tone } | null {
  if (!shownBy) return null;
  if (outcome === 'not_assessable') return explained && shownBy !== 'saying' ? { label: 'Explained, not seen done', tone: 'gray' } : null;
  const performed = outcome === 'performed';
  switch (shownBy) {
    case 'saying':
      return performed ? { label: 'Said', tone: 'green' } : { label: 'Not said', tone: 'red' };
    case 'explaining':
      if (!performed) return { label: 'Not explained', tone: 'red' };
      return done ? { label: explained ? 'Done and explained' : 'Done', tone: 'green' } : { label: 'Explained', tone: 'blue' };
    case 'doing':
      if (performed) return { label: explained ? 'Done and explained' : 'Done', tone: 'green' };
      return explained ? { label: 'Explained, not done', tone: 'amber' } : { label: 'Not done', tone: 'red' };
    case 'doing_and_explaining':
      if (performed) return { label: 'Done and explained', tone: 'green' };
      if (done && explained === false) return { label: 'Done, not explained', tone: 'amber' };
      if (explained && done === false) return { label: 'Explained, not done', tone: 'amber' };
      if (done === false) return { label: explained === false ? 'Not done or explained' : 'Not done', tone: 'red' };
      return explained === false ? { label: 'Not explained', tone: 'red' } : null;
    default:
      return null;
  }
}

export const OutcomePill: React.FC<{ outcome?: Outcome | null; uncertain?: boolean; skillLab?: SkillLabFinding }> = ({
  outcome,
  uncertain,
  skillLab,
}) => {
  if (!outcome) return <Pill>Not checked</Pill>;
  const shown = skillLab ? skillLabOutcome(outcome, skillLab) : null;
  const label = shown?.label ?? OUTCOME_LABEL[outcome];
  const hint = shown && skillLab?.shownBy ? SHOWN_BY[skillLab.shownBy]?.hint : undefined;
  const title = [uncertain ? 'The AI was not sure; treat this with care.' : null, hint].filter(Boolean).join(' ') || undefined;
  return (
    <Pill tone={shown?.tone ?? OUTCOME_TONE[outcome]} title={title}>
      {uncertain ? `${label} (unsure)` : label}
    </Pill>
  );
};

/** How the item is shown in a skill lab (do it, say it, explain it, or do and explain it), for checklists read that way. */
export const ShownByHint: React.FC<{ shownBy?: ShownBy | null }> = ({ shownBy }) => {
  const shown = shownBy ? SHOWN_BY[shownBy] : undefined;
  if (!shown) return null;
  return (
    <span className="inline-flex items-center gap-1 text-xs text-gray-500" title={shown.hint}>
      {shown.icons.map((Icon, i) => (
        <Icon key={i} className="h-3.5 w-3.5" aria-hidden="true" />
      ))}
      {shown.label}
    </span>
  );
};

/** 75.4 → "1:15". */
export function formatSeconds(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '–';
  const total = Math.max(0, Math.floor(value));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const mm = hours > 0 ? String(minutes).padStart(2, '0') : String(minutes);
  return `${hours > 0 ? `${hours}:` : ''}${mm}:${String(seconds).padStart(2, '0')}`;
}

export function formatRange(start?: number | null, end?: number | null): string {
  return `${formatSeconds(start)}–${formatSeconds(end)}`;
}

/** Reads an API time; one without a zone ("2026-12-18T04:30:00") is UTC. */
export function parseApiDate(value: string): Date {
  const zoned = /([zZ]|[+-]\d{2}:?\d{2})$/.test(value) || !value.includes('T');
  return new Date(zoned ? value : `${value}Z`);
}

export function formatDate(value?: string | null, withTime = false): string {
  if (!value) return '–';
  const date = parseApiDate(value);
  if (Number.isNaN(date.getTime())) return '–';
  return date.toLocaleString(
    undefined,
    withTime ? { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' } : { day: 'numeric', month: 'short', year: 'numeric' },
  );
}

/** "3 min ago", or the date for anything older than a week. */
export function formatAgo(value?: string | null): string {
  if (!value) return '–';
  const date = parseApiDate(value);
  const seconds = (Date.now() - date.getTime()) / 1000;
  if (Number.isNaN(seconds)) return '–';
  if (seconds < 45) return 'just now';
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  if (seconds < 7 * 86400) return `${Math.round(seconds / 86400)} d ago`;
  return formatDate(value);
}

/** 1536 → "2 KB", 3_500_000 → "3 MB". */
export const fileSize = (bytes: number): string =>
  bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${Math.round(bytes / (1024 * 1024))} MB`;

export const Card: React.FC<{ title?: React.ReactNode; actions?: React.ReactNode; children: React.ReactNode; className?: string }> = ({
  title,
  actions,
  children,
  className = '',
}) => (
  <section className={`rounded-2xl border border-gray-200 bg-white p-4 shadow-sm sm:p-5 ${className}`}>
    {(title || actions) && (
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        {title && <h2 className="text-base font-bold text-gray-900">{title}</h2>}
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
    )}
    {children}
  </section>
);

export const EmptyState: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="rounded-xl border border-dashed border-gray-300 px-4 py-6 text-center text-sm text-gray-500">{children}</div>
);

export const LoadingBlock: React.FC<{ label?: string }> = ({ label = 'Loading…' }) => (
  <div className="flex items-center justify-center gap-2 py-10 text-sm text-gray-500" aria-busy="true">
    <LoadingSpinner size="sm" />
    {label}
  </div>
);

export const ErrorBlock: React.FC<{ message: string; onRetry?: () => void }> = ({ message, onRetry }) => (
  <div role="alert" className="flex flex-wrap items-center gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
    <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
    <span className="flex-1">{message}</span>
    {onRetry && (
      <button type="button" onClick={onRetry} className="font-semibold underline underline-offset-2">
        Try again
      </button>
    )}
  </div>
);

export const Notice: React.FC<{ tone?: 'info' | 'warn'; children: React.ReactNode; className?: string }> = ({ tone = 'info', children, className = '' }) => (
  <div
    className={`rounded-xl border px-4 py-3 text-sm ${
      tone === 'warn' ? 'border-amber-200 bg-amber-50 text-amber-900' : 'border-primary/20 bg-primary/10 text-gray-800'
    } ${className}`}
  >
    {children}
  </div>
);

/** A toggle that keeps rarely needed detail out of the way until asked for. */
export const Disclosure: React.FC<{
  label: string;
  openLabel?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
  className?: string;
}> = ({ label, openLabel, defaultOpen = false, children, className = '' }) => {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={className}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="inline-flex items-center gap-1 text-sm font-semibold text-primary underline-offset-2 hover:underline"
      >
        <ChevronDown className={`h-4 w-4 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
        {open ? openLabel ?? label : label}
      </button>
      {open && <div className="mt-3">{children}</div>}
    </div>
  );
};

/** A numbered step heading for short guided flows. */
export const StepHeading: React.FC<{ n: number; children: React.ReactNode }> = ({ n, children }) => (
  <h3 className="flex items-center gap-2 text-sm font-bold text-gray-900">
    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary text-xs text-white">{n}</span>
    {children}
  </h3>
);

/** The page title row, with optional actions on the right. */
export const PageHeader: React.FC<{ title: React.ReactNode; subtitle?: React.ReactNode; actions?: React.ReactNode }> = ({ title, subtitle, actions }) => (
  <header className="flex flex-wrap items-start justify-between gap-3">
    <div className="min-w-0 space-y-1">
      <h1 className="text-2xl font-extrabold tracking-tight text-gray-900">{title}</h1>
      {subtitle && <div className="text-sm text-gray-500">{subtitle}</div>}
    </div>
    {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
  </header>
);
