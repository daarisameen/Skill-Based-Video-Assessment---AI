import React, { useId, useState } from 'react';
import { ArrowDownUp, ChevronDown, Ear, Eye, Gauge, HelpCircle } from 'lucide-react';
import type { Evidence, Finding } from '@/api';
import { OutcomePill, Pill, ShownByHint, formatRange } from '../presentation';
import { type ResultItem, flagText } from './resultModel';

/** How a piece of evidence was found: seen in the video, heard in the transcript, or measured. */
const MODALITY: Record<string, { label: string; icon: typeof Eye }> = {
  seen: { label: 'Seen', icon: Eye },
  visual: { label: 'Seen', icon: Eye },
  heard: { label: 'Heard', icon: Ear },
  measured: { label: 'Measured', icon: Gauge },
};

const VIEW: Record<string, string> = {
  full: 'Fully visible',
  partial: 'Partly visible',
  none: 'Not visible',
};

/** A moment the AI cites; plays the video from it. Words heard are quoted, with their English meaning in the tooltip. */
export const EvidenceChip: React.FC<{ evidence: Evidence; onSeek?: (seconds: number) => void }> = ({ evidence, onSeek }) => {
  const kind = MODALITY[evidence.modality ?? ''];
  const Icon = kind?.icon;
  const heard = evidence.modality === 'heard' && evidence.note;
  const title = [evidence.note, evidence.english && `In English: ${evidence.english}`, onSeek && 'Play from here'].filter(Boolean).join(' · ');
  return (
    <button
      type="button"
      disabled={!onSeek}
      onClick={() => onSeek?.(evidence.startS)}
      title={title || undefined}
      className="inline-flex max-w-full items-center gap-1 rounded-full border border-primary/30 bg-primary/10 px-2 py-0.5 text-xs font-semibold text-primary hover:bg-primary/20 disabled:cursor-default"
    >
      {Icon && <Icon className="h-3 w-3 shrink-0" aria-hidden="true" />}
      <span className="shrink-0">
        {kind ? `${kind.label} ` : ''}
        {formatRange(evidence.startS, evidence.endS)}
      </span>
      {heard && <span className="truncate font-normal">“{evidence.note}”</span>}
    </button>
  );
};

/** One sentence as it is; several as a list. */
const Lines: React.FC<{ lines: string[] }> = ({ lines }) =>
  lines.length === 1 ? (
    <>{lines[0]}</>
  ) : (
    <ul className="list-disc space-y-0.5 pl-4">
      {lines.map((line, i) => (
        <li key={`${i}-${line}`}>{line}</li>
      ))}
    </ul>
  );

const Row: React.FC<{ label: string; children: React.ReactNode }> = ({ label, children }) => (
  <>
    <dt className="mt-2 text-gray-500 first:mt-0 sm:mt-0">{label}</dt>
    <dd className="min-w-0 text-gray-800">{children}</dd>
  </>
);

const yesNo = (yes: boolean, reasons: string[]) =>
  reasons.length === 0 ? (
    yes ? 'Yes.' : 'No.'
  ) : reasons.length === 1 ? (
    `${yes ? 'Yes' : 'No'}. ${reasons[0]}`
  ) : (
    <>
      {yes ? 'Yes.' : 'No.'}
      <Lines lines={reasons} />
    </>
  );

/**
 * The AI's evidence check for one item, as the questions to ask of any AI judgement: what was observed, when, whether
 * the action was fully visible, what contradicts it, whether the evidence is enough, and whether a person should look.
 * Closed when the evidence is enough and no human check is advised.
 */
const EvidenceCheck: React.FC<{ item: ResultItem; finding: Finding; onSeek?: (seconds: number) => void }> = ({ item, finding, onSeek }) => {
  const check = finding.check;
  const [open, setOpen] = useState(!!check && (!check.sufficient || check.needsFaculty));
  const bodyId = useId();
  if (!check) return null;

  const view = check.view ?? finding.view;
  const viewText = view && VIEW[view] ? VIEW[view] : item.shownBy === 'saying' ? 'Does not apply: it is said, not done' : 'Not known';
  const flags = finding.flags ?? [];
  return (
    <div className="mt-2 rounded-lg border border-gray-200 bg-white p-2.5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls={open ? bodyId : undefined}
        className="flex w-full flex-wrap items-center gap-2 text-left"
      >
        <span className="inline-flex items-center gap-1 text-sm font-semibold text-primary">
          <ChevronDown className={`h-4 w-4 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
          Evidence check
        </span>
        <Pill tone={check.sufficient ? 'green' : 'amber'}>{check.sufficient ? 'Evidence enough' : 'Evidence not enough'}</Pill>
        {check.needsFaculty && <Pill tone="amber">Check it yourself</Pill>}
      </button>

      {open && (
        <dl id={bodyId} className="mt-2.5 grid text-sm sm:grid-cols-[10rem_minmax(0,1fr)] sm:gap-x-3 sm:gap-y-1.5">
          <Row label="What was observed">{check.observed.trim() || 'Nothing noted.'}</Row>
          <Row label="When">
            {finding.evidence.length === 0 ? (
              'No time given.'
            ) : (
              <span className="flex flex-wrap gap-1.5">
                {finding.evidence.map((e, i) => (
                  <EvidenceChip key={`${e.startS}-${i}`} evidence={e} onSeek={onSeek} />
                ))}
              </span>
            )}
          </Row>
          <Row label="Checklist item">
            {item.index}. {item.title}
            {item.critical ? ' (critical)' : ''}
          </Row>
          <Row label="Fully visible?">{viewText}</Row>
          <Row label="Contradicting evidence">{check.contradictions.length > 0 ? <Lines lines={check.contradictions} /> : 'None found.'}</Row>
          <Row label="Evidence enough?">{check.sufficient ? 'Yes.' : yesNo(false, check.gaps)}</Row>
          <Row label="Needs a human check?">{check.needsFaculty ? yesNo(true, check.facultyReasons) : 'No.'}</Row>
          {flags.length > 0 && (
            <Row label="AI flags">
              <Lines lines={flags.map(flagText)} />
            </Row>
          )}
        </dl>
      )}
    </div>
  );
};

/** One checklist item of a run: the AI's outcome, its feedback line, why, the moments that show it, and the evidence check. */
const ItemCard: React.FC<{ item: ResultItem; onSeek?: (seconds: number) => void }> = ({ item, onSeek }) => {
  const { finding } = item;
  const flags = finding?.flags ?? [];
  const out = finding?.order?.status === 'out_of_order' ? finding.order : null;
  return (
    <li id={`item-${item.key}`} className="scroll-mt-20 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-bold text-gray-400">{item.index}.</span>
        <p className="min-w-0 flex-1 font-semibold text-gray-900">{item.title}</p>
        {item.critical && <Pill tone="red" title="A critical item: missing it matters most.">Critical</Pill>}
        <ShownByHint shownBy={item.shownBy} />
        <OutcomePill outcome={finding?.outcome} uncertain={finding?.uncertain} skillLab={finding ?? undefined} />
      </div>

      {item.feedback?.line && <p className="mt-1 text-sm text-gray-700">{item.feedback.line}</p>}

      {finding?.uncertain && (
        <p className="mt-1 flex items-start gap-1 text-xs text-amber-700">
          <HelpCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>
            <span className="font-semibold">The AI is unsure.</span>{' '}
            {flags.length > 0 ? flags.map(flagText).join(' ') : 'Watch the moment yourself before you rely on it.'}
          </span>
        </p>
      )}

      {out && (
        <p className="mt-1 flex items-start gap-1 text-xs text-amber-700">
          <ArrowDownUp className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>
            <span className="font-semibold">Done out of order.</span> {item.feedback?.order || out.note}
          </span>
        </p>
      )}

      {finding?.reason && (
        <p className="mt-1 text-xs text-gray-500">
          <span className="font-semibold">How the AI decided:</span> {finding.reason}
        </p>
      )}

      {finding && finding.evidence.length > 0 && (
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
          {finding.evidence.map((e, i) => (
            <EvidenceChip key={`${e.startS}-${i}`} evidence={e} onSeek={onSeek} />
          ))}
        </div>
      )}

      {finding && <EvidenceCheck item={item} finding={finding} onSeek={onSeek} />}
    </li>
  );
};

export default ItemCard;
