import React, { useMemo, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import { Button, ToggleButtonGroup } from '@/shared/components/themeComponents';
import { downloadBlob } from '@/shared/utils/downloadUtils';
import { apiUrl } from '@/config';
import type { AnalysisResult, Run } from '@/api';
import { groupByStep } from '../ChecklistItems';
import { Card, Disclosure, EmptyState, Notice } from '../presentation';
import FeedbackDraftCard from './FeedbackDraftCard';
import ItemCard from './ItemCard';
import TranscriptPanel from './TranscriptPanel';
import { StepsPanel, VideoPanel } from './VideoPanel';
import { type ResultCounts, countResult, needsAttention, resultItems } from './resultModel';

const TONE_TEXT = {
  green: 'text-green-700',
  red: 'text-red-700',
  gray: 'text-gray-700',
  amber: 'text-amber-700',
} as const;

const Tile: React.FC<{ value: number; label: string; tone: keyof typeof TONE_TEXT; hint?: string }> = ({ value, label, tone, hint }) => (
  <div className="rounded-xl border border-gray-200 bg-white px-4 py-3 shadow-sm" title={hint}>
    <p className={`text-2xl font-extrabold leading-tight ${value === 0 ? 'text-gray-300' : TONE_TEXT[tone]}`}>{value}</p>
    <p className="text-xs font-medium text-gray-500">{label}</p>
  </div>
);

/** The counts at a glance: how many items were performed, not performed, not assessable, unsure, and critical misses. */
const SummaryTiles: React.FC<{ counts: ResultCounts }> = ({ counts }) => (
  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
    <Tile value={counts.performed} label="Performed" tone="green" />
    <Tile value={counts.notPerformed} label="Not performed" tone="red" />
    <Tile value={counts.notAssessable} label="Not assessable" tone="gray" hint="The AI could not see or hear enough to tell." />
    <Tile value={counts.unsure} label="AI unsure" tone="amber" hint="Items where the AI was not sure of its answer." />
    <Tile value={counts.criticalMissed.length} label="Critical items missed" tone="red" />
  </div>
);

function formatDuration(ms?: number | null): string | null {
  if (ms == null || !Number.isFinite(ms)) return null;
  const seconds = Math.round(ms / 1000);
  return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

/** Models, rubric version, timings and the raw result, for anyone who wants to look under the hood. */
const TechnicalDetails: React.FC<{ run: Run; result: AnalysisResult }> = ({ run, result }) => {
  const models = result.models;
  const processed = result.recording?.processed;
  const rows = [
    models?.vision && `Video model: ${models.vision}`,
    models?.speech && `Speech model: ${models.speech}`,
    models?.language && `Speech matching: ${models.language}`,
    result.rubric?.reference && `Rubric: ${result.rubric.reference}`,
    result.pipelineVersion && `Pipeline: ${result.pipelineVersion}`,
    processed?.width && processed.height && `Video: ${processed.width}×${processed.height}${processed.fps ? `, ${processed.fps} fps` : ''}${processed.hasAudio === false ? ', no sound' : ''}`,
    formatDuration(result.timings?.totalMs) && `Checked in ${formatDuration(result.timings?.totalMs)}`,
  ].filter((row): row is string => !!row);
  return (
    <Disclosure label="Technical details" openLabel="Hide technical details">
      <div className="space-y-2 text-xs text-gray-500">
        {rows.map((row) => (
          <p key={row}>{row}</p>
        ))}
        <Button
          variant="outline"
          size="xs"
          borderRadius="lg"
          icon={Download}
          iconPosition="left"
          onClick={() => downloadBlob(new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }), `result-${run.id}.json`)}
        >
          Download result.json
        </Button>
      </div>
    </Disclosure>
  );
};

/**
 * A completed run: the video beside the checklist items, each with the AI's outcome, its feedback line, how sure it is,
 * and the moments that show it (a moment plays the video from there), with the steps found, notes on the video's
 * quality, what was said, and a feedback draft.
 */
const RunResult: React.FC<{ run: Run; result: AnalysisResult }> = ({ run, result }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [view, setView] = useState<'all' | 'attention'>('all');
  const items = useMemo(() => resultItems(run.rubric, result), [run.rubric, result]);
  const counts = countResult(items);
  const titles = useMemo(() => new Map(items.map((i) => [i.key, i.title])), [items]);
  const attention = items.filter(needsAttention);
  const shown = view === 'all' ? items : attention;

  const src = run.videoUrl ? apiUrl(run.videoUrl) : null;
  const seek = src
    ? (seconds: number) => {
        const video = videoRef.current;
        if (!video) return;
        video.currentTime = Math.max(0, seconds - 1);
        void video.play().catch(() => undefined);
        video.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    : undefined;

  const failedChecks = result.quality?.checks.filter((c) => c.passed === false) ?? [];
  const models = result.models;
  const notes = [
    ...(result.warnings ?? []),
    models?.visionUnavailable && `The video was not analysed: ${models.visionUnavailable}`,
    models?.speechMatchingUnavailable && `What was said was not matched to the checklist: ${models.speechMatchingUnavailable}`,
  ].filter((note): note is string => !!note);
  const notChecked = items.filter((i) => !i.finding);

  return (
    <div className="space-y-5">
      <SummaryTiles counts={counts} />
      {counts.criticalMissed.length > 0 && (
        <Notice tone="warn">
          <span className="font-semibold">Critical {counts.criticalMissed.length === 1 ? 'item' : 'items'} not performed: </span>
          {counts.criticalMissed.map((item, i) => (
            <React.Fragment key={item.key}>
              {i > 0 && ', '}
              <a href={`#item-${item.key}`} className="underline underline-offset-2">
                {item.title}
              </a>
            </React.Fragment>
          ))}
        </Notice>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <div className="space-y-4 lg:sticky lg:top-20 lg:max-h-[calc(100vh-6rem)] lg:self-start lg:overflow-y-auto lg:pr-1">
          <Card>
            <VideoPanel src={src} videoRef={videoRef} durationS={result.recording?.processed?.durationS} />
          </Card>
          {failedChecks.length > 0 && <Notice tone="warn">Video quality: {failedChecks.map((c) => c.message ?? c.key).join(' ')}</Notice>}
          {notes.length > 0 && (
            <Notice tone="warn">
              <p className="font-semibold">AI notes</p>
              <ul className="list-disc pl-5">
                {notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </Notice>
          )}
          <StepsPanel steps={result.steps ?? []} rubricSteps={run.rubric?.steps ?? []} unavailable={models?.visionUnavailable} onSeek={seek} />
          <TechnicalDetails run={run} result={result} />
        </div>

        <div className="space-y-4">
          <FeedbackDraftCard runId={run.id} titles={titles} />
          <Card
            title="Checklist items"
            actions={
              <ToggleButtonGroup
                options={[
                  { value: 'all', label: `All (${items.length})` },
                  { value: 'attention', label: `Needs a look (${attention.length})` },
                ]}
                value={view}
                onChange={(value: 'all' | 'attention') => setView(value)}
                activeGradient="primary"
                className="w-64 shrink-0"
              />
            }
          >
            {shown.length === 0 ? (
              <EmptyState>{view === 'attention' ? 'Nothing needs a look: every item was performed and the AI was sure.' : 'The AI checked no items.'}</EmptyState>
            ) : (
              <div className="space-y-4">
                {groupByStep(shown, run.rubric?.steps ?? []).map((group, index) => (
                  <div key={`${group.stepKey}-${index}`}>
                    {group.title && <p className="text-xs font-semibold uppercase tracking-wide text-gray-500">{group.title}</p>}
                    <ul className="divide-y divide-gray-100">
                      {group.items.map((item) => (
                        <ItemCard key={item.key} item={item} onSeek={seek} />
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            )}
            {notChecked.length > 0 && view === 'all' && (
              <p className="mt-3 text-xs text-gray-500">
                {notChecked.length === 1 ? 'One item was' : `${notChecked.length} items were`} not checked by the AI: watch the video for{' '}
                {notChecked.length === 1 ? 'it' : 'them'} yourself.
              </p>
            )}
          </Card>
          <TranscriptPanel lines={result.transcript ? result.transcript.utterances : null} unavailable={models?.speechUnavailable} onSeek={seek} />
        </div>
      </div>
    </div>
  );
};

export default RunResult;
