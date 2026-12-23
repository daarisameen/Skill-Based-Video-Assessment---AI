import React, { useEffect, useState } from 'react';
import { ListOrdered, VideoOff } from 'lucide-react';
import { ToggleButtonGroup } from '@/shared/components/themeComponents';
import type { RubricStep, StepFinding } from '@/api';
import { formatRange, formatSeconds } from '../presentation';

const SPEEDS = ['1', '1.5', '2'];

/** The run's video, with a playback speed switch and the current time. */
export const VideoPanel: React.FC<{
  src: string | null;
  videoRef: React.RefObject<HTMLVideoElement>;
  durationS?: number | null;
}> = ({ src, videoRef, durationS }) => {
  const [speed, setSpeed] = useState('1');
  const [time, setTime] = useState(0);

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = Number(speed);
  }, [speed, videoRef]);

  if (!src) {
    return (
      <div className="flex aspect-video w-full flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-gray-300 text-center text-sm text-gray-500">
        <VideoOff className="h-8 w-8" aria-hidden="true" />
        The video is not available.
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <video
        ref={videoRef}
        src={src}
        controls
        playsInline
        preload="metadata"
        className="aspect-video w-full rounded-lg bg-black"
        onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          e.currentTarget.playbackRate = Number(speed);
        }}
      />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <ToggleButtonGroup
          options={SPEEDS.map((s) => ({ value: s, label: `${s}×` }))}
          value={speed}
          onChange={(value: string) => setSpeed(value)}
          activeGradient="primary"
          className="w-44 shrink-0"
        />
        <span className="font-mono text-sm text-gray-600">
          {formatSeconds(time)}
          {durationS ? ` / ${formatSeconds(durationS)}` : ''}
        </span>
      </div>
    </div>
  );
};

const STEP_STATUS: Record<string, string> = {
  absent: 'Not done',
  not_visible: 'Not in view',
};

/** When the AI found each step of the checklist in the video; a found step's time plays the video from there. */
export const StepsPanel: React.FC<{
  steps: StepFinding[];
  rubricSteps: RubricStep[];
  unavailable?: string | null;
  onSeek?: (seconds: number) => void;
}> = ({ steps, rubricSteps, unavailable, onSeek }) => {
  const titles = new Map(rubricSteps.map((s) => [s.key, s.title]));
  return (
    <div className="rounded-lg border border-gray-200 p-3">
      <p className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-gray-700">
        <ListOrdered className="h-4 w-4" aria-hidden="true" /> Steps found by the AI
      </p>
      {steps.length === 0 ? (
        <p className="text-xs text-gray-500">{unavailable || 'The video was not analysed step by step.'}</p>
      ) : (
        <ol className="space-y-1">
          {steps.map((step) => {
            const found = step.status === 'found' && step.startS != null;
            const title = titles.get(step.stepKey) ?? step.stepKey;
            return (
              <li key={step.stepKey} className="flex items-center justify-between gap-2 text-sm">
                <span className="min-w-0 flex-1 truncate text-gray-700" title={step.note ? `${title}: ${step.note}` : title}>
                  {title}
                </span>
                {found ? (
                  <button
                    type="button"
                    disabled={!onSeek}
                    onClick={() => onSeek?.(step.startS ?? 0)}
                    className="shrink-0 rounded-full border border-primary/30 bg-primary/10 px-2 py-0.5 font-mono text-xs font-semibold text-primary hover:bg-primary/20 disabled:cursor-default"
                  >
                    {formatRange(step.startS, step.endS)}
                  </button>
                ) : (
                  <span className="shrink-0 text-xs text-gray-500">{STEP_STATUS[step.status] ?? step.status}</span>
                )}
              </li>
            );
          })}
        </ol>
      )}
      <p className="mt-2 text-xs text-gray-500">Step times are a guide to find each step quickly.</p>
    </div>
  );
};
