import React, { useId, useState } from 'react';
import { ChevronDown, MessageSquare } from 'lucide-react';
import type { Utterance } from '@/api';
import { Card, formatSeconds } from '../presentation';

/** Who said a line; no label when the AI could not tell. */
const SPEAKER: Record<string, string> = { learner: 'Learner', other: 'Someone else' };

interface TranscriptPanelProps {
  lines?: Utterance[] | null;
  /** Why there is no transcript, when the speech model could not run. */
  unavailable?: string | null;
  /** Plays the video from a time; leave it out when there is no video. */
  onSeek?: (seconds: number) => void;
}

/** What was said in the video, line by line, with the English meaning of other languages. */
const TranscriptPanel: React.FC<TranscriptPanelProps> = ({ lines, unavailable, onSeek }) => {
  const [open, setOpen] = useState(false);
  const listId = useId();
  if (!lines) {
    return unavailable ? (
      <Card>
        <p className="flex items-center gap-2 text-sm text-gray-500">
          <MessageSquare className="h-4 w-4 shrink-0" aria-hidden="true" />
          No transcript: {unavailable}
        </p>
      </Card>
    ) : null;
  }

  return (
    <Card>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        className="flex w-full items-center gap-2 text-left"
      >
        <MessageSquare className="h-4 w-4 shrink-0 text-gray-500" aria-hidden="true" />
        <span className="text-base font-bold text-gray-900">What was said</span>
        <span className="text-sm text-gray-500">{lines.length === 0 ? 'no speech heard' : `${lines.length} ${lines.length === 1 ? 'line' : 'lines'}`}</span>
        <ChevronDown className={`ml-auto h-4 w-4 shrink-0 text-gray-500 transition-transform ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
      </button>

      {open && lines.length > 0 && (
        <ul id={listId} className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
          {lines.map((line, i) => {
            const speaker = SPEAKER[line.speaker ?? ''];
            const english = line.english?.trim();
            return (
              <li key={`${line.startS}-${i}`} className="flex gap-2 text-sm">
                {onSeek ? (
                  <button
                    type="button"
                    title="Play from here"
                    onClick={() => onSeek(line.startS)}
                    className="mt-0.5 shrink-0 font-mono text-xs font-semibold text-primary hover:underline"
                  >
                    {formatSeconds(line.startS)}
                  </button>
                ) : (
                  <span className="mt-0.5 shrink-0 font-mono text-xs text-gray-500">{formatSeconds(line.startS)}</span>
                )}
                <div className="min-w-0">
                  <p className="text-gray-700">
                    {speaker && <span className="font-semibold">{speaker}: </span>}
                    {line.text}
                  </p>
                  {english && <p className="text-xs text-gray-500">In English: {english}</p>}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
};

export default TranscriptPanel;
