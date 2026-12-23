import React, { useState } from 'react';
import { Copy, Sparkles } from 'lucide-react';
import { Button, LoadingSpinner } from '@/shared/components/themeComponents';
import { toast } from '@/shared/utils/toastUtils';
import { api, errorText, type FeedbackDraft } from '@/api';
import { Card, Notice } from '../presentation';

interface FeedbackDraftCardProps {
  runId: string;
  /** Item titles by key, to name the item each tip is about. */
  titles: Map<string, string>;
}

/** The draft as plain text, for pasting elsewhere. */
function asText(draft: FeedbackDraft, titles: Map<string, string>): string {
  const tips = draft.items.map((tip) => `- ${titles.get(tip.criterionKey) ?? tip.criterionKey}: ${tip.text.trim()}`);
  return [draft.summary.trim(), ...(tips.length ? ['', ...tips] : [])].join('\n');
}

/**
 * "Draft feedback with AI": a short summary and a tip for each item missed or not checkable, critical first. The language
 * model writes it; without one the service writes it from the checklist's own feedback lines.
 */
const FeedbackDraftCard: React.FC<FeedbackDraftCardProps> = ({ runId, titles }) => {
  const [draft, setDraft] = useState<FeedbackDraft | null>(null);
  const [drafting, setDrafting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const write = async () => {
    setDrafting(true);
    setError(null);
    try {
      setDraft(await api.feedbackDraft(runId));
    } catch (e) {
      setError(errorText(e, 'The feedback could not be drafted.'));
    } finally {
      setDrafting(false);
    }
  };

  const copy = async () => {
    if (!draft) return;
    try {
      await navigator.clipboard.writeText(asText(draft, titles));
      toast.success('Feedback copied.');
    } catch {
      toast.error('The feedback could not be copied.');
    }
  };

  return (
    <Card
      title="Feedback"
      actions={
        <>
          {draft && (
            <Button variant="outline" size="sm" borderRadius="lg" icon={Copy} iconPosition="left" onClick={() => void copy()}>
              Copy
            </Button>
          )}
          <Button
            variant="outline-primary"
            size="sm"
            borderRadius="lg"
            icon={drafting ? <LoadingSpinner size="xs" /> : Sparkles}
            iconPosition="left"
            disabled={drafting}
            onClick={() => void write()}
          >
            {drafting ? 'Drafting feedback…' : draft ? 'Draft again' : 'Draft feedback with AI'}
          </Button>
        </>
      }
    >
      {error && <Notice tone="warn">{error}</Notice>}
      {!draft && !error && (
        <p className="text-sm text-gray-500">
          The AI writes what was missed or could not be seen and how to improve, from the results below. Read it against the
          video before you use it.
        </p>
      )}
      {draft && (
        <div className="space-y-3">
          {draft.summary.trim() && <p className="whitespace-pre-line text-sm text-gray-800">{draft.summary.trim()}</p>}
          {draft.items.length > 0 && (
            <ul className="space-y-2">
              {draft.items.map((tip) => (
                <li key={tip.criterionKey} className="rounded-lg bg-gray-50 px-3 py-2 text-sm">
                  <a href={`#item-${tip.criterionKey}`} className="font-semibold text-primary hover:underline">
                    {titles.get(tip.criterionKey) ?? tip.criterionKey}
                  </a>
                  <p className="mt-0.5 text-gray-700">{tip.text.trim()}</p>
                </li>
              ))}
            </ul>
          )}
          <p className="text-xs text-gray-500">
            {draft.generatedBy === 'rules'
              ? "Written from the checklist's own feedback lines: the language model was not available."
              : `Written by ${draft.model || 'the language model'}.`}
          </p>
        </div>
      )}
    </Card>
  );
};

export default FeedbackDraftCard;
