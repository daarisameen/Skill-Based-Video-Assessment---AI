import type { AnalysisResult, FeedbackLine, Finding, Rubric, RubricCriterion, ShownBy } from '@/api';

/** One checklist item of a run: the rubric's criterion joined with the AI's finding and feedback line for it. */
export interface ResultItem {
  /** The item's number in the checklist. */
  index: number;
  key: string;
  title: string;
  stepKey: string;
  critical: boolean;
  shownBy: ShownBy | null;
  criterion: RubricCriterion | null;
  /** Null when the AI did not check the item. */
  finding: Finding | null;
  feedback: FeedbackLine | null;
}

/**
 * The run's items in checklist order. Without the rubric, the findings' order, with titles from the feedback lines.
 * A finding for a key the rubric does not have (the rubric changed since) comes last.
 */
export function resultItems(rubric: Rubric | null | undefined, result: AnalysisResult): ResultItem[] {
  const findings = result.findings ?? [];
  const byKey = new Map(findings.map((f) => [f.criterionKey, f]));
  const lines = new Map((result.feedback ?? []).map((line) => [line.criterionKey, line]));
  const criteria = rubric?.criteria ?? [];

  const items: ResultItem[] = criteria.map((criterion, i) => {
    const finding = byKey.get(criterion.key) ?? null;
    return {
      index: i + 1,
      key: criterion.key,
      title: criterion.title,
      stepKey: criterion.stepKey,
      critical: !!criterion.critical,
      shownBy: criterion.shownBy ?? finding?.shownBy ?? null,
      criterion,
      finding,
      feedback: lines.get(criterion.key) ?? null,
    };
  });
  const known = new Set(criteria.map((c) => c.key));
  findings
    .filter((f) => !known.has(f.criterionKey))
    .forEach((finding) => {
      const line = lines.get(finding.criterionKey) ?? null;
      items.push({
        index: items.length + 1,
        key: finding.criterionKey,
        title: line?.title ?? finding.criterionKey,
        stepKey: '',
        critical: line?.critical ?? false,
        shownBy: finding.shownBy ?? null,
        criterion: null,
        finding,
        feedback: line,
      });
    });
  return items;
}

export interface ResultCounts {
  checked: number;
  performed: number;
  notPerformed: number;
  notAssessable: number;
  unsure: number;
  /** Critical items not performed. */
  criticalMissed: ResultItem[];
  notChecked: number;
}

export function countResult(items: ResultItem[]): ResultCounts {
  const checked = items.filter((i) => i.finding);
  const outcome = (value: string) => checked.filter((i) => i.finding?.outcome === value).length;
  return {
    checked: checked.length,
    performed: outcome('performed'),
    notPerformed: outcome('not_performed'),
    notAssessable: outcome('not_assessable'),
    unsure: checked.filter((i) => i.finding?.uncertain).length,
    criticalMissed: checked.filter((i) => i.critical && i.finding?.outcome === 'not_performed'),
    notChecked: items.length - checked.length,
  };
}

/** True when an item deserves a look: not performed or not assessable, the AI unsure, a human check advised, or out of order. */
export function needsAttention(item: ResultItem): boolean {
  const f = item.finding;
  if (!f) return false;
  return f.outcome !== 'performed' || f.uncertain || !!f.check?.needsFaculty || f.order?.status === 'out_of_order';
}

/** The AI's flags on a finding, in plain words; an unknown flag is shown as its key. */
const FLAG_LABEL: Record<string, string> = {
  no_evidence_interval: 'No moment in the video was given as evidence.',
  runs_disagree: "The AI's repeated looks at this step did not agree.",
  outside_step_window: 'The evidence lies outside the time the step was found.',
  speaker_unattributed: 'It could not be told who was speaking.',
  said_by_other_speaker: 'It was said by someone else.',
  seen_heard_conflict: 'What was seen and what was heard disagree.',
  explained_not_done: 'Explained, but not seen done.',
  explained_not_seen: 'Explained, but the action was not in view.',
  done_not_explained: 'Done, but not explained.',
  critical_not_performed: 'A critical item was not performed.',
};

export const flagText = (flag: string): string => FLAG_LABEL[flag] ?? flag.replace(/_/g, ' ');
