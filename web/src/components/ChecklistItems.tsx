import React from 'react';
import { CheckCircle2, Ear, Eye, Gauge } from 'lucide-react';
import type { Rubric, RubricCriterion, RubricStep } from '@/api';
import { Disclosure, Pill, SHOWN_BY } from './presentation';

/** How the AI checks an item that does not say how it is shown: by watching, by listening, both, or by measuring. */
const HOW: Record<string, { label: string; icons: (typeof Eye)[] }> = {
  seen: { label: 'Seen in the video', icons: [Eye] },
  heard: { label: 'Heard in what is said', icons: [Ear] },
  both: { label: 'Seen and heard', icons: [Eye, Ear] },
  measured: { label: 'Measured', icons: [Gauge] },
};

/** The icons and words for how an item is shown (skill-lab checklists) or checked (other rubrics). */
export function howShown(criterion: Pick<RubricCriterion, 'shownBy' | 'evidence'>): { label: string; icons: (typeof Eye)[] } {
  const shown = criterion.shownBy ? SHOWN_BY[criterion.shownBy] : undefined;
  if (shown) return { label: `${shown.label}: ${shown.hint}`, icons: shown.icons };
  return HOW[criterion.evidence] ?? { label: criterion.evidence, icons: [Eye] };
}

/** Consecutive items of the same step, with the step's title. */
export function groupByStep<T extends { stepKey: string }>(items: T[], steps: RubricStep[]): { stepKey: string; title: string; items: T[] }[] {
  const titles = new Map(steps.map((s) => [s.key, s.title]));
  return items.reduce<{ stepKey: string; title: string; items: T[] }[]>((groups, item) => {
    const last = groups[groups.length - 1];
    if (last && last.stepKey === item.stepKey) last.items.push(item);
    else groups.push({ stepKey: item.stepKey, title: titles.get(item.stepKey) ?? '', items: [item] });
    return groups;
  }, []);
}

/** "12 items to check: 6 to do, 3 to say, 3 to explain". */
export function checklistSummary(rubric: Rubric): string {
  const items = rubric.criteria;
  const count = (kind: string) => items.filter((i) => i.evidence === kind).length;
  const shown = (way: string) => items.filter((i) => i.shownBy === way).length;
  const parts = items.some((i) => i.shownBy)
    ? [
        shown('doing') && `${shown('doing')} to do`,
        shown('saying') && `${shown('saying')} to say`,
        shown('explaining') && `${shown('explaining')} to explain`,
        shown('doing_and_explaining') && `${shown('doing_and_explaining')} to do and explain`,
      ].filter(Boolean)
    : [
        count('seen') && `${count('seen')} seen`,
        count('heard') && `${count('heard')} heard`,
        count('both') && `${count('both')} seen and heard`,
        count('measured') && `${count('measured')} measured`,
      ].filter(Boolean);
  return `${items.length} ${items.length === 1 ? 'item' : 'items'} to check${parts.length ? `: ${parts.join(', ')}` : ''}`;
}

/**
 * The checklist items grouped by step, each with how it is shown and whether it is critical. `detailed` adds what the AI
 * looks and listens for, and the items that must come first.
 */
export const ChecklistItems: React.FC<{ rubric: Rubric; detailed?: boolean }> = ({ rubric, detailed = false }) => {
  const titles = new Map(rubric.criteria.map((c) => [c.key, c.title]));
  let n = 0;
  return (
    <div className="space-y-4">
      {groupByStep(rubric.criteria, rubric.steps).map((group, index) => (
        <div key={`${group.stepKey}-${index}`}>
          {group.title && <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-gray-500">{group.title}</p>}
          <ul className={detailed ? 'divide-y divide-gray-100 rounded-lg border border-gray-200' : 'space-y-1'}>
            {group.items.map((item) => {
              n += 1;
              const how = howShown(item);
              const shown = item.shownBy ? SHOWN_BY[item.shownBy] : undefined;
              const after = (item.after ?? []).map((key) => titles.get(key) ?? key);
              return (
                <li key={item.key} className={`flex items-start gap-2 text-sm text-gray-800 ${detailed ? 'px-3 py-2.5' : ''}`}>
                  {detailed && <span className="mt-0.5 w-5 shrink-0 text-right text-xs font-bold text-gray-400">{n}.</span>}
                  <span className="mt-0.5 flex shrink-0 gap-0.5 text-primary" title={how.label}>
                    {how.icons.map((Icon, i) => (
                      <Icon key={i} className="h-4 w-4" aria-hidden="true" />
                    ))}
                    <span className="sr-only">{how.label}</span>
                  </span>
                  <div className="min-w-0 flex-1">
                    <p className={detailed ? 'font-semibold text-gray-900' : ''}>{item.title}</p>
                    {detailed && (
                      <div className="mt-0.5 space-y-0.5 text-xs text-gray-500">
                        {shown && (
                          <p>
                            <span className="font-semibold text-gray-600">{shown.label}.</span> {shown.hint}
                          </p>
                        )}
                        {item.visual?.performedWhen && <p>Look for: {item.visual.performedWhen}</p>}
                        {item.spoken?.description && <p>Listen for: {item.spoken.description}</p>}
                        {after.length > 0 && <p>Comes after: {after.join(', ')}</p>}
                      </div>
                    )}
                  </div>
                  {item.critical && <Pill tone="red" title="A critical item: missing it matters most.">Critical</Pill>}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
};

/** The checklist a video will be checked against: its title, what the AI will look and listen for, and any notes. */
export const ChecklistDetails: React.FC<{ rubric: Rubric; warnings?: string[] }> = ({ rubric, warnings = [] }) => (
  <div>
    <p className="flex flex-wrap items-center gap-2 text-sm font-semibold text-gray-900">
      <CheckCircle2 className="h-4 w-4 text-green-600" aria-hidden="true" />
      {rubric.title}
      <span className="font-normal text-gray-500">· {checklistSummary(rubric)}</span>
    </p>
    {warnings.map((note) => (
      <p key={note} className="mt-1 text-xs text-amber-700">
        {note}
      </p>
    ))}
    {rubric.criteria.some((i) => i.shownBy) && (
      <p className="mt-1 text-xs text-gray-500">
        Perform it on the mannequin as in the skill lab. Explain aloud what a mannequin cannot show, such as numbing cream or
        letting a parent hold the child: explaining counts for those items, but explaining an action never counts as doing it.
      </p>
    )}
    <Disclosure className="mt-2" label="Show the items" openLabel="Hide the items">
      <ChecklistItems rubric={rubric} />
    </Disclosure>
  </div>
);
