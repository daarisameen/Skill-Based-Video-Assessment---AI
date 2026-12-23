import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ChevronRight, ClipboardList, FileVideo, ScanSearch } from 'lucide-react';
import { Button } from '@/shared/components/themeComponents';
import { api, errorText, type Run, type Skill } from '@/api';
import AiNotReadyBanner from '@/components/AiNotReadyBanner';
import { Card, EmptyState, ErrorBlock, LoadingBlock, Pill, RunStatusPill, formatAgo, formatDate, isActive } from '@/components/presentation';

const POLL_MS = 5_000;
const FIRST_RUNS = 8;

const RunRow: React.FC<{ run: Run }> = ({ run }) => (
  <li>
    <Link to={`/runs/${encodeURIComponent(run.id)}`} className="flex flex-wrap items-center gap-x-3 gap-y-1 px-2 py-3 hover:bg-gray-50 sm:rounded-lg">
      <FileVideo className="h-5 w-5 shrink-0 text-gray-400" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="truncate font-semibold text-gray-900">{run.skillTitle}</p>
        <p className="truncate text-xs text-gray-500" title={formatDate(run.createdAt, true)}>
          {run.videoFileName || 'Video'} · {formatAgo(run.createdAt)}
          {isActive(run.status) && run.stage ? ` · ${run.stage}` : ''}
        </p>
      </div>
      <RunStatusPill status={run.status} />
      <ChevronRight className="h-4 w-4 shrink-0 text-gray-400" aria-hidden="true" />
    </Link>
  </li>
);

const SkillRow: React.FC<{ skill: Skill }> = ({ skill }) => (
  <li>
    <Link to={`/skills/${encodeURIComponent(skill.key)}`} className="flex items-center gap-3 px-2 py-2.5 hover:bg-gray-50 sm:rounded-lg">
      <ClipboardList className="h-5 w-5 shrink-0 text-gray-400" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-semibold text-gray-900">{skill.title}</p>
        <p className="truncate text-xs text-gray-500">
          {skill.itemCount} {skill.itemCount === 1 ? 'item' : 'items'} · {skill.source === 'template' ? 'Template' : skill.sourceFileName || 'Checklist'}
        </p>
      </div>
      <ChevronRight className="h-4 w-4 shrink-0 text-gray-400" aria-hidden="true" />
    </Link>
  </li>
);

const HomePage: React.FC = () => {
  const navigate = useNavigate();
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [skills, setSkills] = useState<Skill[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);

  const load = useCallback(async () => {
    try {
      const [nextRuns, nextSkills] = await Promise.all([api.runs(), api.skills()]);
      setRuns(nextRuns);
      setSkills(nextSkills);
      setError(null);
    } catch (e) {
      setError(errorText(e, 'The checks could not be loaded.'));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Keep the list fresh while a video is being checked.
  const anyActive = !!runs?.some((r) => isActive(r.status));
  useEffect(() => {
    if (!anyActive) return undefined;
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [anyActive, load]);

  const shownRuns = runs && !showAll ? runs.slice(0, FIRST_RUNS) : runs;

  return (
    <>
      <AiNotReadyBanner />

      <section className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-gray-200 bg-white p-5 shadow-sm sm:p-6">
        <div className="min-w-0 max-w-2xl space-y-1.5">
          <h1 className="text-2xl font-extrabold tracking-tight text-gray-900">Check a skill video against its checklist</h1>
          <p className="text-sm text-gray-600">
            Upload the checklist and a video of the skill. The AI reads the checklist, watches the video and listens to what is
            said, then marks each item as performed, not performed or not assessable, with the moments in the video that show it.
          </p>
        </div>
        <Button variant="primary" size="md" borderRadius="lg" icon={ScanSearch} iconPosition="left" onClick={() => navigate('/new')}>
          Check a video
        </Button>
      </section>

      {error && <ErrorBlock message={error} onRetry={() => void load()} />}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <Card
          title="Recent checks"
          actions={runs && runs.length > 0 ? <Pill tone="gray">{`${runs.length} ${runs.length === 1 ? 'check' : 'checks'}`}</Pill> : undefined}
        >
          {!runs && !error ? (
            <LoadingBlock />
          ) : !runs || runs.length === 0 ? (
            <EmptyState>
              No videos checked yet.{' '}
              <Link to="/new" className="font-semibold text-primary hover:underline">
                Check your first video
              </Link>
            </EmptyState>
          ) : (
            <>
              <ul className="-mx-2 divide-y divide-gray-100">
                {shownRuns?.map((run) => <RunRow key={run.id} run={run} />)}
              </ul>
              {runs.length > FIRST_RUNS && (
                <button type="button" onClick={() => setShowAll((v) => !v)} className="mt-2 text-sm font-semibold text-primary hover:underline">
                  {showAll ? 'Show fewer' : `Show all ${runs.length}`}
                </button>
              )}
            </>
          )}
        </Card>

        <Card
          title="Skills"
          actions={
            <Link to="/skills" className="text-sm font-semibold text-primary hover:underline">
              All skills
            </Link>
          }
        >
          {!skills && !error ? (
            <LoadingBlock />
          ) : !skills || skills.length === 0 ? (
            <EmptyState>A checklist you upload, or a template you use, becomes a skill you can check again.</EmptyState>
          ) : (
            <ul className="-mx-2 divide-y divide-gray-100">
              {skills.slice(0, 8).map((skill) => (
                <SkillRow key={skill.key} skill={skill} />
              ))}
            </ul>
          )}
        </Card>
      </div>
    </>
  );
};

export default HomePage;
