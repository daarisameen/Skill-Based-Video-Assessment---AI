import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronRight, ClipboardList, Plus } from 'lucide-react';
import { api, errorText, type Skill } from '@/api';
import { Card, EmptyState, ErrorBlock, LoadingBlock, PageHeader, Pill, formatDate } from '@/components/presentation';

const SkillsPage: React.FC = () => {
  const [skills, setSkills] = useState<Skill[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setSkills(await api.skills());
      setError(null);
    } catch (e) {
      setError(errorText(e, 'The skills could not be loaded.'));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <>
      <PageHeader
        title="Skills"
        subtitle="Each skill is a checklist the AI checks videos against: read from a file you uploaded, or a bundled template."
        actions={
          <Link
            to="/new"
            className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-3 py-1.5 text-sm font-semibold text-white hover:bg-primary-800"
          >
            <Plus className="h-4 w-4" aria-hidden="true" /> Check a video
          </Link>
        }
      />
      {error && <ErrorBlock message={error} onRetry={() => void load()} />}
      <Card>
        {!skills && !error ? (
          <LoadingBlock />
        ) : !skills || skills.length === 0 ? (
          <EmptyState>
            No skills yet. Upload a checklist on{' '}
            <Link to="/new" className="font-semibold text-primary hover:underline">
              Check a video
            </Link>
            , or use a template there.
          </EmptyState>
        ) : (
          <ul className="-mx-2 divide-y divide-gray-100">
            {skills.map((skill) => (
              <li key={skill.key}>
                <Link to={`/skills/${encodeURIComponent(skill.key)}`} className="flex flex-wrap items-center gap-3 px-2 py-3 hover:bg-gray-50 sm:rounded-lg">
                  <ClipboardList className="h-5 w-5 shrink-0 text-gray-400" aria-hidden="true" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-semibold text-gray-900">{skill.title}</p>
                    <p className="truncate text-xs text-gray-500">
                      {skill.itemCount} {skill.itemCount === 1 ? 'item' : 'items'}
                      {skill.sourceFileName ? ` · ${skill.sourceFileName}` : ''} · added {formatDate(skill.createdAt)}
                    </p>
                  </div>
                  <Pill tone={skill.source === 'template' ? 'primary' : 'gray'}>{skill.source === 'template' ? 'Template' : 'Checklist'}</Pill>
                  <ChevronRight className="h-4 w-4 shrink-0 text-gray-400" aria-hidden="true" />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
};

export default SkillsPage;
