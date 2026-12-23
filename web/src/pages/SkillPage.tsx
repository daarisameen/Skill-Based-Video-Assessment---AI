import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, ScanSearch, Trash2 } from 'lucide-react';
import { Button } from '@/shared/components/themeComponents';
import ConfirmationModal from '@/shared/components/modals/ConfirmationModal';
import { toast } from '@/shared/utils/toastUtils';
import { ApiError, api, errorText, type Skill } from '@/api';
import { ChecklistItems, checklistSummary } from '@/components/ChecklistItems';
import { Card, Disclosure, ErrorBlock, LoadingBlock, Notice, PageHeader, Pill, formatDate } from '@/components/presentation';

const SkillPage: React.FC = () => {
  const { skillKey = '' } = useParams<{ skillKey: string }>();
  const navigate = useNavigate();
  const [skill, setSkill] = useState<Skill | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const load = useCallback(async () => {
    try {
      setSkill(await api.skill(skillKey));
      setError(null);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) setMissing(true);
      setError(errorText(e, 'This skill could not be loaded.'));
    }
  }, [skillKey]);

  useEffect(() => {
    setSkill(null);
    setMissing(false);
    void load();
  }, [load]);

  const remove = async () => {
    setDeleting(true);
    try {
      await api.deleteSkill(skillKey);
      toast.success('Skill deleted.');
      navigate('/skills');
    } catch (e) {
      toast.error(errorText(e, 'The skill could not be deleted.'));
      setDeleting(false);
      setConfirmDelete(false);
    }
  };

  const back = (
    <Link to="/skills" className="inline-flex items-center gap-1 text-sm font-semibold text-primary hover:underline">
      <ArrowLeft className="h-4 w-4" aria-hidden="true" /> Skills
    </Link>
  );

  if (missing) {
    return (
      <>
        {back}
        <Notice tone="warn">This skill does not exist. It may have been deleted.</Notice>
      </>
    );
  }
  if (error && !skill) return <ErrorBlock message={error} onRetry={() => void load()} />;
  if (!skill) return <LoadingBlock />;

  const rubric = skill.rubric;
  const instructions = rubric?.capture?.instructions ?? [];
  return (
    <>
      {back}
      <PageHeader
        title={skill.title}
        subtitle={
          <span className="flex flex-wrap items-center gap-2">
            <Pill tone={skill.source === 'template' ? 'primary' : 'gray'}>{skill.source === 'template' ? 'Template' : 'Checklist'}</Pill>
            {skill.sourceFileName && <span>From {skill.sourceFileName}</span>}
            <span>· added {formatDate(skill.createdAt)}</span>
          </span>
        }
        actions={
          <>
            <Button
              variant="primary"
              size="sm"
              borderRadius="lg"
              icon={ScanSearch}
              iconPosition="left"
              onClick={() => navigate(`/new?skill=${encodeURIComponent(skill.key)}`)}
            >
              Check a video
            </Button>
            <Button variant="outline-danger" size="sm" borderRadius="lg" icon={Trash2} iconPosition="left" onClick={() => setConfirmDelete(true)}>
              Delete
            </Button>
          </>
        }
      />

      {(skill.warnings ?? []).length > 0 && (
        <Notice tone="warn">
          <ul className="list-disc pl-5">
            {skill.warnings?.map((note) => <li key={note}>{note}</li>)}
          </ul>
        </Notice>
      )}

      {!rubric ? (
        <Notice tone="warn">This skill has no checklist items to show.</Notice>
      ) : (
        <>
          <Card title="Checklist items" actions={<span className="text-sm text-gray-500">{checklistSummary(rubric)}</span>}>
            {rubric.scenario && <p className="mb-3 text-sm text-gray-700">Scenario: {rubric.scenario}</p>}
            <ChecklistItems rubric={rubric} detailed />
          </Card>
          {(instructions.length > 0 || rubric.notes) && (
            <Card>
              {instructions.length > 0 && (
                <Disclosure label="Camera setup tips" openLabel="Hide setup tips" defaultOpen>
                  <ol className="list-decimal space-y-1 pl-5 text-sm text-gray-700">
                    {instructions.map((line) => (
                      <li key={line}>{line}</li>
                    ))}
                  </ol>
                </Disclosure>
              )}
              {rubric.notes && <p className={`text-xs text-gray-500 ${instructions.length > 0 ? 'mt-3' : ''}`}>Notes: {rubric.notes}</p>}
            </Card>
          )}
        </>
      )}

      <ConfirmationModal
        isOpen={confirmDelete}
        onClose={() => setConfirmDelete(false)}
        onConfirm={() => void remove()}
        title="Delete this skill?"
        message={
          skill.source === 'template'
            ? 'It is removed from your skills. You can add the template again when you check a video.'
            : 'Its checklist is removed from this computer. To use it again, upload the checklist again.'
        }
        confirmText="Delete"
        cancelText="Keep it"
        type="danger"
        loading={deleting}
        loadingText="Deleting…"
      />
    </>
  );
};

export default SkillPage;
