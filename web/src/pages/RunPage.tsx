import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, RefreshCw, ScanSearch, Trash2, XCircle } from 'lucide-react';
import { Button } from '@/shared/components/themeComponents';
import ConfirmationModal from '@/shared/components/modals/ConfirmationModal';
import { toast } from '@/shared/utils/toastUtils';
import { ApiError, api, errorText, type Run } from '@/api';
import { Card, ErrorBlock, LoadingBlock, Notice, PageHeader, RunStatusPill, formatDate, isActive } from '@/components/presentation';
import RunResult from '@/components/run/RunResult';

const POLL_MS = 3_000;

/** What went wrong, in words for the person who uploaded the video, and what to do next. */
function errorNotice(run: Run): string {
  const error = run.error;
  if (error?.code === 'model_unavailable') {
    return `${error.message || 'No AI model was available.'} Check GOOGLE_API_KEY in the .env file in the project folder, then press Retry.`;
  }
  if (error?.code === 'interrupted') {
    return error.message || 'The service stopped while this video was being checked. Check it again.';
  }
  return error?.message || 'The video could not be checked.';
}

const RunPage: React.FC = () => {
  const { runId = '' } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const [run, setRun] = useState<Run | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [acting, setActing] = useState(false);
  const [confirm, setConfirm] = useState<'delete' | 'cancel' | null>(null);
  const runIdRef = useRef(runId);
  runIdRef.current = runId;

  const load = useCallback(async () => {
    try {
      const next = await api.run(runId);
      if (runIdRef.current !== runId) return;
      setRun(next);
      setError(null);
    } catch (e) {
      if (runIdRef.current !== runId) return;
      if (e instanceof ApiError && e.status === 404) setMissing(true);
      setError(errorText(e, 'This check could not be loaded.'));
    }
  }, [runId]);

  useEffect(() => {
    setRun(null);
    setMissing(false);
    setError(null);
    void load();
  }, [load]);

  const active = !!run && isActive(run.status);
  useEffect(() => {
    if (!active) return undefined;
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [active, load]);

  if (missing) {
    return (
      <Card>
        <div className="space-y-3 text-sm text-gray-700">
          <p className="font-semibold">This check does not exist. It may have been deleted.</p>
          <Link to="/" className="font-semibold text-primary hover:underline">
            Back to all checks
          </Link>
        </div>
      </Card>
    );
  }
  if (error && !run) return <ErrorBlock message={error} onRetry={() => void load()} />;
  if (!run) return <LoadingBlock />;

  const act = async (action: () => Promise<Run | void>, done: string, failed: string) => {
    setActing(true);
    try {
      const next = await action();
      if (next) setRun(next);
      toast.success(done);
    } catch (e) {
      toast.error(errorText(e, failed));
    } finally {
      setActing(false);
      setConfirm(null);
    }
  };

  const retry = () => void act(() => api.retryRun(run.id), 'Checking the video again.', 'The video could not be checked again.');
  const cancel = () => void act(() => api.cancelRun(run.id), 'Check cancelled.', 'The check could not be cancelled.');
  const remove = async () => {
    setActing(true);
    try {
      await api.deleteRun(run.id);
      toast.success('Check deleted.');
      navigate('/');
    } catch (e) {
      toast.error(errorText(e, 'The check could not be deleted.'));
      setActing(false);
      setConfirm(null);
    }
  };

  const result = run.result ?? null;
  const failedChecks = result?.quality?.checks.filter((c) => c.passed === false) ?? [];
  const mayRetry = run.status === 'failed' || run.status === 'quality_failed';

  return (
    <>
      <Link to="/" className="inline-flex items-center gap-1 text-sm font-semibold text-primary hover:underline">
        <ArrowLeft className="h-4 w-4" aria-hidden="true" /> All checks
      </Link>

      <PageHeader
        title={
          <span className="flex flex-wrap items-center gap-3">
            {run.skillTitle}
            <RunStatusPill status={run.status} />
          </span>
        }
        subtitle={
          <>
            {run.videoFileName || 'Video'} · {formatDate(run.createdAt, true)} ·{' '}
            <Link to={`/skills/${encodeURIComponent(run.skillKey)}`} className="text-primary hover:underline">
              Checklist
            </Link>
          </>
        }
        actions={
          <>
            {mayRetry && (
              <Button variant="outline-primary" size="sm" borderRadius="lg" icon={RefreshCw} iconPosition="left" disabled={acting} onClick={retry}>
                Check again
              </Button>
            )}
            {active && (
              <Button variant="outline" size="sm" borderRadius="lg" icon={XCircle} iconPosition="left" disabled={acting} onClick={() => setConfirm('cancel')}>
                Stop
              </Button>
            )}
            <Button variant="outline-danger" size="sm" borderRadius="lg" icon={Trash2} iconPosition="left" disabled={acting} onClick={() => setConfirm('delete')}>
              Delete
            </Button>
          </>
        }
      />

      {active && (
        <Card>
          <div className="flex items-start gap-3 text-sm text-gray-700" aria-live="polite">
            <div className="mt-0.5 h-5 w-5 shrink-0 animate-spin rounded-full border-2 border-primary border-t-transparent" aria-hidden="true" />
            <div className="space-y-1">
              <p className="font-semibold text-gray-900">
                {run.status === 'queued' ? 'Waiting to start…' : run.stage ? `${run.stage}…` : 'Checking the video…'}
              </p>
              <p>
                The AI watches the video and listens to what is said, then checks every item. This usually takes a few minutes. You
                can leave this page; the result will be waiting here.
              </p>
            </div>
          </div>
        </Card>
      )}

      {run.status === 'quality_failed' && (
        <Card title="Please record again">
          {failedChecks.length > 0 ? (
            <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700">
              {failedChecks.map((c) => (
                <li key={c.key}>{c.message ?? c.key}</li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-gray-700">{run.error?.message || result?.quality?.message || 'The video is not good enough to check.'}</p>
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            <Button
              variant="primary"
              size="sm"
              borderRadius="lg"
              icon={ScanSearch}
              iconPosition="left"
              onClick={() => navigate(`/new?skill=${encodeURIComponent(run.skillKey)}`)}
            >
              Check a new video
            </Button>
          </div>
        </Card>
      )}

      {run.status === 'failed' && <Notice tone="warn">{errorNotice(run)}</Notice>}

      {run.status === 'cancelled' && (
        <Notice>
          This check was cancelled.{' '}
          <Link to={`/new?skill=${encodeURIComponent(run.skillKey)}`} className="font-semibold text-primary hover:underline">
            Check a video with the same checklist
          </Link>
        </Notice>
      )}

      {run.status === 'completed' &&
        (result ? <RunResult run={run} result={result} /> : <Notice tone="warn">The check finished but its result could not be read.</Notice>)}

      <ConfirmationModal
        isOpen={confirm === 'delete'}
        onClose={() => setConfirm(null)}
        onConfirm={() => void remove()}
        title="Delete this check?"
        message="Its video and results are deleted from this computer. The checklist stays."
        confirmText="Delete"
        cancelText="Keep it"
        type="danger"
        loading={acting}
        loadingText="Deleting…"
      />
      <ConfirmationModal
        isOpen={confirm === 'cancel'}
        onClose={() => setConfirm(null)}
        onConfirm={cancel}
        title="Stop checking this video?"
        message="The AI stops working on this video. To check it later, upload it again."
        confirmText="Stop"
        cancelText="Keep going"
        type="warning"
        loading={acting}
        loadingText="Stopping…"
      />
    </>
  );
};

export default RunPage;
