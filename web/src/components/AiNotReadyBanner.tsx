import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { useHealth } from '@/app/HealthContext';

/** Says why videos cannot be checked yet: the AI service is not reachable, or it has no usable model. */
const AiNotReadyBanner: React.FC = () => {
  const { health, error, refresh } = useHealth();
  if (!error && (!health || health.ai.ready)) return null;
  return (
    <div role="alert" className="flex flex-wrap items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-1 space-y-1">
        {error ? (
          <>
            <p className="font-semibold">The AI service is not running.</p>
            <p>{error}</p>
          </>
        ) : (
          <>
            <p className="font-semibold">The AI is not ready, so videos cannot be checked yet.</p>
            {health?.ai.reason && <p>{health.ai.reason}</p>}
            <p>
              After changing the <code className="rounded bg-amber-100 px-1 font-mono text-xs">.env</code> file in the project folder,
              press Check again.
            </p>
          </>
        )}
      </div>
      <button type="button" onClick={refresh} className="inline-flex items-center gap-1 font-semibold underline-offset-2 hover:underline">
        <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" /> Check again
      </button>
    </div>
  );
};

export default AiNotReadyBanner;
