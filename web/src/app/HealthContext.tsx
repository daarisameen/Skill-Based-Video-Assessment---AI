import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { api, errorText, type Health } from '@/api';

interface HealthState {
  /** The service's last answer; null before the first one or when it is not reachable. */
  health: Health | null;
  /** Why the service could not be asked, when it could not. */
  error: string | null;
  loading: boolean;
  refresh: () => void;
}

const HealthContext = createContext<HealthState>({ health: null, error: null, loading: true, refresh: () => undefined });

const EVERY_MS = 30_000;

/** Asks the service whether the AI is ready: on load, every 30 s while the page is visible, and when it is shown again. */
export const HealthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(() => {
    api
      .health()
      .then((value) => {
        setHealth(value);
        setError(null);
      })
      .catch((e) => {
        setHealth(null);
        setError(errorText(e, 'The AI service could not be reached.'));
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') refresh();
    }, EVERY_MS);
    const onVisible = () => {
      if (document.visibilityState === 'visible') refresh();
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [refresh]);

  const value = useMemo(() => ({ health, error, loading, refresh }), [health, error, loading, refresh]);
  return <HealthContext.Provider value={value}>{children}</HealthContext.Provider>;
};

export const useHealth = (): HealthState => useContext(HealthContext);

/** Why a check cannot run now (service offline, or the AI not ready); null when it can, or before the first answer. */
export function useAiBlocker(): string | null {
  const { health, error } = useHealth();
  if (error) return error;
  if (health && !health.ai.ready) return `The AI is not ready: ${health.ai.reason || 'no model is set up.'}`;
  return null;
}
