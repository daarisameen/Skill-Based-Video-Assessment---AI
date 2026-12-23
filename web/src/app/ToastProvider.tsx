import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react';
import { setGlobalToast } from '@/shared/utils/toastUtils';

type ToastType = 'warning' | 'warn' | 'error' | 'success' | 'info';

interface ToastItem {
  id: string;
  message: string;
  type: ToastType;
  closable: boolean;
}

const STYLE: Record<ToastType, { box: string; icon: typeof Info }> = {
  info: { box: 'border-primary/30 bg-white text-gray-800', icon: Info },
  success: { box: 'border-green-200 bg-green-50 text-green-900', icon: CheckCircle2 },
  warn: { box: 'border-amber-200 bg-amber-50 text-amber-900', icon: AlertTriangle },
  warning: { box: 'border-amber-200 bg-amber-50 text-amber-900', icon: AlertTriangle },
  error: { box: 'border-red-200 bg-red-50 text-red-800', icon: XCircle },
};

/** Shows the messages sent with `toast` from shared/utils/toastUtils, bottom right. */
const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const nextId = useRef(0);

  const dismiss = useCallback((id: string) => setToasts((all) => all.filter((t) => t.id !== id)), []);

  const show = useCallback(
    (message: string, type: ToastType = 'info', duration = 3000, closable = true) => {
      const id = `toast-${++nextId.current}`;
      setToasts((all) => [...all.slice(-4), { id, message, type, closable }]);
      // Errors stay a little longer: they usually say what to do.
      const ms = type === 'error' && duration === 3000 ? 6000 : duration;
      if (ms > 0) window.setTimeout(() => dismiss(id), ms);
      return id;
    },
    [dismiss],
  );

  useEffect(() => {
    setGlobalToast(show);
  }, [show]);

  return (
    <>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed bottom-4 right-4 z-[60] flex w-[min(24rem,calc(100vw-2rem))] flex-col gap-2">
        {toasts.map((t) => {
          const { box, icon: Icon } = STYLE[t.type];
          return (
            <div key={t.id} role="status" className={`pointer-events-auto flex items-start gap-2 rounded-xl border px-3 py-2.5 text-sm shadow-lg ${box}`}>
              <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="min-w-0 flex-1">{t.message}</span>
              {t.closable && (
                <button type="button" aria-label="Dismiss" onClick={() => dismiss(t.id)} className="rounded p-0.5 opacity-60 hover:opacity-100">
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
            </div>
          );
        })}
      </div>
    </>
  );
};

export default ToastProvider;
