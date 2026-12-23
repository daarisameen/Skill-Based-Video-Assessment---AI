import React from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { ScanSearch } from 'lucide-react';
import { useHealth } from './HealthContext';

const NAV = [
  { to: '/', label: 'Home', end: true },
  { to: '/new', label: 'Check a video', end: false },
  { to: '/skills', label: 'Skills', end: false },
];

/** A dot and a word for the AI service: ready, not ready (no model), or not reachable. */
const AiStatus: React.FC = () => {
  const { health, error, loading } = useHealth();
  const state = loading && !health && !error ? 'checking' : error ? 'offline' : health?.ai.ready ? 'ready' : 'not-ready';
  const look = {
    checking: { dot: 'bg-gray-300', label: 'Checking the AI…' },
    ready: { dot: 'bg-green-500', label: 'AI ready' },
    'not-ready': { dot: 'bg-amber-500', label: 'AI not ready' },
    offline: { dot: 'bg-red-500', label: 'Service offline' },
  }[state];
  const title =
    state === 'ready'
      ? [health?.ai.vision && `Video: ${health.ai.vision}`, health?.ai.speech && `Speech: ${health.ai.speech}`].filter(Boolean).join(' · ') || undefined
      : state === 'not-ready'
        ? health?.ai.reason ?? undefined
        : state === 'offline'
          ? error ?? undefined
          : undefined;
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-xs font-medium text-gray-600" title={title}>
      <span className={`h-2 w-2 rounded-full ${look.dot}`} aria-hidden="true" />
      {look.label}
    </span>
  );
};

const Layout: React.FC = () => (
  <div className="flex min-h-full flex-col">
    <header className="sticky top-0 z-30 border-b border-gray-200 bg-white/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
        <NavLink to="/" className="flex items-center gap-2 text-base font-extrabold tracking-tight text-gray-900">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-white">
            <ScanSearch className="h-4 w-4" aria-hidden="true" />
          </span>
          Skill Video Assessment
        </NavLink>
        <nav className="flex flex-1 items-center gap-1" aria-label="Main">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `rounded-lg px-3 py-1.5 text-sm font-semibold transition-colors ${
                  isActive ? 'bg-primary/10 text-primary' : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900'
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
        <AiStatus />
      </div>
    </header>
    <main className="flex-1">
      <div className="mx-auto max-w-6xl space-y-5 px-4 py-6 sm:px-6">
        <Outlet />
      </div>
    </main>
    <footer className="py-4 text-center text-xs text-gray-400">
      AI results are a guide, not a grade: check the moments it points to in the video.
    </footer>
  </div>
);

export default Layout;
