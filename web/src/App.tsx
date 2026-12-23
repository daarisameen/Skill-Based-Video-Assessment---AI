import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import Layout from '@/app/Layout';
import ToastProvider from '@/app/ToastProvider';
import { HealthProvider } from '@/app/HealthContext';
import HomePage from '@/pages/HomePage';
import NewCheckPage from '@/pages/NewCheckPage';
import RunPage from '@/pages/RunPage';
import SkillsPage from '@/pages/SkillsPage';
import SkillPage from '@/pages/SkillPage';
import NotFoundPage from '@/pages/NotFoundPage';

const App: React.FC = () => (
  <BrowserRouter>
    <ToastProvider>
      <HealthProvider>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<HomePage />} />
            <Route path="new" element={<NewCheckPage />} />
            <Route path="runs/:runId" element={<RunPage />} />
            <Route path="skills" element={<SkillsPage />} />
            <Route path="skills/:skillKey" element={<SkillPage />} />
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </HealthProvider>
    </ToastProvider>
  </BrowserRouter>
);

export default App;
