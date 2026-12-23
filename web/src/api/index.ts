import { http, upload } from './client';
import type { ChecklistUpload, FeedbackDraft, Health, Run, Skill, Template } from './types';

export { ApiError, errorText, isAbort } from './client';
export type * from './types';

/** The limits the service applies, so a file is refused before a long upload. */
export const MAX_CHECKLIST_BYTES = 10 * 1024 * 1024;
export const MAX_CONTEXT_FILES = 5;
export const MAX_CONTEXT_BYTES = 5 * 1024 * 1024;
export const MAX_VIDEO_BYTES = 380 * 1024 * 1024;

const seg = encodeURIComponent;

export const api = {
  health: () => http.get<Health>('/health'),

  templates: () => http.get<Template[]>('/api/templates'),

  /** Every skill, without its rubric. */
  skills: () => http.get<Skill[]>('/api/skills'),
  skill: (key: string) => http.get<Skill>(`/api/skills/${seg(key)}`),
  deleteSkill: (key: string) => http.delete(`/api/skills/${seg(key)}`),

  /** Reads a checklist file (with optional context files) into one skill per checklist; the same file again is not read again. */
  skillsFromChecklist: (file: File, context: File[], signal?: AbortSignal) => {
    const form = new FormData();
    form.append('file', file, file.name);
    context.forEach((extra) => form.append('context', extra, extra.name));
    return http.post<ChecklistUpload>('/api/skills/from-checklist', form, signal);
  },
  skillFromTemplate: (name: string) => http.post<Skill>('/api/skills/from-template', { name }),

  /** Uploads the video and queues the check (202). */
  createRun: (skillKey: string, video: File, onProgress?: (share: number) => void, signal?: AbortSignal) => {
    const form = new FormData();
    form.append('skillKey', skillKey);
    form.append('video', video, video.name);
    return upload<Run>('/api/runs', form, onProgress, signal);
  },
  /** Every run, newest first, without result or rubric. */
  runs: () => http.get<Run[]>('/api/runs'),
  run: (id: string) => http.get<Run>(`/api/runs/${seg(id)}`),
  deleteRun: (id: string) => http.delete(`/api/runs/${seg(id)}`),
  retryRun: (id: string) => http.post<Run>(`/api/runs/${seg(id)}/retry`),
  cancelRun: (id: string) => http.post<Run>(`/api/runs/${seg(id)}/cancel`),
  feedbackDraft: (id: string) => http.post<FeedbackDraft>(`/api/runs/${seg(id)}/feedback-draft`),
};
