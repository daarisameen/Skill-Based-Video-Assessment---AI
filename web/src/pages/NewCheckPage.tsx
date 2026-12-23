import React, { useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Loader2, ScanSearch } from 'lucide-react';
import { RadioButton } from '@/shared/components/formComponents';
import { Button, ToggleButtonGroup } from '@/shared/components/themeComponents';
import { toast } from '@/shared/utils/toastUtils';
import {
  MAX_CHECKLIST_BYTES,
  MAX_VIDEO_BYTES,
  api,
  errorText,
  isAbort,
  type ChecklistUpload,
  type Skill,
  type Template,
} from '@/api';
import { useAiBlocker } from '@/app/HealthContext';
import AiNotReadyBanner from '@/components/AiNotReadyBanner';
import { ChecklistDetails } from '@/components/ChecklistItems';
import {
  CHECKLIST_ACCEPT,
  CHECKLIST_EXTENSIONS,
  ContextFilesPicker,
  FilePicker,
  VIDEO_EXTENSIONS,
  VideoDropZone,
  extension,
} from '@/components/FilePickers';
import { Card, Disclosure, EmptyState, LoadingBlock, Notice, PageHeader, StepHeading, fileSize } from '@/components/presentation';

type Mode = 'upload' | 'saved' | 'template';

const MODES: { value: Mode; label: string }[] = [
  { value: 'upload', label: 'Upload a checklist' },
  { value: 'saved', label: 'Saved skill' },
  { value: 'template', label: 'Template' },
];

const Working: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <p className="flex items-center gap-2 text-sm text-gray-600" aria-live="polite">
    <Loader2 className="h-4 w-4 animate-spin text-primary" aria-hidden="true" />
    {children}
  </p>
);

/**
 * The whole pipeline on one page: choose the checklist (upload one, with optional context files, or use a saved skill or
 * a bundled template; a file with several checklists asks which one the video shows), add the video, and the run page
 * shows the AI's check of the video against every item.
 */
const NewCheckPage: React.FC = () => {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const preselected = params.get('skill');
  const blocker = useAiBlocker();

  const [mode, setMode] = useState<Mode>(preselected ? 'saved' : 'upload');
  /** Skills with their rubric, by key, as they are read or fetched. */
  const [details, setDetails] = useState<Record<string, Skill>>({});
  const [detailError, setDetailError] = useState<string | null>(null);

  // Upload a checklist.
  const [checklistFile, setChecklistFile] = useState<File | null>(null);
  const [contextFiles, setContextFiles] = useState<File[]>([]);
  const [upload, setUpload] = useState<ChecklistUpload | null>(null);
  const [uploadKey, setUploadKey] = useState<string | null>(null);
  const [reading, setReading] = useState(false);
  const [readError, setReadError] = useState<string | null>(null);
  const readRef = useRef(0);

  // A saved skill.
  const [skills, setSkills] = useState<Skill[] | null>(null);
  const [skillsError, setSkillsError] = useState<string | null>(null);
  const [savedKey, setSavedKey] = useState<string | null>(preselected);

  // A template.
  const [templates, setTemplates] = useState<Template[] | null>(null);
  const [templatesError, setTemplatesError] = useState<string | null>(null);
  const [templateName, setTemplateName] = useState<string | null>(null);
  const [templateKey, setTemplateKey] = useState<string | null>(null);
  const [usingTemplate, setUsingTemplate] = useState(false);

  // The video.
  const [video, setVideo] = useState<File | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (mode === 'saved' && skills === null) {
      api
        .skills()
        .then(setSkills)
        .catch((e) => setSkillsError(errorText(e, 'The saved skills could not be loaded.')));
    }
    if (mode === 'template' && templates === null) {
      api
        .templates()
        .then(setTemplates)
        .catch((e) => setTemplatesError(errorText(e, 'The templates could not be loaded.')));
    }
  }, [mode, skills, templates]);

  const chosenKey = mode === 'upload' ? uploadKey : mode === 'saved' ? savedKey : templateKey;
  const chosen = chosenKey ? details[chosenKey] ?? null : null;

  // The list responses leave the rubric out: fetch the chosen skill to show its items.
  useEffect(() => {
    if (!chosenKey || details[chosenKey]?.rubric) return undefined;
    let live = true;
    setDetailError(null);
    api
      .skill(chosenKey)
      .then((skill) => live && setDetails((all) => ({ ...all, [skill.key]: skill })))
      .catch((e) => live && setDetailError(errorText(e, 'The checklist could not be loaded.')));
    return () => {
      live = false;
    };
  }, [chosenKey]);

  const remember = (list: Skill[]) => setDetails((all) => ({ ...all, ...Object.fromEntries(list.filter((s) => s.rubric).map((s) => [s.key, s])) }));

  const readChecklist = async (file: File, context: File[]) => {
    const read = ++readRef.current;
    setUpload(null);
    setUploadKey(null);
    setReadError(null);
    setReading(true);
    try {
      const result = await api.skillsFromChecklist(file, context);
      if (read !== readRef.current) return;
      remember(result.skills);
      setUpload(result);
      // A file with one checklist is the one in the video; with several, ask which.
      setUploadKey(result.skills.length === 1 ? result.skills[0].key : null);
    } catch (e) {
      if (read === readRef.current) setReadError(errorText(e, 'The checklist could not be read.'));
    } finally {
      if (read === readRef.current) setReading(false);
    }
  };

  const chooseChecklist = (file: File) => {
    if (!CHECKLIST_EXTENSIONS.includes(extension(file.name))) {
      toast.error('Choose a PDF, Word (.docx), Excel (.xlsx), text file or a photo of the checklist.');
      return;
    }
    if (file.size > MAX_CHECKLIST_BYTES) {
      toast.error(`The checklist is ${fileSize(file.size)}; the limit is ${fileSize(MAX_CHECKLIST_BYTES)}.`);
      return;
    }
    setChecklistFile(file);
    void readChecklist(file, contextFiles);
  };

  const changeContext = (files: File[]) => {
    setContextFiles(files);
    // The context changes how the checklist is read, so a chosen checklist is read again with it.
    if (checklistFile) void readChecklist(checklistFile, files);
  };

  const chooseTemplate = async (name: string) => {
    setTemplateName(name);
    setTemplateKey(null);
    setUsingTemplate(true);
    try {
      const skill = await api.skillFromTemplate(name);
      remember([skill]);
      setTemplateKey(skill.key);
    } catch (e) {
      toast.error(errorText(e, 'The template could not be used.'));
      setTemplateName(null);
    } finally {
      setUsingTemplate(false);
    }
  };

  const chooseVideo = (file: File) => {
    if (!VIDEO_EXTENSIONS.includes(extension(file.name))) {
      toast.error('Choose an MP4, MOV or WebM video.');
      return;
    }
    if (file.size === 0) {
      toast.error('The video is empty.');
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      toast.error(`The video is ${fileSize(file.size)}; the limit is ${fileSize(MAX_VIDEO_BYTES)}.`);
      return;
    }
    setVideo(file);
  };

  const uploading = progress !== null;

  const check = async () => {
    if (!chosenKey || !video) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setProgress(0);
    try {
      const run = await api.createRun(chosenKey, video, setProgress, controller.signal);
      toast.success('Video uploaded. The AI is checking it now.');
      navigate(`/runs/${encodeURIComponent(run.id)}`);
    } catch (e) {
      if (isAbort(e)) toast.info('Upload cancelled.');
      else toast.error(errorText(e, 'The video could not be uploaded.'));
    } finally {
      abortRef.current = null;
      setProgress(null);
    }
  };

  const instructions = chosen?.rubric?.capture?.instructions ?? [];
  const missing = !chosenKey ? 'Choose the checklist first.' : !video ? 'Choose the video.' : null;

  return (
    <>
      <PageHeader
        title="Check a video"
        subtitle="The AI reads the checklist, then watches the video and listens to what is said, and marks each item with the moment in the video that shows it."
      />
      <AiNotReadyBanner />

      <Card>
        <div className="space-y-6">
          <section className="space-y-3">
            <StepHeading n={1}>The checklist</StepHeading>
            <ToggleButtonGroup
              options={MODES}
              value={mode}
              onChange={(value: Mode) => setMode(value)}
              activeGradient="primary"
              className="w-full max-w-md"
              size="sm"
            />

            {mode === 'upload' && (
              <div className="space-y-3">
                <FilePicker
                  file={checklistFile}
                  hint={`PDF, Word, Excel, text or a photo, up to ${fileSize(MAX_CHECKLIST_BYTES)}`}
                  accept={CHECKLIST_ACCEPT}
                  buttonLabel="Choose checklist"
                  disabled={reading || uploading || !!blocker}
                  onChoose={chooseChecklist}
                />
                <ContextFilesPicker files={contextFiles} disabled={reading || uploading || !!blocker} onChange={changeContext} />
                {reading && <Working>The AI is reading the checklist. This usually takes about a minute.</Working>}
                {readError && <Notice tone="warn">{readError}</Notice>}
                {upload && upload.skills.length === 0 && <Notice tone="warn">No checklist was found in this file.</Notice>}
                {upload && upload.skills.length > 0 && (upload.skills.length > 1 || upload.reused || (upload.warnings ?? []).length > 0) && (
                  <div className="space-y-3 rounded-lg border border-gray-200 p-3">
                    {upload.skills.length > 1 && (
                      <RadioButton
                        size="sm"
                        label={`This file has ${upload.skills.length} checklists. Which one is in your video?`}
                        options={upload.skills.map((s) => ({ value: s.key, label: `${s.title} · ${s.itemCount} items` }))}
                        value={uploadKey ?? ''}
                        onChange={(value) => setUploadKey(value ? String(value) : null)}
                        disabled={uploading}
                      />
                    )}
                    {upload.reused && (
                      <p className="text-xs text-gray-500">You uploaded this checklist before, so it was not read again.</p>
                    )}
                    {(upload.warnings ?? []).map((note) => (
                      <p key={note} className="text-xs text-amber-700">
                        {note}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            )}

            {mode === 'saved' &&
              (skillsError ? (
                <Notice tone="warn">{skillsError}</Notice>
              ) : !skills ? (
                <LoadingBlock />
              ) : skills.length === 0 ? (
                <EmptyState>No saved skills yet: upload a checklist or use a template.</EmptyState>
              ) : (
                <RadioButton
                  size="sm"
                  label="Which skill is in your video?"
                  options={skills.map((s) => ({ value: s.key, label: `${s.title} · ${s.itemCount} items` }))}
                  value={savedKey ?? ''}
                  onChange={(value) => setSavedKey(value ? String(value) : null)}
                  disabled={uploading}
                />
              ))}

            {mode === 'template' &&
              (templatesError ? (
                <Notice tone="warn">{templatesError}</Notice>
              ) : !templates ? (
                <LoadingBlock />
              ) : templates.length === 0 ? (
                <EmptyState>No templates come with this service.</EmptyState>
              ) : (
                <div className="space-y-2">
                  <RadioButton
                    size="sm"
                    label="Which template?"
                    options={templates.map((t) => ({ value: t.name, label: `${t.title} · version ${t.version}` }))}
                    value={templateName ?? ''}
                    onChange={(value) => value && void chooseTemplate(String(value))}
                    disabled={uploading || usingTemplate}
                  />
                  {usingTemplate && <Working>Getting the template ready…</Working>}
                </div>
              ))}

            {chosenKey &&
              (chosen?.rubric ? (
                <div className="rounded-lg border border-gray-200 p-3">
                  <ChecklistDetails rubric={chosen.rubric} warnings={chosen.warnings} />
                </div>
              ) : detailError ? (
                <Notice tone="warn">{detailError}</Notice>
              ) : (
                <Working>Loading the checklist…</Working>
              ))}
          </section>

          <section className="space-y-3">
            <StepHeading n={2}>The video</StepHeading>
            <VideoDropZone
              file={video}
              hint={`MP4, MOV or WebM, up to ${fileSize(MAX_VIDEO_BYTES)}, with sound`}
              disabled={uploading}
              onChoose={chooseVideo}
            />
            {instructions.length > 0 && (
              <Disclosure label="Camera setup tips" openLabel="Hide setup tips">
                <ol className="list-decimal space-y-1 pl-5 text-sm text-gray-700">
                  {instructions.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ol>
              </Disclosure>
            )}
          </section>

          {progress !== null && (
            <div className="space-y-1" aria-live="polite">
              <div className="h-2 overflow-hidden rounded-full bg-gray-200">
                <div className="h-full rounded-full bg-primary transition-[width] duration-200" style={{ width: `${Math.round(progress * 100)}%` }} />
              </div>
              <p className="text-xs text-gray-500">Uploading… {Math.round(progress * 100)}%. Keep this page open.</p>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-end gap-3">
            {missing && !uploading && <span className="text-xs text-gray-500">{missing}</span>}
            {progress !== null && (
              <Button variant="outline" size="sm" borderRadius="lg" onClick={() => abortRef.current?.abort()}>
                Cancel upload
              </Button>
            )}
            <Button
              variant="primary"
              size="md"
              borderRadius="lg"
              icon={ScanSearch}
              iconPosition="left"
              disabled={uploading || reading || !chosenKey || !video || !!blocker}
              title={missing ?? blocker ?? undefined}
              onClick={() => void check()}
            >
              {progress !== null ? 'Uploading…' : 'Check the video'}
            </Button>
          </div>
        </div>
      </Card>
    </>
  );
};

export default NewCheckPage;
