/**
 * The app API of the AI service (JSON, camelCase), and the pipeline's result.json that a completed run carries.
 * Fields the UI can live without are optional, so an older or partial result still shows what it has.
 */

// --- Service ---------------------------------------------------------------------------------------------------

export interface Health {
  status: string;
  ai: {
    vision?: string | null;
    speech?: string | null;
    /** False when no model is usable, for example when GOOGLE_API_KEY is missing. */
    ready: boolean;
    /** What to set or fix when not ready. */
    reason?: string | null;
  };
}

/** A rubric that ships with the service. */
export interface Template {
  name: string;
  skillKey: string;
  title: string;
  version: number;
}

// --- Rubric (a skill's checklist as the pipeline reads it) -----------------------------------------------------------

export type Outcome = 'performed' | 'not_performed' | 'not_assessable';

/** How an item is shown in a skill lab, where a mannequin stands in for the patient (checklist rubrics). */
export type ShownBy = 'doing' | 'saying' | 'explaining' | 'doing_and_explaining';

/** What the AI checks for an item: seen in the video, heard in what is said, both, or measured. */
export type EvidenceType = 'seen' | 'heard' | 'both' | 'measured';

export interface RubricStep {
  key: string;
  title: string;
  description?: string | null;
}

export interface RubricCriterion {
  key: string;
  stepKey: string;
  title: string;
  evidence: EvidenceType;
  critical?: boolean;
  combine?: 'all' | 'any';
  visual?: { question?: string; performedWhen?: string } | null;
  spoken?: { description?: string; phrases?: string[]; match?: string } | null;
  measure?: { signal?: string; min?: number | null; max?: number | null } | null;
  feedback?: { performed?: string; notPerformed?: string; notAssessable?: string } | null;
  shownBy?: ShownBy | null;
  /** Keys of the items that must come before this one. */
  after?: string[];
}

export interface RubricCapture {
  view?: string;
  minDurationS?: number;
  maxDurationS?: number;
  minWidthPx?: number;
  minFps?: number;
  instructions?: string[];
}

export interface Rubric {
  schemaVersion?: number;
  skillKey: string;
  title: string;
  version: number;
  competencyCodes?: string[];
  capture?: RubricCapture | null;
  steps: RubricStep[];
  criteria: RubricCriterion[];
  notes?: string | null;
  scenario?: string | null;
}

// --- Skills and runs -------------------------------------------------------------------------------------------------

export interface Skill {
  key: string;
  title: string;
  source: 'checklist' | 'template';
  /** The checklist file it was read from; null for a template. */
  sourceFileName?: string | null;
  createdAt: string;
  itemCount: number;
  /** Left out of list responses. */
  rubric?: Rubric | null;
  /** Notes from reading the checklist, such as items no video can show (if the API sends them). */
  warnings?: string[];
}

export interface ChecklistUpload {
  /** One skill per checklist in the file. */
  skills: Skill[];
  /** Notes about the whole upload (if the API sends them). */
  warnings?: string[];
  /** True when the same file was read before and nothing was read again (if the API sends it). */
  reused?: boolean;
}

export type RunStatus = 'queued' | 'processing' | 'completed' | 'quality_failed' | 'failed' | 'cancelled';

export interface RunError {
  /** model_unavailable, interrupted, failed, ... */
  code: string;
  message: string;
}

export interface Run {
  id: string;
  skillKey: string;
  skillTitle: string;
  status: RunStatus;
  /** The job's progress text while it runs. */
  stage?: string | null;
  createdAt: string;
  updatedAt?: string | null;
  videoFileName?: string | null;
  /** A `/media/...` path on the service. */
  videoUrl?: string | null;
  error?: RunError | null;
  /** The pipeline's result.json once it has one; left out of list responses. */
  result?: AnalysisResult | null;
  /** The skill's rubric; left out of list responses. */
  rubric?: Rubric | null;
}

export interface FeedbackDraft {
  summary: string;
  /** One tip per item to improve, most important first. */
  items: { criterionKey: string; text: string }[];
  /** "rules" when written from the checklist's own feedback lines, without the language model. */
  generatedBy: 'model' | 'rules' | string;
  model?: string | null;
  promptVersion?: string;
}

// --- The pipeline's result.json --------------------------------------------------------------------------------------

export interface Evidence {
  startS: number;
  endS: number;
  /** seen, visual, heard or measured. */
  modality?: string | null;
  /** What was seen, or the words heard. */
  note?: string | null;
  /** The English meaning of words heard in another language. */
  english?: string;
}

export interface OrderCheck {
  status: 'in_order' | 'out_of_order' | 'unknown' | string;
  note?: string | null;
  doneBefore?: string[];
}

/** The questions to ask of any AI judgement, answered in plain words. */
export interface EvidenceCheck {
  observed: string;
  view?: string | null;
  contradictions: string[];
  gaps: string[];
  sufficient: boolean;
  needsFaculty: boolean;
  facultyReasons: string[];
}

export interface Finding {
  criterionKey: string;
  outcome: Outcome;
  uncertain: boolean;
  flags?: string[];
  evidence: Evidence[];
  runs?: string[];
  /** How the AI decided. */
  reason?: string | null;
  shownBy?: ShownBy | null;
  done?: boolean | null;
  explained?: boolean | null;
  /** full, partial or none: how well the action could be seen. */
  view?: string | null;
  order?: OrderCheck | null;
  check?: EvidenceCheck | null;
}

/** The feedback line for an item, from the rubric's own lines; the list is in a fixed order, critical misses first. */
export interface FeedbackLine {
  criterionKey: string;
  title: string;
  outcome: Outcome;
  critical: boolean;
  uncertain: boolean;
  line: string;
  atS?: number | null;
  /** What came first that should not have, when the item was done out of order. */
  order?: string | null;
}

export interface StepFinding {
  stepKey: string;
  /** found, absent or not_visible. */
  status: string;
  startS?: number | null;
  endS?: number | null;
  note?: string | null;
  rechecked?: boolean;
}

export interface Utterance {
  startS: number;
  endS: number;
  text: string;
  /** learner, other or unknown. */
  speaker?: string | null;
  english?: string;
}

export interface QualityCheck {
  key: string;
  /** Null when it could not be measured. */
  passed: boolean | null;
  value?: unknown;
  threshold?: string | null;
  message?: string | null;
}

export interface AnalysisModels {
  vision?: string | null;
  visionUnavailable?: string | null;
  speech?: string | null;
  speechUnavailable?: string | null;
  language?: string | null;
  speechMatchingUnavailable?: string | null;
}

export interface AnalysisResult {
  schemaVersion?: number;
  pipelineVersion?: string;
  attemptId?: string;
  analysis?: string;
  /** analysed, quality_failed or media_only. */
  outcome?: string;
  rubric?: { skillKey?: string; version?: number; reference?: string; contentHash?: string } | null;
  quality?: { passed: boolean; message?: string | null; checks: QualityCheck[] } | null;
  recording?: {
    path?: string;
    processed?: { durationS?: number; width?: number; height?: number; fps?: number; hasAudio?: boolean } | null;
  } | null;
  steps?: StepFinding[];
  transcript?: { attribution?: string; utterances: Utterance[] } | null;
  models?: AnalysisModels | null;
  findings?: Finding[];
  feedback?: FeedbackLine[];
  warnings?: string[];
  timings?: { totalMs?: number } | null;
  createdAt?: string;
}
