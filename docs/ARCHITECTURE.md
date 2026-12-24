# How it works

Skill Video Assessment checks a video of a clinical skill against its checklist. A language model turns the checklist
into a rubric, vision and speech models describe what happens in the video, and plain code turns those descriptions
into a result for every checklist item. The details of each module are in [`ai/README.md`](../ai/README.md); this page
is the overview. The README's [How the AI pipeline works](../README.md#how-the-ai-pipeline-works) goes through the
pipeline stage by stage, with the numbers from the sample video.

## The parts

```mermaid
flowchart LR
  user([You]) --> web["Web app (web/)<br/>React, port 5180 in development"]
  user --> cli["skillvideo check<br/>(command line)"]
  web -- "app API: /api/skills, /api/runs, /media" --> svc
  subgraph svc["AI service (ai/), port 8180, one process"]
    app["App layer<br/>workspace.py, app_api.py"] --> jobs["Job runner<br/>status.py"]
    jobs --> pipe["Pipeline<br/>pipeline.py, fusion.py"]
    app --> reader["Checklist reader<br/>checklist.py"]
    raw["Raw pipeline API<br/>/api/v1/clinical-skills"] --> jobs
  end
  cli --> app
  reader -- "checklist text or image" --> gemini[("Gemini API<br/>or another provider")]
  pipe -- "frames, audio, transcript" --> gemini
  pipe --> ffmpeg["ffmpeg / ffprobe"]
  app <--> data[("data/<br/>skills, runs, videos")]
  pipe <--> data
```

- **Web app** (`web/`): a single-user React app with no login. Upload a checklist and a video, follow the progress,
  read the results next to the video. In development Vite serves it on port 5180; after `npm run build` the AI service
  serves it too, so one process on port 8180 is enough.
- **AI service** (`ai/`): one FastAPI process. The app layer keeps **skills** (a checklist read into a rubric) and
  **runs** (one video checked against one skill) as JSON files and starts a pipeline job for each run. The raw pipeline
  API (the job endpoints the app layer is built on) stays available for scripts.
- **Command line** (`skillvideo`): the same app layer without the server. `skillvideo check` reads a checklist, checks a
  video and prints the result; the run then shows in the web app as well.
- **Models**: the Gemini API by default (`GOOGLE_API_KEY`). Vertex AI, a self-hosted OpenAI-compatible server (for
  example vLLM with an open vision-language model) or local Whisper for speech can be configured instead.
- **Data**: everything stays in `data/` on your machine. Only what a model must see is sent to the model provider.

## A check from start to finish

```mermaid
sequenceDiagram
  participant W as Web app
  participant A as App layer
  participant R as Checklist reader
  participant P as Pipeline
  participant M as Models
  W->>A: POST /api/skills/from-checklist (file, context files)
  A->>R: read the file (same file again: no model call)
  R->>M: list the checklists, then read each one
  R-->>A: rubric per checklist
  A-->>W: skills (choose one if the file had several)
  W->>A: POST /api/runs (skillKey, video)
  A-->>W: run (queued)
  A->>P: job: rubric + video
  P->>P: normalise video, quality check
  P->>M: transcribe, match speech to items
  P->>M: vision pass A (find steps), pass B x3 per step
  P->>P: scoring rules (fusion.py), feedback lines
  P-->>A: result.json
  loop every 3 s while processing
    W->>A: GET /api/runs/{id}
  end
  A-->>W: run with result and rubric
  W->>A: POST /api/runs/{id}/feedback-draft (optional)
```

## Inside a run

The models only **describe** what they see and hear; they never grade. Code turns their descriptions into outcomes with
the rubric's rules, so the same evidence always gives the same result.

| # | Stage | What happens | Model? |
| --- | --- | --- | --- |
| 1 | Prepare | ffmpeg converts the upload to H.264/AAC MP4. The upload is kept. Faces are not blurred. | No: ffmpeg |
| 2 | Quality check | Length within the rubric's range, short side at least 360 px, enough frames per second, enough light, speech loud enough when an item must be heard, hands in frame (only with the optional hand model). A recording that fails ends as `quality_failed` with what to fix. | No (optional MediaPipe hand model) |
| 3 | Signals | For basic life support: compression rate and pauses from the up-and-down motion in the video. Depth and recoil need a mannequin's feedback export, which the app does not take, so they are "not assessable", never guessed. | No: signal processing |
| 4 | Speech | The audio is transcribed with times. For checklist rubrics one more call gives the model the numbered transcript and the items to say, explain or do, and it points at the lines that mean what each item asks for, in any wording or language. With no separate microphone for the learner, the same call says who said each line, from what is said. | Gemini (or local Whisper), then the language model |
| 5 | Vision pass A | The whole video without sound at 2 frames a second: when does each step happen (found with start and end, absent, or not visible). | Gemini (or a self-hosted vision model) |
| 6 | Vision pass B | For each step, its clip (padded by 2 s) at 10 frames a second: the model answers each item's question with the time that shows it. Run 3 times per step. A step pass A did not find is looked for again over the whole video when the video is at most 5 minutes long. | Same vision model |
| 7 | Scoring rules | `fusion.py` decides each item (next table). | No |
| 8 | Feedback | Each item gets the rubric's feedback line for its outcome: critical misses first, then other misses, then items not assessable, then items performed. Optional: "Draft feedback with AI" writes short tips from the findings only. | No (the draft uses the language model) |

Model calls per run: one pass A, three pass-B runs per step, one transcription and, for a checklist rubric when anything
was said, one speech-matching call. Reading a checklist file is one short call that lists its checklists and one call
per checklist, once per file.

## How each item is decided

Every item ends as **performed**, **not performed** or **not assessable**, with evidence times and an **unsure** flag.
The rubric gives each item an evidence type:

| Evidence | Rule | Example |
| --- | --- | --- |
| Seen | The majority of the 3 pass-B runs. If they disagree the item is unsure; with no majority it is not assessable. "Performed" needs a moment inside the step's clip: no moment, no credit. A step pass A did not find is "not performed" and unsure, unless the second look over the whole video found it. | Hands on the centre of the chest |
| Heard | The words in the transcript, within 5 s of the step; for checklist rubrics also the lines the language model matched by meaning. Words only someone else said do not count for the learner. | "Introduces self" credited for "Good morning, I'm the doctor looking after you today" |
| Both | Seen and heard, combined by the rubric's rule (all or any). If they contradict each other, the item is flagged and unsure. | Taps both shoulders and shouts |
| Measured | Thresholds on the signals from stage 3. | Compression rate 100–120 per minute |

Whatever the type, a "performed" that points at no moment in the recording becomes "not assessable" and unsure.

### Skill-lab checklists: explaining is not doing

In a skill lab the patient is often a mannequin or an arm trainer, and some things can only be explained. The checklist
reader marks each item by how it can be shown, and each finding reports separately whether the item was **done** (seen)
and **explained** (heard):

| How it is shown (`shownBy`) | For | Rule |
| --- | --- | --- |
| Do it (`doing`) | A hands-on action the trainer allows: gloves, cleaning the skin, inserting the cannula, sharps into the sharps bin | Decided by what is seen. Explaining it is reported but never counts as doing it. |
| Say it (`saying`) | What is done by speaking: introducing yourself, explaining the procedure, consent | Heard from the learner, in the step's time. |
| Explain it (`explaining`) | What a mannequin cannot show: a parent holding a child, distraction, numbing cream | Explaining it at any time, or visibly doing it, counts. |
| Do and explain (`doing_and_explaining`) | An action with a part the trainer cannot show: a tourniquet that must not stop the pulse | Seen done and the unshowable part explained. One without the other is "not performed". |

The results label each item with what was found (**Done**, **Said**, **Explained**, **Explained, not done**, **Done,
not explained**) next to how it is shown. Cases worth a closer look carry a flag (`explained_not_done`,
`explained_not_seen`, `done_not_explained`). The reader is told to mark disposing of needles and other sharps in the
right bin as critical.

## How audio and video are cross-checked

1. **Video:** pass A finds when a step happens; pass B asks three times whether the action is visible in that clip.
2. **Audio:** the transcript is searched for the rubric's phrases and, for checklists, the language model points at the
   lines that mean what the item asks for, so the learner's own words count. When the step was found in the video, only
   words within 5 seconds of it count.
3. **Cross-check:** the rule combines the two answers ("all" needs both, "any" needs either). When the video says one
   thing and the audio another, the item is flagged as a conflict and marked unsure. For a skill-lab item, how the item
   is shown sets the rule instead: an explanation never stands in for an action, and an item to explain is not marked
   down because the camera could not show it.

## Checks on the models' answers

- Times are asked for and read as `MM:SS.s` and kept inside the recording.
- Evidence must point at a moment in the video before an item counts as performed.
- Speech-to-item matches must point at transcript lines that exist.
- An empty transcript of a long recording is asked for once more (models sometimes return nothing for long audio).
- A model call that hits a temporary error is tried up to three times in all. After that the run fails with
  `model_unavailable` and can be retried.

## No training

No model is trained here. The models are used as they come, prompted with the rubric's steps and questions; the prompts
are versioned in `ai/src/skillvideo_ai/prompts.py`. To improve results, improve the checklist wording, change a prompt
(with a new version) or switch to a better model. `ai/src/skillvideo_ai/evaluation/` has agreement measures (kappa,
Gwet's AC1) and a harness for a public hand-washing dataset, for comparing the AI with human raters.

## Limits

- AI results are a guide, not a grade: check the moments they point to.
- One video is processed at a time per process; a long video takes minutes.
- The bundled rubrics (WHO hand hygiene, adult basic life support) are drafts for someone qualified to confirm.
- There is no login. Keep the service on `127.0.0.1` and do not expose it to a network.
