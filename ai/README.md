# AI service (`ai/`)

A Python 3.12 service and command line that check a video of a clinical skill against its checklist:

1. A language model reads a checklist file (PDF, Word, Excel, text or a photo) into a rubric. A file can hold several
   checklists; each becomes its own **skill**.
2. A video of someone performing the skill is checked against the rubric. The service runs vision passes over the
   video and transcribes what is said, then code rules combine both into a result for each item. Each result is
   performed, not performed or not assessable, sure or unsure, with the moments in the video that show it and the
   reason.
3. Skills and **runs** (one video checked against one skill) are kept as JSON files in `data/`, with the videos.

The same process serves the web app (`web/`, once built), the app API it uses, the videos (`/media`) and the raw
pipeline API. There is no login, so it listens on `127.0.0.1` only.

## Running it

You need [uv](https://docs.astral.sh/uv/), ffmpeg (with ffprobe) and a Gemini API key
(<https://aistudio.google.com/apikey>) in the repository's `.env` as `GOOGLE_API_KEY=...`. `scripts/setup.sh` at the
repository root installs everything and creates `.env`.

```sh
cd ai
uv sync --python 3.12                 # once
uv run skillvideo serve               # http://127.0.0.1:8180 (API docs at /docs)
uv run skillvideo serve --reload      # restarts on code changes
uv run skillvideo templates           # the bundled rubrics
```

Check one video without the service. The skill and the run are saved in `data/` as the API would save them, so they
show in the web app afterwards:

```sh
uv run skillvideo check --checklist ../samples/checklists/iv-cannulation-arm-trainer.md \
    --video ../data/samples/iv-cannulation-demo.mp4 --out ../data/report
uv run skillvideo check --template hand-hygiene-who.v1 --video wash.mp4
```

- `--context FILE ...`: up to 5 files that help read the checklist, such as a session plan. Items never come from them.
- `--choose N`: which checklist to use when the file holds several. Without it, `check` lists them and stops.
  Running it again does not read the file again.
- `--out DIR`: also write the pipeline's `result.json` and a short `report.md`.
- `-v`: show the pipeline's log.
- Exit codes: 0 completed; 1 failed or the AI is not set up (the message is the same as `/health` gives); 2 a choice
  is needed or an argument is wrong; 3 the recording did not pass the quality check; 130 stopped with Ctrl+C.

`python -m skillvideo_ai ...` works the same as `skillvideo ...`.

Tests and lint (no network, no keys): `uv run pytest -q` and `uv run ruff check`.

## Settings

The service reads the process environment first, then `<repo>/.env`. Relative paths are taken from the repository
folder. [`.env.example`](.env.example) lists them all.

| Variable | Default | |
| --- | --- | --- |
| `GOOGLE_API_KEY` | empty | Gemini API key. Without it (and without another provider) nothing can be checked. |
| `CLINICAL_SKILLS_VISION_MODEL` | `google:gemini-3.5-flash` | Vision passes. The same provider and model read checklists, match speech to items and draft feedback. |
| `CLINICAL_SKILLS_SPEECH_MODEL` | `google:gemini-3.5-flash` | Transcription. |
| `CLINICAL_SKILLS_VERTEX_PROJECT`, `CLINICAL_SKILLS_VERTEX_LOCATION` | empty, `us-central1` | For `vertex:<model>`. Without a project, the Gemini API with the same model stands in. |
| `CLINICAL_SKILLS_SELF_HOSTED_URL`, `CLINICAL_SKILLS_SELF_HOSTED_API_KEY` | empty | For `selfhosted:<model>`: an OpenAI-compatible server such as vLLM (install with `uv sync --extra selfhosted`). |
| `CLINICAL_SKILLS_HAND_MODEL_PATH` | empty | Optional MediaPipe `hand_landmarker.task` for the hands-in-frame check (`--extra hands`). |
| `CLINICAL_SKILLS_MAX_CONCURRENT_JOBS` | `1` | Videos processed at the same time in one process. |
| `DATA_DIR` | `<repo>/data` | Skills (`skills/`), runs (`runs/`) and, by default, the media folder. |
| `MEDIA_ROOT` | `<DATA_DIR>/media` | Videos and results. |
| `CLINICAL_SKILLS_CONTAINER` | `clinical-skills` | The folder in `MEDIA_ROOT` the jobs use; the only one `/media` serves. |
| `STORAGE_BACKEND`, `AZURE_STORAGE_CONNECTION_STRING` | `local`, empty | `azure` puts the raw pipeline API's files in Azure Blob Storage (`--extra azure`). The app always uses the local folder. |
| `WEB_DIST` | `<repo>/web/dist` | The built web app, served at `/` when it exists. |
| `WEB_ORIGIN` | `http://localhost:5180` | The web dev server, allowed by CORS (the same port on `127.0.0.1` too). |
| `HOST`, `PORT` | `127.0.0.1`, `8180` | Where `skillvideo serve` listens. |

A model is written `provider:model`: `google:<model>` (Gemini API), `vertex:<model>`, `selfhosted:<model>`,
`whisper:<size>` (local speech-to-text, `--extra whisper`) or `none`. An empty value also switches the modality off.
Leave the variable out to get the default.

## App API

JSON with camelCase names. Errors are `{"detail": "..."}` with a message a person can read.

| Request | Answer |
| --- | --- |
| `GET /health` | `{status: "ok", ai: {vision, speech, ready, reason}}`. `ready` is false when no vision model can be used or ffmpeg is missing; `reason` then says what to set. |
| `GET /api/templates` | `[{name, skillKey, title, version}]`: the bundled rubrics. |
| `GET /api/skills` | Skills without their rubrics, newest first. |
| `GET /api/skills/{key}` | One skill with its rubric. |
| `DELETE /api/skills/{key}` | 204. Runs keep their own copy of the rubric. |
| `POST /api/skills/from-checklist` | Multipart `file` (PDF, .docx, .xlsx, .txt, .md, .csv, .tsv, PNG, JPEG, WebP; at most 10 MB) and `context` (0 to 5 files: PDF, .docx, .xlsx or text; 5 MB each). Answers `{skills, warnings, reused}`: one skill per checklist in the file's order, each with its rubric. The same file with the same context files gives back the saved skills without a model call (`reused: true`). 503 when no language model is set up; 413, 415 or 422 for files that cannot be used; 502 when the model failed. |
| `POST /api/skills/from-template` | `{name}`, giving the skill of a bundled rubric. It is made the first time, then reused. |
| `POST /api/runs` | Multipart `skillKey` and `video` (MP4, MOV or WebM, at most 380 MB). Answers 202 with the queued run, which is processed in the background. 503 with the `/health` reason when the AI is not set up. |
| `GET /api/runs` | Runs without `result` and `rubric`, newest first. |
| `GET /api/runs/{id}` | One run with its result (once completed) and rubric. Poll it every few seconds while it is queued or processing. |
| `DELETE /api/runs/{id}` | 204. Stops the run if it is processing, then deletes it and its files. |
| `POST /api/runs/{id}/retry` | 202. Processes a failed, quality-failed or cancelled run again from the uploaded video. 409 for any other status. |
| `POST /api/runs/{id}/cancel` | The run, cancelled. A finished run is returned unchanged. |
| `POST /api/runs/{id}/feedback-draft` | `{summary, items: [{criterionKey, text}], generatedBy: "model" \| "rules", model, promptVersion}`: a tip for each item missed or not assessable. The rubric's own lines are used when there is no language model or it fails. 409 until the run has completed. |
| `GET /media/{path}` | A file in `MEDIA_ROOT/clinical-skills`, with `Range` support for seeking. Anything else is a 404. |

A **skill**:

```json
{
  "key": "checklist-3f9a0c4d5e6b7a81",
  "title": "Peripheral IV cannulation",
  "source": "checklist",
  "sourceFileName": "iv-cannulation-arm-trainer.md",
  "contextFileNames": [],
  "createdAt": "2026-12-23T18:02:11.511000+00:00",
  "itemCount": 16,
  "warnings": ["Not checked, because a video cannot show it: Records the date, site and cannula size."],
  "rubric": { "skillKey": "checklist-3f9a0c4d5e6b7a81", "title": "...", "steps": [], "criteria": [] }
}
```

A checklist skill's key is `checklist-` and the first 16 hex digits of a SHA-256 of the checklist reader's version and
the files' contents, so the same files always give the same key. A file with several checklists gives `key-1`,
`key-2` and so on, in the file's order. A template skill's key is the rubric's own (`hand-hygiene-who`).

A **run**:

```json
{
  "id": "5c1e0a9d2b7f4c3e8a6d1f0b9e2c7a4d",
  "skillKey": "checklist-3f9a0c4d5e6b7a81",
  "skillTitle": "Peripheral IV cannulation",
  "status": "completed",
  "stage": "Completed",
  "createdAt": "...", "updatedAt": "...",
  "videoFileName": "iv-cannulation-demo.mp4",
  "videoUrl": "/media/clinical-skills/runs/5c1e.../processed/recording.mp4",
  "error": null,
  "result": { "outcome": "analysed", "findings": [], "quality": {}, "transcript": {}, "models": {} },
  "rubric": { "skillKey": "checklist-3f9a0c4d5e6b7a81" },
  "jobId": "job_csk_5c1e...", "uploadPath": "runs/5c1e.../upload/original.mp4", "recordingPath": "runs/5c1e.../processed/recording.mp4",
  "resultPath": "runs/5c1e.../processed/result.json", "outcome": "analysed",
  "startedAt": "...", "finishedAt": "...", "workerPid": 41872, "tries": 1
}
```

- `status`: `queued`, `processing`, `completed`, `quality_failed`, `failed` or `cancelled`.
- `stage`: what the job is doing, for example "Waiting for a free worker", "Preparing the recording", "Checking
  recording quality", "Transcribing speech", "Matching what was said to the checklist", "Finding the steps",
  "Inspecting each step" or "Scoring the criteria"; then "Completed", "Failed" or "Cancelled".
- `error`: null, or `{code, message}`. The codes are:
  - `model_unavailable`: the model could not be reached. Retry later.
  - `interrupted`: the process stopped while the run was unfinished. Retry.
  - `quality_failed`: the recording is too dark, short or silent, for example. The message says what to fix.
  - `failed`: any other failure; the message gives the reason.
- `videoUrl`: the processed recording (H.264/AAC MP4) once the job has made one; until then, the uploaded original.
- `result`: the pipeline's `result.json` (described below), set once the run is completed or quality-failed.
- The fields after `rubric` are bookkeeping, for the curious.

The video URL and any other `/media/...` path is relative to the service, so a page on another origin puts the API's
base URL in front.

### The result

`result` is written by the pipeline (`pipeline.py`). The parts a reader needs:

- `outcome`: `analysed` or `quality_failed`.
- `findings[]`, one per rubric criterion, with these keys:
  - `criterionKey` and `outcome` (`performed`, `not_performed` or `not_assessable`);
  - `uncertain` (shown as "unsure") and `reason`, which says why in plain words;
  - `evidence[]`: `{startS, endS, modality, note}`, the moments to watch;
  - for checklist items, `shownBy` with `done` (seen done) and `explained` (heard said);
  - `flags`, plus optional `view`, `order` and `check`: answers to "what exactly was seen, in full view, what
    contradicts it, is it enough".
- `quality`: `{passed, message, checks: [{key, passed, value, threshold, message}]}`.
- `transcript`: `{attribution, utterances: [{startS, endS, text, speaker, english?}]}` or null.
- `steps[]`: `{stepKey, status, startS, endS, note, rechecked}`: where each step was found.
- `feedback[]`: the rubric's feedback line per criterion, critical misses first.
- `models` (which models answered, or why one did not), `warnings`, `usage` (tokens per model call) and `timings`.

## How a run is processed

A run is a job of the same pipeline the raw API runs (`run_tracked_job` around `run_attempt`), one at a time per
process (`CLINICAL_SKILLS_MAX_CONCURRENT_JOBS`). The app builds the job request the way the system this pipeline comes
from built it for a learner's own practice recording, whose AI results go straight to the learner:

| Field | Value | Why |
| --- | --- | --- |
| `lane` | `practice` | Someone checking their own practice video. |
| `subject` | `real_student` | A real person's recording, not a staged or public one. Any configured model may process it. |
| `analysis` | `full` | Run the AI passes, not only prepare the video. |
| `failOnModelOutage` | `true` | The person sees the AI's answers directly. When a model cannot be reached, the run fails with `model_unavailable` rather than handing back items no model looked at. Retry it later. |
| `deleteOriginal` | `false` | The uploaded video is kept next to the processed one (personal use; deleting the run removes both). It also lets a retry start from the original. |
| `learnerAudioChannel` | `null` | A phone or laptop recording has no separate clip-on microphone, so who said each line is worked out from what was said. |
| `attemptCode` | `null` | There are no printed attempt cards (QR codes) here, so the card check is skipped. |
| `qcprPath` | none | No mannequin feedback export. |
| `organizationId` | `""` | Not used. |
| `storage` | container `clinical-skills`, recording `runs/<id>/upload/original.<ext>`, outputs `runs/<id>/processed/` | |

Retrying stays manual: the original system retried model outages on a timer, and here a person presses Retry. When the
service starts, runs it left queued or processing are marked `failed` with `interrupted`. A run started by a
`skillvideo check` that is still working is left alone. A run whose process has exited shows as `interrupted` the next
time it is read. Cancelling a run that another process (the command line) is working on takes effect when that
process reaches its next stage.

Files:

```
data/
  skills/<key>.json
  runs/<id>.json
  media/clinical-skills/runs/<id>/
    upload/original.mp4|mov|webm     the video as uploaded (kept)
    processed/recording.mp4          H.264/AAC, the one the web app plays
    processed/result.json            the pipeline's result
```

## Raw pipeline API

The job API the app layer is built on stays available under `/api/v1/clinical-skills/` (also without login), for
scripts that manage their own files in the media folder:

- `POST /jobs`: start a job (`AttemptJobRequest`), answers 202 with `{jobId}`.
- `GET /jobs/{id}`: poll the job; `resultPath` is set once it has completed.
- `POST /jobs/{id}/cancel`: stop the job.
- `POST /clips`: cut evidence clips from a processed recording.
- `POST /rubrics/validate`: check a rubric and get its content hash.
- `POST /rubrics/from-checklist`: read a checklist file (base64) into rubrics.
- `POST /feedback/draft`: draft feedback from a rubric and findings.
- `POST /competencies/check`: check that competency codes describe the skills they are mapped to.
- `GET /rubric-templates`, `GET /rubric-templates/{name}`: the bundled rubrics.

Job statuses are kept in memory, so after a restart an old job id answers 404. The app's runs do not depend on this:
they are files.

## How the pipeline works

- **Checklists become rubrics** (`checklist.py`). The text is taken from the file; a scan or a photo goes to the model
  as an image. A first call lists the separate checklists in the file (at most 8). Then each checklist is read on its
  own into steps a camera can show. For each item the model writes the question for the vision pass, what counts as
  done, example phrases and feedback lines, and how the item is shown in a skill lab (`shownBy`). Items nothing done
  or said can show (such as notes written afterwards) come back as warnings, not checks.
- **Explaining is not doing.** `shownBy` decides the evidence an item needs:
  - `doing` must be seen done;
  - `saying` must be heard, in its step's time;
  - `explaining` (what a mannequin cannot show) counts when it is explained at any time;
  - `doing_and_explaining` needs both.
- **The video** (`pipeline.py`). It is normalised to H.264/AAC and checked for quality: length, resolution, frame
  rate, light and sound level. A recording that fails gets `quality_failed` with what to fix. Otherwise the speech is
  transcribed and matched to the spoken items by meaning. A first vision pass finds each step in time, then each step
  is inspected three times. A step not found at first is looked for again over the whole recording, when the
  recording is at most 5 minutes long. Rules in code (`fusion.py`) then combine what was seen, heard and measured
  into each item's outcome. The rules mark an outcome unsure when, for example, the inspections disagree or only
  someone else said the words.
- **Who spoke.** With no separate microphone channel, the speech-matching call also says who said each line (the
  learner or someone else). A line it cannot place still counts for the learner, but unsure.
- **When a model cannot be reached.** A call that hits a temporary error is tried up to three times in all. After that the run fails with
  `model_unavailable` (see `failOnModelOutage` above).
- **Feedback drafts** (`feedback_draft.py`). Tips of at most 45 words for each item missed or not assessable, and a
  short summary. They are grounded in the rubric and the findings only, with no invented observations or numbers.
  The rubric's own lines are used when there is no model.

The model's answers are checked by code wherever it can: times are read as `MM:SS.s` and kept inside the recording,
and evidence must point at a moment in the video before an item counts as performed. The bundled rubrics in
`src/skillvideo_ai/rubrics/` are drafts.

## Privacy

Videos, transcripts and results stay in `data/` on this machine. To analyse a video, its frames, audio and
transcript, and the checklist, are sent to the configured model provider: the Gemini API by default, or your own
server with `selfhosted:`. Faces are not blurred. There is no login, so keep the service on `127.0.0.1`.
`skillvideo serve --host` warns when you bind it to another address.

## Evaluation

`evaluation/metrics.py` has agreement measures: kappa, Gwet's AC1, Wilson intervals, word error rate and run
consistency. `evaluation/harness.py` runs the first vision pass on the public PSKUS hand-washing dataset:

```sh
uv run python -m skillvideo_ai.evaluation.harness --data /path/to/PSKUS --limit 20 --out report.json
```

## Code

```
src/skillvideo_ai/
  main.py          the FastAPI app: app API, media, raw pipeline API, web app
  app_api.py       the app API routes and /health, /media
  workspace.py     skills and runs as JSON files; builds and runs the jobs
  cli.py           the skillvideo command; report.py writes its summary and report.md
  api.py, models.py, status.py    the raw pipeline API, its models and the in-memory job statuses
  pipeline.py      the job: media, quality, speech, vision, fusion, result.json
  checklist.py, rubric.py, prompts.py, adapters.py, fusion.py, feedback.py, feedback_draft.py, ...
  settings.py, config.py, storage.py
tests/             pipeline tests, app layer (test_app.py) and command line (test_cli.py)
```
