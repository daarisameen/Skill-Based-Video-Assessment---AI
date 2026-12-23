# web: Skill Video Assessment UI

A small single-user web app for the AI service in `../ai`. There is no login. You upload a checklist (or pick a saved skill
or a bundled template), add a video, and see the AI's check item by item. Each item shows its evidence times, which play the
video from that moment.

Stack: React 18, Vite 6, TypeScript, Tailwind CSS 3, react-router 7, lucide-react. Node 20 or later.

## Run it

The UI talks to the AI service's app API. Start the service first (see `../ai/README.md`); by default it runs on
http://localhost:8180.

```bash
cd web
npm ci            # or: npm install
npm run dev       # http://localhost:5180, talks to http://localhost:8180
```

The service allows calls from `http://localhost:5180` (its `WEB_ORIGIN` setting). Open the UI at `localhost`, not
`127.0.0.1`, or the browser blocks the calls.

To run the UI and the API as one process, build the UI once. The service serves `web/dist` at http://localhost:8180:

```bash
npm run build     # type-checks, then writes web/dist
```

`npm run preview` serves the build on port 5180 and forwards `/api`, `/health` and `/media` to the service. Set
`SERVICE_URL` to forward them somewhere other than http://localhost:8180.

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `VITE_API_BASE_URL` | dev server: `http://localhost:8180`; build: the page's own origin | Where the app API runs. Set it in `web/.env` (see `.env.example`) only when the service runs somewhere else. A build fixes the value at build time. |

## Pages

| Page | What it shows | API calls |
| --- | --- | --- |
| `/` | Banner when the AI is not ready. "Check a video", recent checks (refreshed while one is running) and skills. | `GET /health`, `GET /api/runs`, `GET /api/skills` |
| `/new` | 1. The checklist: upload a file (+ optional context files), pick a saved skill, or use a template. A file with several checklists asks which one the video shows. 2. The video: drag and drop or choose a file, with an upload progress bar. | `POST /api/skills/from-checklist`, `GET /api/skills`, `GET /api/skills/{key}`, `GET /api/templates`, `POST /api/skills/from-template`, `POST /api/runs` |
| `/runs/:id` | Progress while queued or processing (refreshed every 3 s). Then the results: video, summary counts, items with outcome, sure or unsure, done vs explained, critical items, evidence times, evidence check, steps found, quality and AI notes, transcript. Also "Draft feedback with AI", Check again, Stop and Delete. | `GET /api/runs/{id}`, `POST /api/runs/{id}/feedback-draft`, `POST /api/runs/{id}/retry`, `POST /api/runs/{id}/cancel`, `DELETE /api/runs/{id}`, `GET /media/...` |
| `/skills`, `/skills/:key` | Skills, then one skill's checklist items: how each is shown, critical flags, what the AI looks and listens for, camera tips. Delete. | `GET /api/skills`, `GET /api/skills/{key}`, `DELETE /api/skills/{key}` |

The header shows whether the AI is ready (`GET /health`, every 30 s).

## Checks

```bash
npm run typecheck   # tsc --noEmit
npm run lint        # eslint src
npm run build
```

## Layout

```
src/
  api/          types.ts (app API + result.json shapes), client.ts (fetch, upload progress, errors), index.ts (calls)
  app/          Layout (header), HealthContext (AI status), ToastProvider
  components/   presentation (pills, cards, formatting), ChecklistItems, FilePickers, AiNotReadyBanner
  components/run/  RunResult, ItemCard, VideoPanel, TranscriptPanel, FeedbackDraftCard, resultModel
  pages/        HomePage, NewCheckPage, RunPage, SkillsPage, SkillPage, NotFoundPage
  shared/       Button, Badge, LoadingSpinner, ToggleButtonGroup, RadioButton, ConfirmationModal, toast and download helpers
```

The result view reads the pipeline's `result.json` (the run's `result`) together with the skill's rubric (the run's
`rubric`). Items follow the rubric's order. Each one is joined by key with its finding and feedback line, so an older or
partial result still shows what it has.

There is no in-browser recorder: record the video with any camera app, then upload the file.
