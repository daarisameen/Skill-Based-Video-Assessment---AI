# Skill Video Assessment

Check a video of a clinical skill against its checklist with AI: item by item, with the moments in the video that show
each one.

- **Checklist in.** Upload a checklist as a PDF, Word (.docx), Excel (.xlsx), text file or photo. A language model reads
  it into checkable items. A file with several checklists becomes several skills; you pick the one the video shows.
- **Video in.** Upload a recording of someone performing the skill (MP4, MOV or WebM, up to 380 MB).
- **Results out.** The AI watches the video and listens to what is said. Plain code rules then mark each item
  **performed**, **not performed** or **not assessable**, sure or unsure. Each result says whether the item was done or
  only explained, and gives evidence times that play the video from that moment. You also get the transcript and
  quality warnings. Feedback comes from the checklist's own lines, and **Draft feedback with AI** writes short tips.

You can use it from a small web app (no login), from the command line (`skillvideo check`) or through the HTTP API.
Everything runs on your machine and is kept in `data/`. Only what a model has to see goes to the model provider: the
Gemini API by default, or Vertex AI, a self-hosted vision model or local Whisper.

**Walkthrough with screenshots:** [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) · **How it works:**
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

![A finished check: the counts, the missed critical item, the video, and each checklist item with its evidence](docs/walkthrough/07-results-summary.png)

## Set up

You need:

| Tool | Why | macOS |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Installs Python 3.12 and the AI service's packages | `brew install uv` |
| [Node.js](https://nodejs.org) 20 or newer | Builds and serves the web app | `brew install node` |
| [ffmpeg](https://ffmpeg.org) (with ffprobe) | Reads and converts videos | `brew install ffmpeg` |
| Your own Gemini API key | Reads checklists and analyses videos | Free at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |

Then:

```bash
git clone https://github.com/daarisameen/skill-video-assessment.git
cd skill-video-assessment
scripts/setup.sh      # checks the tools, installs ai/ and web/, creates .env
```

### Add your own Gemini API key

The repository doesn't include a key. Everyone who runs it uses their own.

1. Open [aistudio.google.com/apikey](https://aistudio.google.com/apikey), sign in with a Google account and create an
   API key. Copy it.
2. Open `.env` in the repository root. `scripts/setup.sh` created it; if it is missing, run `cp .env.example .env`.
3. Put your key after `GOOGLE_API_KEY=`, on one line, with no quotes or spaces:

   ```bash
   GOOGLE_API_KEY=paste-your-key-here
   ```

4. Save the file. The service reads `.env` again when it changes, so you don't need to restart anything. Once the app
   is running (next section), the header shows **AI ready**. You can also check it from the terminal:
   `curl -s http://127.0.0.1:8180/health` shows `"ready":true`.

Keep the key to yourself:

- `.env` is gitignored, so `git` won't commit it. Never put the key in any other file in the repository.
- The key is sent only to Google's Gemini API.
- Every check uses your key's quota. A free key has rate limits, and a key with billing turned on is charged for what
  it uses.

To use a key without writing it to a file, set it for one run: `GOOGLE_API_KEY=your-key scripts/dev.sh`. A variable set
like this takes priority over `.env`.

To use Vertex AI or a self-hosted model instead of the Gemini API, see [Configure](#configure).

## Run

```bash
scripts/dev.sh        # AI service on http://127.0.0.1:8180, web app on http://localhost:5180
```

Open <http://localhost:5180>. The header shows **AI ready** once the key works. Ctrl+C stops both.

To run a single process instead, use `scripts/start.sh`. It builds the web app, and the AI service then serves it and the
API on <http://127.0.0.1:8180>.

### Try it with the sample

```bash
scripts/get-sample-video.sh   # downloads a public-domain IV cannulation demo, cuts it to data/samples/iv-cannulation-demo.mp4
```

In the web app, choose **Check a video**. Upload [`samples/checklists/iv-cannulation-arm-trainer.md`](samples/checklists/iv-cannulation-arm-trainer.md)
as the checklist, then `data/samples/iv-cannulation-demo.mp4` as the video. The 5.5-minute sample takes a few minutes
to analyse. See [samples/README.md](samples/README.md) for the video's source and licence.

### Command line

```bash
cd ai
uv run skillvideo check --checklist ../samples/checklists/iv-cannulation-arm-trainer.md \
    --video ../data/samples/iv-cannulation-demo.mp4 --out ../data/report
uv run skillvideo check --template hand-hygiene-who.v1 --video my-hand-wash.mp4
uv run skillvideo templates
```

`check` prints the result item by item. With `--out`, it also writes `result.json` and a short `report.md`. The skill and
the run are saved like the web app's, so they show there too.

### HTTP API

The API docs are at <http://127.0.0.1:8180/docs> while the service runs. The app API:

| Call | What it does |
| --- | --- |
| `GET /health` | Whether the AI is ready, and what to set if not |
| `POST /api/skills/from-checklist` | Read a checklist file (+ up to 5 context files) into skills |
| `POST /api/skills/from-template`, `GET /api/templates` | Use a bundled rubric (WHO hand hygiene, adult BLS) |
| `GET /api/skills`, `GET /api/skills/{key}`, `DELETE ...` | Saved skills |
| `POST /api/runs` | Check a video (`skillKey` + `video`) |
| `GET /api/runs`, `GET /api/runs/{id}`, `POST .../retry`, `POST .../cancel`, `DELETE ...` | Runs and their results |
| `POST /api/runs/{id}/feedback-draft` | Draft feedback with AI |
| `GET /media/...` | The videos (with range requests) |

The details, the result format and the raw pipeline API (`/api/v1/clinical-skills/...`) are in
[ai/README.md](ai/README.md).

## Configure

Everything is set in `.env` at the repository root. The main setting is `GOOGLE_API_KEY`. Others:

| Setting | Default | |
| --- | --- | --- |
| `CLINICAL_SKILLS_VISION_MODEL` | `google:gemini-3.5-flash` | Vision passes; the same model reads checklists and matches speech. Also `vertex:<model>`, `selfhosted:<model>`, `none`. |
| `CLINICAL_SKILLS_SPEECH_MODEL` | `google:gemini-3.5-flash` | Transcription. Also `whisper:<size>` (local) or `none`. |
| `DATA_DIR` | `data` | Skills, runs and videos. |
| `CLINICAL_SKILLS_MAX_CONCURRENT_JOBS` | `1` | Videos processed at the same time. |

[`ai/.env.example`](ai/.env.example) lists every setting, including Vertex AI and self-hosted models.
[`web/.env.example`](web/.env.example) shows how to point the web app at a service elsewhere.

## Project layout

```
ai/         Python 3.12 FastAPI service + skillvideo command: the pipeline, the app API, the tests
  src/skillvideo_ai/   pipeline.py, checklist.py, fusion.py, adapters.py (models), workspace.py (skills, runs), ...
web/        React + Vite + Tailwind web app (no login)
scripts/    setup.sh, dev.sh, start.sh, get-sample-video.sh
samples/    a sample checklist and where the sample video comes from
docs/       WALKTHROUGH.md (with screenshots), ARCHITECTURE.md
data/       created at run time, gitignored: skills/, runs/, media/
```

## Tests

```bash
cd ai && uv run pytest -q && uv run ruff check           # no network or keys needed
cd web && npm run typecheck && npm run lint && npm run build
```

## Good to know

- **Local use only.** There is no login. The service listens on `127.0.0.1`; don't expose it to a network.
- **Privacy.** Videos, transcripts and results stay in `data/`. To analyse a video, its frames, its audio and the
  checklist are sent to the model provider you configure. Faces are not blurred.
- **AI results are a guide, not a grade.** Each item points at the moments in the video it is based on, so you can check
  them. "Unsure" marks the ones most worth checking. Two checks of the same video can differ, mostly on items that are
  hard to see: the [walkthrough](docs/WALKTHROUGH.md#the-two-checks-did-not-agree) shows an example.
- **Time and cost.** Each video takes several model calls per checklist step, and one video is processed at a time. A
  free Gemini key has rate limits, so long videos can take a while.
- The bundled rubrics (WHO hand hygiene, adult basic life support) are drafts for someone qualified to confirm.
