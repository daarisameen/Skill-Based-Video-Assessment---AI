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

**Walkthrough with screenshots:** [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) · **How the AI pipeline works:**
[below](#how-the-ai-pipeline-works) · **The parts and diagrams:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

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
git clone https://github.com/daarisameen/Skill-Based-Video-Assessment---AI.git skill-video-assessment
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

## How the AI pipeline works

The models only **describe** what they see and hear, with times. They never grade. Plain code turns their descriptions
into a result for each item, using the rules below, so the same descriptions always give the same result. No model is
trained or fine-tuned: they are used as they come, with versioned prompts in
[`ai/src/skillvideo_ai/prompts.py`](ai/src/skillvideo_ai/prompts.py).

```mermaid
flowchart TD
  file["Checklist file"] --> outline["List the checklists in the file<br/>(language model)"]
  outline --> read["Read each checklist into a rubric<br/>(language model)"]
  read --> skill[("Skill: steps and items")]
  video["Video"] --> prep["Prepare the recording<br/>(ffmpeg)"]
  prep --> gate{"Quality gate"}
  gate -- "fails" --> fix["quality_failed: what to fix"]
  gate -- "passes" --> asr["Transcribe speech<br/>(speech model)"]
  asr --> match["Match what was said to the items<br/>(language model)"]
  match --> passA["Pass A: find each step<br/>(vision model)"]
  passA --> passB["Pass B: inspect each step, 3 times<br/>(vision model)"]
  passB --> rules["Scoring rules in code<br/>(fusion.py)"]
  skill -.-> match
  skill -.-> passA
  skill -.-> passB
  skill -.-> rules
  rules --> result[("result.json")]
```

The numbers below come from checking the sample video (5 min 36 s, 16 items) with `google:gemini-3.5-flash`.

### Reading the checklist (once per file)

1. **Get the text.** Code extracts the text of a PDF, Word, Excel, text, Markdown or CSV file, up to 60,000
   characters. A photo, or a scanned PDF with no text, goes to the model as it is. Context files add up to 30,000
   characters of background.
2. **List the checklists.** One call lists the checklists the file holds, at most 8.
3. **Read each checklist.** One call per checklist, run side by side, turns it into a rubric. The model groups the
   items into steps in the order they are done; a step is a phase a camera can show, such as "Cannula insertion". For
   every item it returns:
   - a short title that keeps the item's meaning;
   - how it is shown: **do it**, **say it**, **explain it** (what a mannequin cannot show) or **do and explain**;
   - for an item to be seen, a yes/no question and what must be visible for it to count;
   - for an item to be said or explained, what to say and 3 to 8 example phrases;
   - whether it is critical: marked so in the checklist, and always for disposing of sharps and clinical waste;
   - which earlier items must come before it, where the order matters (such as gloves after hand hygiene);
   - a feedback line for each outcome;
   - whether a video can show it at all. An item no video can show is set aside and listed as not checked.
4. **Build the rubric.** Code checks the answer (at most 60 items; an item can only come after earlier ones), gives
   each item a key and saves the skill. The same file, with the same context files, is never read twice.

The sample's 17 lines became 16 items in 5 steps, with 1 line set aside. Reading it took about 35 seconds.

### Checking a video (one run)

Each stage shows on the run page and in the command line's output.

| Stage | What happens | Model | The sample |
| --- | --- | --- | --- |
| Waiting for a free worker | One video is checked at a time (`CLINICAL_SKILLS_MAX_CONCURRENT_JOBS`). | – | – |
| Preparing the recording | ffmpeg converts the upload to H.264/AAC MP4 at 30 frames a second, at most 1280 px wide. The upload is kept. Faces are not blurred. | No | – |
| Checking recording quality | Code checks the length (5 s to 15 min for a checklist skill), the size (at least 640 px on the long side and 360 px on the short side), the upload's frame rate (at least 10 a second) and the light (median brightness 45 to 235 out of 255, at most 40% of frames dark). When an item must be heard, it also checks the speech level (above −40 dBFS). A recording that fails stops here with what to fix, before any model call. | No | Passed: 1280×720, 30 fps, brightness 123, −22 dBFS |
| Transcribing speech | The sound, as mono 16 kHz FLAC, goes to the speech model. It returns the lines with start and end times, plus an English version of any other language. An empty transcript is asked for once more. | Speech model | 1 call, 33 lines |
| Matching what was said to the checklist | The language model gets the numbered transcript and the items to say or explain. It answers with the lines that mean what each item asks for, in any wording or language. It also says who said each line: the person doing the skill, or someone else. It only points at lines, so the evidence always quotes the transcript itself. | Language model | 1 call |
| Finding the steps (pass A) | The whole video, without sound and at most 640 px wide, at 2 frames a second. There are at most 600 frames, so a longer video gets fewer frames a second. For each step the model says found (with start and end), absent, or not visible. | Vision model | 1 call: all 5 steps found |
| Inspecting each step (pass B) | Each step's clip, padded by 2 s on each side and without sound, at 10 frames a second (at most 240 frames a clip). For each item the model gives performed, not performed or cannot see, the moment that shows it, how much was in view, and what it saw. There are three separate runs per step, at most 4 calls at once. A step pass A did not find is looked for again over the whole video, when the video is at most 5 minutes long. | Vision model | 15 calls: 5 steps × 3 runs |
| Scoring the criteria | `fusion.py` applies the rules in the next section. Each item also gets the rubric's feedback line for its outcome. The result is saved as `result.json`. | No | 16 results |

For the sample that came to 18 model calls, with about 280,000–290,000 input tokens and 9,000–10,000 output tokens,
mostly for pass B. A check took 2¼ to 2½ minutes. Every call's model, tokens and time are saved in `result.json`
under `usage`.

### How each item is decided

Every item ends as **performed**, **not performed** or **not assessable**, with evidence times and an **unsure** flag.

**What was seen** (pass B):

- The three runs vote. The majority decides. If the runs don't all agree, the item is **unsure**. With no majority,
  it is **not assessable**.
- A "performed" must point at a moment inside the step's clip, give or take 0.5 s. A run that says performed without
  such a moment counts as "could not tell".
- If pass A did not find the step in a video longer than 5 minutes, its items are **not performed** and unsure. In a
  shorter video the whole video is searched again. If the action is found then, the item is unsure too, because the
  two passes disagree.
- If the camera did not show the step, its items are **not assessable**.

**What was heard** (the transcript):

- An item counts as said when a line contains one of its example phrases, or the language model matched a line to it.
- A **say it** item should be said within 5 s of its step. Said at another time, it still counts, but it is unsure.
- Words the learner said count. Words whose speaker is unknown count, but are unsure. Words only someone else said
  don't count.

**How the item is shown** decides how seen and heard combine:

| Shown by | Rule |
| --- | --- |
| Do it | What was seen decides. Explaining it is reported as "Explained, not done", never credited as doing it. |
| Say it | Heard from the learner, in the step's time. |
| Explain it | Explained at any time, or visibly done. The camera not showing it is expected, so that doesn't count against it. |
| Do and explain | Seen done **and** the part a mannequin cannot show explained. One without the other is "not performed". |

The bundled rubrics (hand hygiene, basic life support) use the same seen and heard rules. Their items can also need
both, or be measured: the compression rate comes from the up-and-down motion in the video.

**Then, for every item:**

- **No moment, no credit.** A "performed" that points at no moment in the video becomes **not assessable** and unsure.
- **Critical misses come first.** A critical item that is not performed is shown at the top of the result.
- **Order.** Where the order matters, the time an item was first seen done is compared with the items that should come
  before it. More than 2 s early is **done out of order**.
- **Evidence check.** Code builds it by rule from:
  - what was observed;
  - how much was in view;
  - any evidence that points the other way;
  - whether the evidence is enough: the outcome is decided, not unsure, nothing contradicts it and it was fully in
    view;
  - whether a person should check it: a critical item, not enough evidence, contradicting evidence, or done out of
    order.

### After the result

- **Feedback** comes from the rubric's own lines for each outcome, with no model call. Critical misses come first, then
  other misses, then items not assessable, then items performed.
- **Draft feedback with AI** is one language-model call with the rubric and the findings, never the video or the sound.
  It writes a summary and a tip for each item not performed or not assessable. Code keeps a tip only when it is short,
  says nothing about how the video was checked, and uses no number the data doesn't have. If the call fails, the
  rubric's lines are used, so a draft always comes back.

### Why two checks of the same video can differ

- **Pass B is not deterministic.** It runs with some randomness (temperature 0.5), so its three runs are three separate
  looks.
- **Pass A can move a step.** It runs at temperature 0, but a model still doesn't answer exactly the same way each time.
  In the sample's two checks, pass A found the last step at 2:08–5:04 once and at 3:14–3:28 the other time. Pass B
  therefore looked at different clips, and the two checks disagreed on both critical items. The
  [walkthrough](docs/WALKTHROUGH.md#the-two-checks-did-not-agree) shows the details.
- **The disagreement is shown, not hidden.** The three runs and the unsure flag make it visible. Treat anything unsure
  or critical as a moment to check in the video yourself.

### What goes to the model, and when calls fail

- **What is sent:**
  - the checklist's text, or the photo or scan;
  - the context files' text;
  - the sound, as FLAC;
  - the silent video and step clips;
  - the transcript lines with the items, for matching;
  - for a feedback draft, the rubric and the findings.

  Nothing else leaves your machine.
- **Time limit and retries.** Each call has a 120 s time limit. A rate limit or a temporary error is tried up to three
  times in all, waiting 2 s and then 4 s.
- **Model unreachable.** If a model can't be reached at all (an outage, a rate limit, a refused key), the run fails
  with `model_unavailable` and can be retried, rather than give a result the model had no part in.
- **Unusable answer.** A call that answers with something unusable leaves the items it covers not assessable, with a
  warning.
- **What `result.json` records.** The prompt versions, the settings (3 runs; 2 and 10 frames a second; the 5-minute
  re-check) and every model call.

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
