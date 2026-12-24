# Walkthrough

This walkthrough starts from a fresh clone. It covers setting up, checking the sample IV cannulation video in the web
app, reading the result, and running the same check from the command line and the API.

The screenshots and output come from real checks of the sample, made on 23 December 2026 with
`google:gemini-3.5-flash`.

## 1. Set up

You need macOS or Linux with [uv](https://docs.astral.sh/uv/), Node.js 20 or newer and ffmpeg, plus a Gemini API key.
On macOS:

```bash
brew install uv node ffmpeg
```

Get your own key at <https://aistudio.google.com/apikey>: the repository doesn't include one. A key is free, with
rate limits.

Clone the repository and run the setup script:

```bash
git clone https://github.com/daarisameen/Skill-Based-Video-Assessment---AI.git skill-video-assessment
cd skill-video-assessment
scripts/setup.sh
```

`setup.sh` does four things, and it is safe to run again:

- checks the tools;
- installs the AI service in `ai/` (Python 3.12, through uv);
- installs the web app in `web/` (npm);
- creates `.env` from `.env.example`.

Open `.env` and put your key after `GOOGLE_API_KEY=`:

```bash
GOOGLE_API_KEY=your-key-here
```

Leave the commented-out model lines as they are: a model setting left empty switches that part of the AI off. `.env` is
gitignored, so the key stays on your machine. More on the key, including how to use it without a file:
[Add your own Gemini API key](../README.md#add-your-own-gemini-api-key).

## 2. Start it

```bash
scripts/dev.sh
```

This starts the AI service on <http://127.0.0.1:8180> and the web app on <http://localhost:5180>. Open the web app. The
header shows **AI ready** when the key works.

![The home page, with AI ready in the header](walkthrough/01-home.png)

If the header shows **AI not ready**, a banner says what is missing, usually the key or ffmpeg. Fix it and press
**Check again**. You don't need to restart: the service reads `.env` again whenever the file changes.

Ctrl+C in the terminal stops both. To run one process instead, use `scripts/start.sh`. It builds the web app, then the
AI service serves the app and the API on <http://127.0.0.1:8180>.

## 3. Get the sample video

```bash
scripts/get-sample-video.sh
```

The script downloads a public-domain U.S. Navy training video from Wikimedia Commons (about 100 MB, once). It cuts the
IV cannulation part into `data/samples/iv-cannulation-demo.mp4`: 5 min 36 s, 720p, about 30 MB. The matching checklist
is [`samples/checklists/iv-cannulation-arm-trainer.md`](../samples/checklists/iv-cannulation-arm-trainer.md). The video's
source and licence are in [samples/README.md](../samples/README.md).

The video is a teaching demo, not a skill-lab exam. The instructor talks viewers through several steps instead of
doing them, so some items come out "not performed". That makes it a good sample for seeing how the results read.

## 4. Check a video

### Choose the checklist

Press **Check a video**. Under **1 The checklist**, keep **Upload a checklist**, press **Choose checklist** and pick
`samples/checklists/iv-cannulation-arm-trainer.md`.

![The Check a video page before anything is chosen](walkthrough/02-new-check.png)

A checklist can be a PDF, Word, Excel or text file, or a photo of a printed one. The other two tabs skip the reading:

- **Saved skill** uses a checklist you uploaded before.
- **Template** uses a bundled rubric: WHO hand hygiene or adult basic life support.

**Add context files** is optional. Files such as a session plan help the AI understand the checklist, but the items
always come from the checklist itself.

The AI reads the checklist. For the sample it took about 35 seconds.

![The AI reading the checklist](walkthrough/03-reading-checklist.png)

### Check what it read

The checklist has 17 lines, and the AI made 16 items to check: 12 to do, 2 to say, and 2 to do and explain. It set the
17th line aside, "Records the date, site and cannula size", because a video cannot show it. Press **Show the items** to
see them all.

![The items read from the checklist, with icons for do, say, and do and explain, and two items marked Critical](walkthrough/04-checklist-read.png)

| Icon | Kind | What counts |
| --- | --- | --- |
| Hand | **Do it** | It has to be seen in the video. Explaining it does not count as doing it. |
| Speech bubble | **Say it** | It has to be heard. |
| Hand and light bulb | **Do and explain** | Done on the mannequin, with the part a mannequin cannot show said aloud. An example is checking that the tourniquet doesn't stop the pulse. |

**Critical** marks the items that the checklist calls critical, essential, mandatory or a fail point. Disposing of
needles, other sharps and clinical waste is always critical. The sample checklist marks no item as critical, so its
two critical items are the disposal steps. A missed critical item is shown at the top of the result.

### Choose the video

Under **2 The video**, press **Choose video**, or drop the file on the box. Pick `data/samples/iv-cannulation-demo.mp4`.
The video plays in the page, so you can make sure it is the right one. **Camera setup tips** explains how to film a
skill so that the AI can see it.

![Both files chosen, ready to check](walkthrough/05-video-chosen.png)

This screenshot was taken on a second upload of the same checklist, so it says the checklist was not read again. A file
is read only once; after that, the saved reading is used.

Press **Check the video**.

### Wait for the result

The video uploads, then the run page shows each stage as it goes:

1. Preparing the recording
2. Checking recording quality
3. Transcribing speech
4. Matching what was said to the checklist
5. Finding the steps
6. Inspecting each step
7. Scoring the criteria

The sample took about 2¼ minutes. You can leave the page: the result will be waiting under **Recent checks** on the
home page. **Stop** cancels the check.

![The run page while the video is being checked](walkthrough/06-processing.png)

## 5. Read the result

### The summary

![The result: 10 performed, 6 not performed, 0 not assessable, 4 AI unsure, 1 critical item missed](walkthrough/07-results-summary.png)

- **The counts.** Across the top: 10 items performed, 6 not performed, none that could not be assessed, 4 where the
  AI was unsure, and 1 critical item missed.
- **The yellow bar.** It names the missed critical item. Click the name to go to that item.
- **Left side.** The video, and the steps the AI found in it with their times. Click a time to play that step.
- **Right side.** Every checklist item with its result. **Needs a look** narrows the list to the items worth checking
  yourself:
  - not performed;
  - not assessable;
  - the AI unsure;
  - a human check advised;
  - done out of order.

Each item shows:

- **Its kind and result.** The kind is **Do it**, **Say it** or **Do and explain**. The result is a label such as
  **Done and explained**, **Explained, not done** or **Said (unsure)**.
- **How the AI decided.** One line on the result, with the reasoning.
- **The evidence.** **Heard**, with the time and the words, and **Seen**, with the time.
- **Evidence check.** It covers:
  - what was observed;
  - whether it was fully visible;
  - whether anything points the other way;
  - whether the evidence is enough;
  - whether a person should check it.

### A critical item that was explained, not done

![Puts the needle straight into the sharps bin: Critical, Explained, not done](walkthrough/08-critical-item.png)

**Heard.** At 1:53–2:04 the AI heard the instructor say "You're going to pull your needle out and throw it in the
sharps".

**Seen.** All three of the AI's looks at that step found it not done. What it saw at 2:11–2:25 was the needle laid down
on the absorbent pad, not put in the sharps bin.

**Result.** Explaining an action never counts as doing it, so the item is **not performed**. The item is critical, so it
also appears in the yellow bar, and it is marked **Check it yourself**.

### Jump to the evidence

Click an evidence time to play the video from that moment. Here, clicking **Seen 2:11–2:25** moved the video to that
moment, so you can watch where the needle goes yourself.

![The video at 2:12, after clicking the Seen 2:11–2:25 evidence time](walkthrough/09-evidence-seek.png)

### What was said

**What was said**, below the items, is the transcript with times. Click a time to play the video from there. When the
AI can tell who spoke, a line starts with **Learner** (the person being checked) or **Someone else**. In the sample, all
the speech is the instructor's, so every line is labelled **Learner**.

![The transcript, with times](walkthrough/10-transcript.png)

### Draft feedback with AI

Under **Feedback**, press **Draft feedback with AI**. Within a few seconds it writes a short summary and a tip for each
item that was missed or only partly done. **Copy** puts the text on the clipboard. **Draft again** writes a new version.

![Feedback drafted by the AI](walkthrough/11-feedback-draft.png)

Read the draft against the video before you use it. For example, it says the gloves were not put on. The clip starts
with the gloves already on: the instructor says "as you can see I've already donned my BSI", meaning the gloves. So the
AI is right that nobody is seen putting gloves on, but whether that counts is your call. The evidence times are there so you can make it.

## 6. Skills

Every checklist you upload becomes a **skill**. You can check more videos against it without reading the checklist
again: choose it on the **Saved skill** tab of **Check a video**. The **Skills** page lists every skill.

![The Skills page](walkthrough/12-skills.png)

A skill's page lists each item with what the AI looks or listens for, and which item must come after which. It also
shows anything that was set aside. **Delete** removes the skill.

![The page of the IV cannulation skill](walkthrough/13-skill-detail.png)

The home page lists the check under **Recent checks**.

![The home page, with the finished check](walkthrough/14-home-recent.png)

## 7. From the command line

The `skillvideo` command runs the same check in the terminal, without the web app. Run it from `ai/`:

```bash
cd ai
uv run skillvideo check --checklist ../samples/checklists/iv-cannulation-arm-trainer.md \
    --video ../data/samples/iv-cannulation-demo.mp4 --out ../data/report
```

This is its output for the sample, with some items left out:

```text
Reading the checklist iv-cannulation-arm-trainer.md
Skill: Peripheral IV Cannulation (Arm Trainer) (16 items, read before; key checklist-4665432191800665)
  Note: Not checked, because a video cannot show it: Records the date, site and cannula size.
Checking iv-cannulation-demo.mp4 (28.8 MB) against 'Peripheral IV Cannulation (Arm Trainer)' as run b77ea955543d4683b05e0649b4b1ccf1
  [0:00] Waiting for a free worker
  [0:00] Downloading the recording
  [0:00] Preparing the recording
  [0:15] Checking recording quality
  [0:20] Measuring
  [0:20] Transcribing speech
  [0:45] Matching what was said to the checklist
  [1:08] Finding the steps
  [1:42] Inspecting each step
  [2:26] Scoring the criteria

Result: Completed in 2 min 27 s
Skill: Peripheral IV Cannulation (Arm Trainer) (16 items: 9 performed, 6 not performed, 1 not assessable; 3 unsure)

 ✓  1. Introduces self and confirms the patient's identity         Performed, unsure                3:52-4:09
       Heard "Again, you're going to introduce yourself, you're going to verify your patient with two patient identifiers, explain your procedure, answer any question…
 ✗  3. Cleans hands (hand rub or washing)                          Not performed                    0:00-0:26, 3:15-3:19, 3:52-4:09 (+1 more)
       Explained, but not seen done: explaining an action is not doing it. Seen: 3 of 3 inspections: not performed. Heard: Heard "doff your BSI, perform hand hygiene,…
 ✓ 10. Inserts the cannula bevel up at a shallow angle             Performed                        1:21-1:26
       Done and explained. Seen: 3 of 3 inspections: performed. Heard: Heard "So again, we're going to take our cap off, throw that in the trash. We're going to ensur…
 ? 13. Puts the needle straight into the sharps bin                Not assessable, unsure, critical 2:01-2:05
       Explained, but the video did not show whether it was done. Seen: 2 of 3 inspections: not assessable; 1 found it not done. Heard: Heard "You're going to pull yo…
 ✗ 16. Disposes of other waste in the right bin, removes gloves…   Not performed, critical          3:03-3:19, 3:12-3:29, 5:17-5:32
       Explained, but not seen done: explaining an action is not doing it. Seen: 3 of 3 inspections: not performed. Heard: Heard "So, this is where you're going to go…

Critical items not performed: 16. Disposes of other waste in the right bin, removes gloves and cleans hands

Models: Vision: google:gemini-3.5-flash; Speech: google:gemini-3.5-flash

Wrote result.json and report.md to ../data/report
Saved as run b77ea955543d4683b05e0649b4b1ccf1: open /runs/b77ea955543d4683b05e0649b4b1ccf1 in the web app.
```

- **What `--out` writes.** `result.json` is the full result. `report.md` is a short report with a table of the items.
- **Saving.** The skill and the run are saved like the web app's, so this check shows in the web app too.
- **Other forms.** `uv run skillvideo check --template hand-hygiene-who.v1 --video my-video.mp4` checks against a bundled
  rubric, and `uv run skillvideo templates` lists the rubrics.

### The two checks did not agree

This check and the web app's check looked at the same video, and they disagree on both critical items:

| Item | Web app check | Command-line check |
| --- | --- | --- |
| 13. Puts the needle straight into the sharps bin | Not performed: 3 of 3 looks saw it not done | Not assessable, unsure: 2 of 3 looks couldn't tell, 1 saw it not done |
| 16. Disposes of other waste, removes gloves, cleans hands | Performed, unsure: 2 of 3 looks saw it done, 1 did not | Not performed: 3 of 3 looks saw it not done |
| Totals | 10 performed, 6 not, 0 not assessable, 4 unsure | 9 performed, 6 not, 1 not assessable, 3 unsure |

A model's answers vary from one check to the next, most of all where the video is hard to read. The three looks at
each step are there to catch this: when they disagree, the item is marked unsure. Treat anything unsure or critical as
a moment to check in the video yourself.

## 8. From the API

While the service runs, its API docs are at <http://127.0.0.1:8180/docs>. A check from the repository root:

```bash
# Is the AI ready?
curl -s http://127.0.0.1:8180/health

# Read a checklist into skills; each skill in the answer has a "key"
curl -s -F file=@samples/checklists/iv-cannulation-arm-trainer.md http://127.0.0.1:8180/api/skills/from-checklist

# Check a video against a skill; the answer has the run's "id"
curl -s -F skillKey=checklist-4665432191800665 -F video=@data/samples/iv-cannulation-demo.mp4 http://127.0.0.1:8180/api/runs

# The run: its status, and the result once it is completed
curl -s http://127.0.0.1:8180/api/runs/<id>
```

Use your own skill key: it comes from the checklist file. Every call is listed in the [README](../README.md#http-api),
and the result format is in [ai/README.md](../ai/README.md).

## 9. If something goes wrong

| What you see | What to do |
| --- | --- |
| `setup.sh`: Missing: uv, node, npm, ffmpeg or ffprobe | Install it (`brew install uv node ffmpeg` on macOS), then run `scripts/setup.sh` again. |
| `setup.sh`: Node.js is too old | Install Node.js 20 or newer. |
| **AI not ready**: GOOGLE_API_KEY is not set | Put your key in `.env`, then press **Check again**. |
| **AI not ready**: ffmpeg and ffprobe are not installed | Install ffmpeg, then press **Check again**. |
| A check fails with "No AI model was available" | The key is wrong or out of quota. Fix `.env`, then press **Retry** on the run. |
| A check is slow, or fails on a rate limit | Free keys have rate limits. Wait a minute, then press **Retry**. Only one video is checked at a time. |
| `scripts/dev.sh` says a port is in use | Something else is using port 8180 or 5180. Find it with `lsof -i :8180` (or `:5180`) and stop it. |
| The video is over 380 MB | Make a smaller copy: `ffmpeg -i in.mov -vf scale=-2:720 -c:v libx264 -crf 26 -c:a aac out.mp4` |

## 10. Where things are kept

Everything is in `data/` at the repository root, which is gitignored:

| Folder | What's in it |
| --- | --- |
| `data/skills/` | The skills read from your checklists |
| `data/runs/` | One record per check: its skill, status and stage |
| `data/media/clinical-skills/runs/<id>/` | Each check's files. `upload/` holds the video as uploaded. `processed/` holds the converted `recording.mp4` the AI looked at, and `result.json`. |
| `data/samples/` | The sample video |

Delete a check or a skill in the web app. To start again from nothing, stop the service and delete `data/`.

How the checks work, step by step: [ARCHITECTURE.md](ARCHITECTURE.md).
