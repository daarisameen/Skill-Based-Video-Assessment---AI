Skill Video Assessment

# Check a skill video against its checklist with AI, on your own machine

Set it up with your own Gemini API key, start it, and check the sample IV cannulation video. Each step below shows the real screens and output from checks of the sample made on 23 December 2026 with `google:gemini-3.5-flash`.

Get going (macOS)

```
brew install uv node ffmpeg
git clone https://github.com/daarisameen/Skill-Based-Video-Assessment---AI.git skill-video-assessment
cd skill-video-assessment
scripts/setup.sh    # then put your own Gemini key in .env
scripts/dev.sh      # open http://localhost:5180
```

![A finished check: 10 performed, 6 not performed, 0 not assessable, 4 AI unsure, 1 critical item missed, with the video on the left and the checklist items on the right](docs/walkthrough/07-results-summary.png)

[Set up](#setup) [Start](#start) [Sample](#sample) [Check a video](#check) [Read the result](#result) [Skills](#skills) [Command line](#cli) [API](#api) [Problems](#problems) [Files](#files)

## Set up: three tools and your own Gemini key

You need macOS or Linux with uv, Node.js 20 or newer and ffmpeg. Setup takes one script.

Terminal

```
git clone https://github.com/daarisameen/Skill-Based-Video-Assessment---AI.git skill-video-assessment
cd skill-video-assessment
scripts/setup.sh
```

`setup.sh` checks the tools, installs the AI service in `ai/` (Python 3.12, through uv) and the web app in `web/` (npm), and creates `.env` from `.env.example`. It is safe to run again.

### Add your own Gemini API key

The repository doesn't include a key. Everyone who runs it uses their own.

1. Open [aistudio.google.com/apikey](https://aistudio.google.com/apikey), sign in with a Google account and create an API key. Copy it. It is free, with rate limits.
2. Open `.env` in the repository root. `scripts/setup.sh` created it; if it is missing, run `cp .env.example .env`.
3. Put your key after `GOOGLE_API_KEY=`, on one line, with no quotes or spaces: `GOOGLE_API_KEY=paste-your-key-here`
4. Save the file. The service reads `.env` again when it changes, so nothing needs a restart. The app's header then shows **AI ready**, and `curl -s http://127.0.0.1:8180/health` shows `"ready":true`.

Keep the key to yourself:

- `.env` is gitignored, so `git` won't commit it. Never put the key in any other file in the repository.
- The key is sent only to Google's Gemini API.
- Every check uses your key's quota. A key with billing turned on is charged for what it uses.

To use a key without writing it to a file, set it for one run: `GOOGLE_API_KEY=your-key scripts/dev.sh`. A variable set like this takes priority over `.env`. Leave the commented-out model lines in `.env` as they are: a model setting left empty switches that part of the AI off.

## Start it: one command runs both parts

Terminal

```
scripts/dev.sh     # AI service on http://127.0.0.1:8180, web app on http://localhost:5180
```

Open [localhost:5180](http://localhost:5180). The header shows **AI ready** when the key works. If it shows **AI not ready**, a banner says what is missing, usually the key or ffmpeg: fix it and press **Check again**, with no restart.

![The home page, with AI ready in the header, no checks yet and a Check a video button](docs/walkthrough/01-home.png)

Ctrl+C stops both. `scripts/start.sh` runs one process instead: it builds the web app, then the AI service serves the app and the API on `127.0.0.1:8180`.

## Get the sample: a public-domain IV cannulation demo

Terminal

```
scripts/get-sample-video.sh
```

The script downloads a U.S. Navy training video from Wikimedia Commons once (about 100 MB). It cuts the IV cannulation part into `data/samples/iv-cannulation-demo.mp4`: 5 min 36 s, 720p, about 30 MB. The matching checklist is `samples/checklists/iv-cannulation-arm-trainer.md`, a 17-line skill-lab checklist.

The video is a teaching demo, not a skill-lab exam. The instructor talks viewers through several steps instead of doing them, so some items come out "not performed". That makes it a good sample for seeing how the results read.

## Check a video: a checklist, a video, one button

### Choose the checklist

Press **Check a video**. Under **1 The checklist**, keep **Upload a checklist**, press **Choose checklist** and pick the sample checklist. A checklist can be a PDF, Word, Excel or text file, or a photo of a printed one.

**Saved skill** uses a checklist you uploaded before, and **Template** uses a bundled rubric (WHO hand hygiene or adult basic life support): both skip the reading. **Add context files** is optional: files such as a session plan help the AI understand the checklist, but the items always come from the checklist itself.

![The Check a video page before anything is chosen](docs/walkthrough/02-new-check.png)

Nothing chosen yet.

![The AI reading the checklist, with a spinner](docs/walkthrough/03-reading-checklist.png)

The AI reads the checklist. For the sample it took about 35 seconds.

### Check what it read

The checklist has 17 lines, and the AI made 16 items to check: 12 to do, 2 to say, and 2 to do and explain. It set the 17th line aside, "Records the date, site and cannula size", because a video cannot show it. **Show the items** lists them.

![The 16 items read from the checklist in five groups, with icons for do, say, and do and explain, and two items marked Critical](docs/walkthrough/04-checklist-read.png)

| Icon | Kind | What counts |
| --- | --- | --- |
| Hand | **Do it** | It has to be seen in the video. Explaining it does not count as doing it. |
| Speech bubble | **Say it** | It has to be heard. |
| Hand and light bulb | **Do and explain** | Done on the mannequin, with the part a mannequin cannot show said aloud, such as checking that the tourniquet doesn't stop the pulse. |

**Critical** marks the items that the checklist calls critical, essential, mandatory or a fail point. Disposing of needles, other sharps and clinical waste is always critical. The sample checklist marks no item as critical, so its two critical items are the disposal steps. A missed critical item is shown at the top of the result.

### Choose the video

Under **2 The video**, press **Choose video**, or drop the file on the box, and pick `data/samples/iv-cannulation-demo.mp4`. It plays in the page, so you can make sure it is the right one. **Camera setup tips** explains how to film a skill so that the AI can see it. Then press **Check the video**.

![Both files chosen: the checklist with its 16 items and the video with a preview, and the Check the video button](docs/walkthrough/05-video-chosen.png)

Taken on a second upload of the same checklist, so it says the checklist was not read again: a file is read only once.

### Wait about 2½ minutes

The video uploads, then the run page shows each stage as it goes. You can leave the page: the result will be waiting under **Recent checks** on the home page. **Stop** cancels the check.

![The run page while the video is being checked: Checking video, Preparing the recording](docs/walkthrough/06-processing.png)

**Where the time went** in the command-line check of the sample (2 min 27 s in all; the web app's took about 2¼ minutes):

Preparing the recording **15 s**

Checking recording quality **5 s**

Transcribing speech **25 s**

Matching what was said to the checklist **23 s**

Finding the steps **34 s**

Inspecting each step **44 s**

Scoring the criteria **1 s**

## Read the result: every item points at the video

The picture at the top of this page is the finished check. The counts across its top: 10 items performed, 6 not performed, none that could not be assessed, 4 where the AI was unsure, and 1 critical item missed, named in the yellow bar.

- **Left side.** The video, and the steps the AI found in it with their times. Click a time to play that step.
- **Right side.** Every checklist item with its result. **Needs a look** narrows the list to the items worth checking yourself: not performed, not assessable, the AI unsure, a human check advised, or done out of order.
- **Each item** shows its kind and result (such as **Done and explained**, **Explained, not done** or **Said (unsure)**), how the AI decided, the evidence (**Heard** with the time and the words, **Seen** with the time), and an **Evidence check**: what was observed, whether it was fully visible, whether anything points the other way, whether the evidence is enough, and whether a person should check it.

### A critical item that was explained, not done

![Item 13, Puts the needle straight into the sharps bin: Critical, Do it, Explained, not done, with Heard and Seen evidence times and the evidence check](docs/walkthrough/08-critical-item.png)

- **Heard.** At 1:53–2:04 the AI heard the instructor say "You're going to pull your needle out and throw it in the sharps".
- **Seen.** All three of the AI's looks at that step found it not done. What it saw at 2:11–2:25 was the needle laid down on the absorbent pad, not put in the sharps bin.
- **Result.** Explaining an action never counts as doing it, so the item is **not performed**. It is critical, so it is also in the yellow bar, and it is marked **Check it yourself**.

![The video moved to 2:12 after clicking the Seen 2:11–2:25 evidence time](docs/walkthrough/09-evidence-seek.png)

**Jump to the evidence.** Clicking **Seen 2:11–2:25** moved the video to that moment, so you can watch where the needle goes yourself.

![What was said: the transcript with times, every line labelled Learner](docs/walkthrough/10-transcript.png)

**What was said** is the transcript with times; click a time to play from there. When the AI can tell who spoke, a line starts with **Learner** (the person being checked) or **Someone else**. All the sample's speech is the instructor's.

### Draft feedback with AI

Under **Feedback**, press **Draft feedback with AI**. Within a few seconds it writes a short summary and a tip for each item that was missed or only partly done. **Copy** puts it on the clipboard; **Draft again** writes a new version.

![Feedback drafted by the AI: a summary, then a tip for each missed item, starting with the sharps bin](docs/walkthrough/11-feedback-draft.png)

Read the draft against the video before you use it. It says the gloves were not put on. The clip starts with the gloves already on: the instructor says "as you can see I've already donned my BSI", meaning the gloves. So the AI is right that nobody is seen putting gloves on, but whether that counts is your call. The evidence times are there so you can make it.

## Skills: a checklist read once, used again

Every checklist you upload becomes a **skill**. Check more videos against it without reading it again from the **Saved skill** tab of **Check a video**. A skill's page lists each item with what the AI looks or listens for, which item must come after which, and anything set aside. **Delete** removes it.

![The Skills page with one skill: Peripheral IV Cannulation (Arm Trainer), 16 items](docs/walkthrough/12-skills.png)

![The IV cannulation skill page: the item set aside, then each item with Say it or Do it and what the AI listens or looks for](docs/walkthrough/13-skill-detail.png)

The skill's page.

![The home page listing the finished check under Recent checks and the skill under Skills](docs/walkthrough/14-home-recent.png)

The home page lists the check under **Recent checks**.

## From the command line: the same check in the terminal

The `skillvideo` command runs the check without the web app. Run it from `ai/`:

Terminal

```
cd ai
uv run skillvideo check --checklist ../samples/checklists/iv-cannulation-arm-trainer.md \
    --video ../data/samples/iv-cannulation-demo.mp4 --out ../data/report
```

Its output for the sample, with some items left out:

Output

```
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
 ✗  3. Cleans hands (hand rub or washing)                          Not performed                    0:00-0:26, 3:15-3:19, 3:52-4:09 (+1 more)
 ✓ 10. Inserts the cannula bevel up at a shallow angle             Performed                        1:21-1:26
 ? 13. Puts the needle straight into the sharps bin                Not assessable, unsure, critical 2:01-2:05
 ✗ 16. Disposes of other waste in the right bin, removes gloves…   Not performed, critical          3:03-3:19, 3:12-3:29, 5:17-5:32

Critical items not performed: 16. Disposes of other waste in the right bin, removes gloves and cleans hands

Wrote result.json and report.md to ../data/report
Saved as run b77ea955543d4683b05e0649b4b1ccf1: open /runs/b77ea955543d4683b05e0649b4b1ccf1 in the web app.
```

With `--out` it writes `result.json` (the full result) and `report.md` (a short report with a table of the items). The skill and the run are saved like the web app's, so this check shows there too. `--template hand-hygiene-who.v1` checks against a bundled rubric instead, and `uv run skillvideo templates` lists them.

### The two checks of the same video did not agree

The web app's check and this one looked at the same video. Their totals, out of 16 items:

Performed

Web app **10**

Command line **9**

Not performed

Web app **6**

Command line **6**

Not assessable

Web app **0**

Command line **1**

AI unsure

Web app **4**

Command line **3**

They disagree on both critical items:

| Item | Web app check | Command-line check |
| --- | --- | --- |
| 13. Puts the needle straight into the sharps bin | Not performed: 3 of 3 looks saw it not done | Not assessable, unsure: 2 of 3 looks couldn't tell, 1 saw it not done |
| 16. Disposes of other waste, removes gloves, cleans hands | Performed, unsure: 2 of 3 looks saw it done, 1 did not | Not performed: 3 of 3 looks saw it not done |

A model's answers vary from one check to the next, most of all where the video is hard to read. The three looks at each step are there to catch this: when they disagree, the item is marked unsure. Treat anything unsure or critical as a moment to check in the video yourself.

## From the API: four calls from the repository root

Terminal

```
# Is the AI ready?
curl -s http://127.0.0.1:8180/health

# Read a checklist into skills; each skill in the answer has a "key"
curl -s -F file=@samples/checklists/iv-cannulation-arm-trainer.md http://127.0.0.1:8180/api/skills/from-checklist

# Check a video against a skill; the answer has the run's "id"
curl -s -F skillKey=checklist-4665432191800665 -F video=@data/samples/iv-cannulation-demo.mp4 http://127.0.0.1:8180/api/runs

# The run: its status, and the result once it is completed
curl -s http://127.0.0.1:8180/api/runs/<id>
```

Use your own skill key: it comes from the checklist file. While the service runs, the API docs are at [127.0.0.1:8180/docs](http://127.0.0.1:8180/docs). Every call is listed in the README, and the result format in `ai/README.md`.

## If something goes wrong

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

## Where things are kept: all in `data/`

Everything stays in `data/` at the repository root, which is gitignored.

| Folder | What's in it |
| --- | --- |
| `data/skills/` | The skills read from your checklists |
| `data/runs/` | One record per check: its skill, status and stage |
| `data/media/clinical-skills/runs/<id>/` | Each check's files: `upload/` holds the video as uploaded; `processed/` holds the converted `recording.mp4` the AI looked at, and `result.json` |
| `data/samples/` | The sample video |

Delete a check or a skill in the web app. To start again from nothing, stop the service and delete `data/`. Only what a model has to see (the video's frames and audio, and the checklist) goes to the model provider; faces are not blurred.

This page follows `docs/WALKTHROUGH.md` in this repository. The video frames come from "Venipuncture & Intravenous Therapy Demo" by the Navy Medicine Training Support Center (U.S. Navy, 2019), a public-domain work on [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Venipuncture_%26_Intravenous_Therapy_Demo.webm). AI results are a guide, not a grade.