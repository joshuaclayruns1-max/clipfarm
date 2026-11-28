# clipfarm

Turns long videos into short vertical clips for TikTok, Instagram Reels and YouTube Shorts.

For every video in `sources.csv` it:

1. downloads it (YouTube or other links) or uses your local file
2. writes down every word with exact timestamps (runs on your computer with faster-whisper)
3. picks the best 20-60 second moments, using Claude if you have an API key, otherwise a built-in scoring method
4. cuts each moment to 1080x1920, follows the speaker's face, adds captions (a big meme-style quote with emojis, or word-by-word captions), your credit to the creator, and evens out the volume
5. saves `output/<video title>/clip_01.mp4` plus `clip_01.txt` with a caption, hashtags and the credit line
6. lists every clip in `output/report.csv`

**It never posts anything.** You watch the clips and upload them yourself.

---

## Setup (one time)

You'll type commands into a **terminal**. That's a window where you type an instruction and press Enter.

- **Mac:** press `Cmd + Space`, type `Terminal`, press Enter.
- **Windows:** press the Windows key, type `PowerShell`, press Enter.

Some steps install things for your **whole computer**. Those are marked **⚠️ system-wide**. Each one says what it does, so you can decide whether to go ahead. Everything else stays inside the project folder.

### Step 1: Python ⚠️ system-wide

Python is the language clipfarm is written in. Check whether you already have it:

- Mac: `python3 --version`
- Windows: `py --version`

If you see `Python 3.10` or newer (3.12 is ideal), skip to Step 2.

If not, download the installer from https://www.python.org/downloads/ and run it.
**Windows:** on the first installer screen, tick **"Add python.exe to PATH"**.
Then close the terminal, open a new one, and check the version again.

### Step 2: ffmpeg ⚠️ system-wide

ffmpeg is the free tool that cuts and edits the video. Check whether you have it:

```bash
ffmpeg -version
```

If you see a version number, skip to Step 3. If you see "command not found" or "not recognized", install it:

**Mac**, using Homebrew (a popular installer for Mac tools):

1. If `brew --version` doesn't work, you need Homebrew first. Paste the one-line command from https://brew.sh into the terminal. It will ask for your Mac password; that's normal.
2. Then run:

```bash
brew install ffmpeg
```

**Windows**, using winget (it comes with Windows 10 and 11):

```bash
winget install --id Gyan.FFmpeg -e
```

Close PowerShell, open a new one, and run `ffmpeg -version` to confirm it worked.

### Step 3: Open the project folder in the terminal

Move into the `clipfarm` folder. `cd` means "change directory".

- Mac: type `cd ` (with a space), drag the `clipfarm` folder onto the terminal window, press Enter.
- Windows: type `cd ` (with a space), then paste the folder path in quotes, e.g. `cd "C:\Users\you\Downloads\clipfarm"`.

### Step 4: Make a private Python environment (project folder only)

This creates a `.venv` folder inside clipfarm. The packages install there and nowhere else, so nothing on your system changes. To remove everything later, delete the folder.

**Mac:**

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

**Windows:**

```bash
py -m venv .venv
```

```bash
.venv\Scripts\activate
```

You should now see `(.venv)` at the start of the terminal line. **Do the activate command again every time you open a new terminal.**

> Windows: if activate shows an error about "running scripts is disabled", skip activating and just use `.venv\Scripts\python` instead of `python` in the commands below.

### Step 5: Install clipfarm's packages (project folder only)

```bash
python -m pip install -r requirements.txt
```

This takes a few minutes. The first time you run clipfarm it also downloads the speech-recognition model (about 500 MB for "small").

### Step 6 (optional): Add your Claude API key

Without a key, clipfarm still works. It picks moments with a built-in method that looks for loud reactions, laughter, fast talking, questions and hype words. With a key, Claude reads the transcript and picks moments that are complete thoughts with strong openings. It also writes the hook lines, captions and hashtags.

Get a key at https://console.anthropic.com, then set it for the current terminal window:

- Mac: `export ANTHROPIC_API_KEY="sk-ant-..."`
- Windows: `$env:ANTHROPIC_API_KEY="sk-ant-..."`

The key lasts until you close that terminal. Never paste it into `sources.csv` or `config.yaml`.

Rough cost: about 15-25k input tokens per hour of video on the default model. That's usually well under $1 per hour of footage. Check current prices on Anthropic's site.

---

## Using it

### 1. Fill in sources.csv

Open `sources.example.csv` in Excel, Numbers, Google Sheets or a text editor and **save it as `sources.csv`** in the clipfarm folder. One row per video:

| source | creator_handle | permission |
|---|---|---|
| `https://www.youtube.com/watch?v=...` | `@creatorname` | `Whop campaign: Summer Clips` |
| `footage/podcast_ep12.mp4` | `@podcasthost` | `creator allows clipping` |

- **source**: a video link, or the path to a video file on your computer. Paths can be relative to the clipfarm folder.
- **creator_handle**: who to credit. It's shown on every clip and in the `.txt` file.
- **permission**: where your right to clip it comes from. **Rows with this blank are skipped with a warning.**

### 2. Run it

```bash
python clipfarm.py sources.csv
```

Progress messages appear as it works. On a normal laptop, a 1-hour video takes very roughly 15-40 minutes, mostly transcription. Videos that were already downloaded or transcribed are skipped on the next run.

### 3. Check the results

```
output/
  report.csv                    <- every clip: source, times, score, hook, file
  <Video Title>/
    clip_01.mp4                 <- highest score first
    clip_01.txt                 <- caption, hashtags, "Full video: ... by @creator"
    clip_02.mp4
    ...
    moments.json                <- saved picks (reused next time)
```

**Watch every clip before posting.** Automatic picks can be wrong.

### Handy options

```bash
python clipfarm.py sources.csv --refind       # pick the moments again (ignore moments.json)
```

```bash
python clipfarm.py sources.csv --no-claude    # use the built-in method even if a key is set
```

```bash
python clipfarm.py sources.csv --keep-temp    # keep subtitle/crop files for troubleshooting
```

---

## Settings (config.yaml)

Open `config.yaml` in any text editor. Every setting has a note next to it. The main ones:

| Setting | What it does | Default |
|---|---|---|
| `clips_per_video` | clips per video | 5 |
| `min_clip_seconds` / `max_clip_seconds` | clip length range | 20 / 60 |
| `caption_style` | `quote` = one big quote with emojis mid-screen, meme style; `words` = word-by-word captions with the spoken word in yellow, plus a hook line at the top | quote |
| `claude.extra_instructions` | tell Claude what the content is and what to look for (e.g. GTA VI streams, funny reactions) | gaming streams |
| `crop_mode` | `face` follows the speaker; `blur` puts the full video over a blurred copy | face |
| `whisper.model` | `tiny`, `base`, `small`, `medium`, `large-v3` (bigger is more accurate but slower) | small |
| `captions.*` | font, size, colours, words per line, position | bold white, yellow word, lower third |
| `quote.*` | quote size, position, colours, font | |
| `hook.*` / `credit.*` | hook text and credit look and position | |

If `face` mode can't find a steady face (screen recordings, gameplay, wide shots), that clip automatically uses the blur layout. `report.csv` shows which layout each clip got.

---

## Troubleshooting

- **"ffmpeg not found"**: redo Step 2, then open a new terminal.
- **`python` not found on Mac**: activate the environment (Step 4), or use `python3`.
- **YouTube download errors**: YouTube changes often. Update the downloader first:
  `python -m pip install -U "yt-dlp[default]"`
  If the error mentions a "JavaScript runtime", yt-dlp needs Deno, a small extra tool. It's **⚠️ system-wide**: `brew install deno` (Mac) or `winget install DenoLand.Deno` (Windows).
- **Emoji missing from the quote**: clipfarm draws emoji with your computer's colour emoji font (Apple Color Emoji on Mac, Segoe UI Emoji on Windows). If they don't appear, set `quote.emoji_font_file` in `config.yaml` to that font's file.
- **Music**: clipfarm doesn't add music. Add it in TikTok, Reels or Shorts when you upload, using the app's sound library, so it's licensed for that platform.
- **Captions in the wrong font**: the font named in `config.yaml` must be installed on your computer. Otherwise a similar font is used.
- **Transcription is slow**: set `whisper.model: base` in `config.yaml`.
- **A video failed**: clipfarm moves on to the next video and lists failures at the end.

## Credit and permissions

Only clip videos you have the right to use: a clipping campaign, the creator's permission, or a licence such as CC-BY. CC-BY requires credit, and the credit line in every `.txt` file covers that. Always follow the specific rules of each campaign.
