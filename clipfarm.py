#!/usr/bin/env python3
"""
clipfarm.py - turn long videos into short vertical clips (TikTok / Reels / Shorts).

Usage:
    python clipfarm.py sources.csv
    python clipfarm.py sources.csv --config config.yaml --refind --no-claude

Pipeline per video:
    1. download (yt-dlp, URLs only)      -> downloads/
    2. transcribe (faster-whisper)       -> <video>.transcript.json
    3. find moments (Claude API, or a loudness/keyword heuristic)
    4. cut + format (ffmpeg): 1080x1920, face-tracked crop or blurred background,
       word-highlighted captions, hook text, credit, -14 LUFS audio
    5. write output/<title>/clip_NN.mp4 + clip_NN.txt
    6. write output/report.csv

Nothing is ever uploaded or posted anywhere.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "clips_per_video": 5,
    "min_clip_seconds": 20,
    "max_clip_seconds": 60,
    "downloads_dir": "downloads",
    "output_dir": "output",
    "crop_mode": "face",  # face | blur
    "whisper": {"model": "small", "device": "auto", "compute_type": "int8", "language": None},
    "claude": {"model": "claude-opus-5-5", "effort": "medium", "chunk_minutes": 10},
    "heuristic": {
        "hype_words": ["crazy", "never", "secret", "how", "insane", "nobody", "worst", "best",
                       "truth", "actually", "literally", "wild", "shocking", "mistake", "why"],
        "weights": {"loudness": 1.0, "laughter": 1.0, "speech_rate": 0.7,
                    "questions": 0.8, "hype_words": 1.0, "strong_start": 0.8},
    },
    "captions": {
        "font": "Arial", "font_size": 92, "bold": True, "uppercase": True,
        "min_words": 2, "max_words": 4, "max_chars": 20,
        "color": "#FFFFFF", "highlight_color": "#FFFF00", "outline_color": "#000000",
        "outline": 7, "shadow": 2, "margin_v": 520,
    },
    "hook": {
        "enabled": True, "seconds": 3, "font": "Arial", "font_size": 74,
        "color": "#FFFFFF", "box_color": "#000000", "margin_v": 260,
    },
    "caption_style": "words",  # words = word-by-word captions | quote = one big quote + emojis
    "quote": {"font_file": None, "emoji_font_file": None, "font_size": 76, "color": "#FFFFFF",
              "outline_color": "#000000", "outline": 4, "position": 0.62, "side_margin": 70,
              "uppercase": False, "wrap_in_quotes": True, "show_hook": False},
    "credit": {"enabled": True, "font": "Arial", "font_size": 40, "corner": "top-left",
               "color": "#FFFFFF", "opacity": 0.85},
    "video": {"fps": 30, "crf": 20, "preset": "medium", "audio_bitrate": "160k",
              "loudness_lufs": -14, "true_peak": -1.5},
    "face_tracking": {"samples_per_second": 5, "min_detection_rate": 0.3,
                      "smoothing": 0.12, "deadzone": 0.06},
    "keep_temp_files": False,
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None) -> dict:
    if path and path.exists():
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        return deep_merge(DEFAULT_CONFIG, user)
    if path:
        warn(f"Config file {path} not found - using built-in defaults.")
    return copy.deepcopy(DEFAULT_CONFIG)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

def say(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"  WARNING: {msg}", flush=True)


def hms(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"


def safe_name(text: str, max_len: int = 80) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text)
    text = re.sub(r"\s+", " ", text).strip().strip(".")
    return (text[:max_len].strip() or "video")


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s.strip(), re.I))


def run(cmd: list[str], cwd: Path | None = None, capture: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=capture, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        tail = (p.stderr or "")[-2500:]
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return p


def run_bytes(cmd: list[str]) -> bytes:
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd[:4])} ...\n"
                           f"{p.stderr.decode('utf-8', 'replace')[-1500:]}")
    return p.stdout


def check_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        say(f"ERROR: {', '.join(missing)} not found. Install ffmpeg first (see README.md, step 2).")
        sys.exit(1)


def probe(video: Path) -> dict:
    p = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video)])
    data = json.loads(p.stdout)
    v = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    a = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    if v is None:
        raise RuntimeError(f"No video stream in {video}")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return {"width": w, "height": h, "duration": float(data["format"].get("duration", 0) or 0),
            "has_audio": a is not None}


# --------------------------------------------------------------------------------------
# 0. Read sources.csv
# --------------------------------------------------------------------------------------

def read_sources(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return rows
        reader.fieldnames = [(h or "").strip().lower() for h in reader.fieldnames]
        needed = {"source", "creator_handle", "permission"}
        if not needed.issubset(reader.fieldnames):
            say(f"ERROR: {csv_path} must have columns: source, creator_handle, permission "
                f"(found: {', '.join(reader.fieldnames)})")
            sys.exit(1)
        for i, row in enumerate(reader, start=2):  # row 1 is the header
            source = (row.get("source") or "").strip()
            handle = (row.get("creator_handle") or "").strip()
            permission = (row.get("permission") or "").strip()
            if not source:
                continue
            if not permission:
                warn(f"Row {i} ({source}) has no permission listed - skipping it. "
                     f"Only clip videos you have the right to clip.")
                continue
            if handle and not handle.startswith("@"):
                handle = "@" + handle
            rows.append({"row": i, "source": source, "creator_handle": handle or "@unknown",
                         "permission": permission})
    return rows


# --------------------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------------------

def get_video(source: str, downloads_dir: Path) -> tuple[Path, str]:
    """Return (local video path, title)."""
    if not is_url(source):
        p = Path(source).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Local file not found: {p}")
        return p, p.stem

    from yt_dlp import YoutubeDL

    downloads_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": ("bv*[height<=1080][ext=mp4]+ba[ext=m4a]/"
                   "b[height<=1080][ext=mp4]/"
                   "bv*[height<=1080]+ba/b[height<=1080]/b"),
        "merge_output_format": "mp4",
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        "outtmpl": str(downloads_dir / "%(title).80s [%(id)s].%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
        title = info.get("title") or info.get("id") or "video"
        target = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
        if target.exists() and target.stat().st_size > 0:
            say(f"  Already downloaded: {target.name}")
            return target, title
        say(f"  Downloading (max 1080p): {title}")
        ydl.download([source])
    if not target.exists():
        # yt-dlp may have picked a slightly different name; find by video id
        vid = info.get("id", "")
        matches = sorted(downloads_dir.glob(f"*[[]{vid}[]].mp4"))
        if not matches:
            raise RuntimeError("Download finished but the .mp4 file was not found.")
        target = matches[0]
    return target, title


# --------------------------------------------------------------------------------------
# 2. Transcribe
# --------------------------------------------------------------------------------------

def transcript_path_for(video: Path) -> Path:
    return video.with_name(video.stem + ".transcript.json")


def transcribe(video: Path, cfg: dict) -> dict:
    out = transcript_path_for(video)
    wcfg = cfg["whisper"]
    if out.exists():
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("model") == wcfg["model"]:
            say(f"  Transcript already exists: {out.name}")
            return data

    from faster_whisper import WhisperModel

    say(f"  Transcribing with faster-whisper '{wcfg['model']}' (first run downloads the model; "
        f"this can take a while on CPU)...")
    t0 = time.time()
    model = WhisperModel(wcfg["model"], device=wcfg.get("device", "auto"),
                         compute_type=wcfg.get("compute_type", "int8"))
    # Decode audio with ffmpeg ourselves (16 kHz mono float32) - avoids PyAV version issues.
    pcm = run_bytes(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                     "-f", "f32le", "-"])
    audio = np.frombuffer(pcm, dtype=np.float32)
    segments, info = model.transcribe(audio, word_timestamps=True, vad_filter=True,
                                      language=wcfg.get("language") or None)
    segs = []
    for s in segments:
        words = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip(),
                  "probability": round(w.probability, 3)}
                 for w in (s.words or []) if w.word.strip()]
        segs.append({"start": round(s.start, 3), "end": round(s.end, 3),
                     "text": s.text.strip(), "words": words})
        print(f"\r    transcribed up to {hms(s.end)}", end="", flush=True)
    print()
    data = {"model": wcfg["model"], "language": info.language, "duration": info.duration,
            "video": video.name, "segments": segs}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    say(f"  Transcript saved: {out.name} ({time.time() - t0:.0f}s)")
    return data


def all_words(transcript: dict) -> list[dict]:
    words = [w for s in transcript["segments"] for w in s["words"]]
    words.sort(key=lambda w: w["start"])
    return words


SENT_END = re.compile(r"[.?!…]['\")\]]*$")
LEADING_FILLERS = {"um", "uh", "umm", "uhh", "uhm", "er", "erm", "ah", "hmm", "mm", "mhm",
                   "so", "and", "but", "yeah", "okay", "ok", "well", "anyway", "anyways"}


def norm_word(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def build_sentences(words: list[dict]) -> list[dict]:
    """Group words into sentences using punctuation and pauses."""
    sents: list[dict] = []
    cur: list[dict] = []

    def flush():
        if cur:
            sents.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                          "text": " ".join(w["word"] for w in cur), "words": list(cur)})
            cur.clear()

    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        dur = w["end"] - cur[0]["start"]
        if SENT_END.search(w["word"]) or gap > 1.2:
            flush()
        elif dur > 15 and w["word"].endswith((",", ";", ":")):
            flush()
        elif dur > 25:
            flush()
    flush()
    for i, s in enumerate(sents):
        s["id"] = i
    return sents


def strong_start_time(sentence: dict) -> float:
    """Start time of the sentence after skipping leading fillers like 'um', 'so', 'and'."""
    for w in sentence["words"]:
        if norm_word(w["word"]) not in LEADING_FILLERS:
            return w["start"]
    return sentence["start"]


# --------------------------------------------------------------------------------------
# 3a. Moments via Claude
# --------------------------------------------------------------------------------------

MOMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sentence": {"type": "integer"},
                    "end_sentence": {"type": "integer"},
                    "hook_line": {"type": "string"},
                    "reason": {"type": "string"},
                    "score": {"type": "integer"},
                    "caption": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "quote": {"type": "string"},
                    "emojis": {"type": "string"},
                },
                "required": ["start_sentence", "end_sentence", "hook_line", "reason", "score",
                             "caption", "hashtags", "quote", "emojis"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["moments"],
    "additionalProperties": False,
}

CLAUDE_SYSTEM = (
    "You are an expert short-form video editor. You find the most engaging, self-contained "
    "moments in long videos and package them for TikTok, Instagram Reels and YouTube Shorts."
)


def claude_prompt(title: str, lines: str, n: int, mn: int, mx: int, extra: str = "") -> str:
    extra = f"\nAbout this content:\n{extra.strip()}\n" if extra and extra.strip() else ""
    return f"""Below is part of the timestamped transcript of the video "{title}".
Each line is one sentence: S<id> [start-end seconds] text.

Pick up to {n} of the best moments for vertical short-form clips. Rules:
- A moment is a range of whole sentences: start_sentence to end_sentence (inclusive ids).
- Its length (end of end_sentence minus start of start_sentence) must be {mn}-{mx} seconds.
- It must be a complete thought that makes sense to someone who has not seen the video.
- It must open on a strong sentence: a bold claim, a question, a surprising fact, or the start
  of a story. Never open mid-sentence, on filler ("um", "uh", "so", "and"), or on a sentence
  that refers back to something earlier ("that's why", "like I said", "he did it").
- It must end on a natural conclusion or punchline, not in the middle of an idea.
- Moments must not overlap.
- score: 1-10, how well it would hold a stranger's attention. Be strict; 9-10 is rare.
- hook_line: on-screen text for the first 3 seconds, at most 8 words, teases the payoff,
  no hashtags or emojis.
- reason: one short sentence on why this moment works.
- caption: a post caption under 110 characters, no hashtags.
- hashtags: 3-5 relevant hashtags, each starting with #.
- quote: the single funniest or most quotable line said in the moment, word for word
  (you may trim it), at most 10 words, no quotation marks. It is shown big on screen.
- emojis: 1-3 emojis that match the vibe of the quote, e.g. 😭 💀 🥀 💔 😂 🤨, no spaces.
Return fewer moments (or none) if this part has no strong ones.
{extra}
Transcript:
{lines}"""


def find_moments_claude(title: str, sentences: list[dict], cfg: dict) -> list[dict]:
    import anthropic

    ccfg = cfg["claude"]
    n, mn, mx = cfg["clips_per_video"], cfg["min_clip_seconds"], cfg["max_clip_seconds"]
    client = anthropic.Anthropic()
    chunk = ccfg.get("chunk_minutes", 10) * 60
    overlap = 60.0
    total_end = sentences[-1]["end"]
    candidates: list[dict] = []
    c0 = 0.0
    n_chunks = max(1, math.ceil(total_end / chunk))
    k = 0
    while c0 < total_end:
        k += 1
        c1 = c0 + chunk
        part = [s for s in sentences if (c0 - overlap) <= s["start"] < c1]
        c0 = c1
        if not part or part[-1]["end"] - part[0]["start"] < mn:
            continue
        lines = "\n".join(f"S{s['id']} [{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in part)
        say(f"  Asking Claude for the best moments (chunk {k}/{n_chunks})...")
        request = dict(
            model=ccfg["model"],
            max_tokens=16000,
            system=CLAUDE_SYSTEM,
            messages=[{"role": "user", "content": claude_prompt(title, lines, n, mn, mx,
                                                                         ccfg.get("extra_instructions", ""))}],
            output_config={"effort": ccfg.get("effort", "medium"),
                           "format": {"type": "json_schema", "schema": MOMENT_SCHEMA}},
        )
        try:
            try:
                # Server-side fallback: if the model declines, the API retries on a fallback model.
                resp = client.beta.messages.create(
                    **request, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            except TypeError:
                resp = client.messages.create(**request)  # older SDK without `fallbacks`
        except anthropic.AuthenticationError:
            warn("ANTHROPIC_API_KEY was rejected - check the key. Using the heuristic instead.")
            return []
        except anthropic.APIError as e:
            warn(f"Claude API error on chunk {k}: {e}. Skipping this chunk.")
            continue
        if resp.stop_reason in ("refusal", "max_tokens"):
            warn(f"Claude stopped early on chunk {k} ({resp.stop_reason}); skipping it.")
            continue
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            warn(f"Could not read Claude's answer for chunk {k}; skipping it.")
            continue
        for m in data.get("moments", []):
            fixed = fit_moment(m["start_sentence"], m["end_sentence"], sentences, mn, mx)
            if not fixed:
                continue
            start, end = fixed
            candidates.append({
                "start": start, "end": end,
                "hook_line": m.get("hook_line", "").strip(),
                "reason": m.get("reason", "").strip(),
                "score": int(min(10, max(1, m.get("score", 5)))),
                "caption": m.get("caption", "").strip(),
                "hashtags": m.get("hashtags", []),
                "quote": m.get("quote", "").strip(),
                "emojis": m.get("emojis", "").strip(),
                "method": "claude",
            })
    return pick_non_overlapping(candidates, n)


def fit_moment(si: int, ei: int, sentences: list[dict], mn: float, mx: float):
    """Snap a sentence range to [mn, mx] seconds; return (start, end) or None."""
    if not (0 <= si < len(sentences)) or not (0 <= ei < len(sentences)):
        return None
    if ei < si:
        si, ei = ei, si
    start = strong_start_time(sentences[si])
    # too long -> drop sentences from the end
    while ei > si and sentences[ei]["end"] - start > mx:
        ei -= 1
    # too short -> add following sentences
    while sentences[ei]["end"] - start < mn and ei + 1 < len(sentences) \
            and sentences[ei + 1]["end"] - start <= mx:
        ei += 1
    dur = sentences[ei]["end"] - start
    if dur < mn - 1.0 or dur > mx + 1.0:
        return None
    return start, sentences[ei]["end"] + 0.25  # small tail so the last word isn't clipped


def pick_non_overlapping(cands: list[dict], n: int) -> list[dict]:
    chosen: list[dict] = []
    for c in sorted(cands, key=lambda c: (-c["score"], c["start"])):
        ok = True
        for d in chosen:
            ov = min(c["end"], d["end"]) - max(c["start"], d["start"])
            if ov > 0.15 * min(c["end"] - c["start"], d["end"] - d["start"]):
                ok = False
                break
        if ok:
            chosen.append(c)
        if len(chosen) >= n:
            break
    return chosen


# --------------------------------------------------------------------------------------
# 3b. Moments via heuristic (no API key)
# --------------------------------------------------------------------------------------

def loudness_track(video: Path, hop: float = 0.25) -> np.ndarray:
    """Return dBFS per `hop` seconds of the audio track (mono, 8 kHz)."""
    sr = 8000
    per = int(sr * hop)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
                             "-ar", str(sr), "-f", "s16le", "-"], stdout=subprocess.PIPE)
    out = []
    buf = b""
    while True:
        data = proc.stdout.read(per * 2 * 400)
        if not data:
            break
        buf += data
        n = len(buf) // (per * 2)
        if n:
            arr = np.frombuffer(buf[: n * per * 2], dtype=np.int16).astype(np.float32) / 32768.0
            buf = buf[n * per * 2:]
            rms = np.sqrt(np.mean(arr.reshape(n, per) ** 2, axis=1) + 1e-12)
            out.append(20 * np.log10(rms + 1e-9))
    proc.wait()
    return np.concatenate(out) if out else np.zeros(1)


LAUGH = re.compile(r"\b(ha(ha)+|lol|lmao|laugh\w*)\b|\[(laughter|laughs|applause)\]|\((laughs|laughter)\)", re.I)
# Openings that lean on earlier context ("As I said...") make bad clip starts.
BACKREF = re.compile(r"^(as i (said|mentioned)|like i (said|mentioned)|as you (said|know)|"
                     r"that'?s (why|what|how|because)|this is why|which|then|also|because|"
                     r"and then|so then|it was|they were|he was|she was|now|anyway)(?=[\s,.!?]|$)", re.I)
HOOK_STARTERS = {"how", "why", "what", "never", "nobody", "the", "here's", "this", "imagine",
                 "if", "did", "do", "you", "i"}


def find_moments_heuristic(video: Path, sentences: list[dict], words: list[dict], cfg: dict) -> list[dict]:
    hcfg = cfg["heuristic"]
    wts = hcfg["weights"]
    hype = {norm_word(w) for w in hcfg["hype_words"]}
    n, mn, mx = cfg["clips_per_video"], cfg["min_clip_seconds"], cfg["max_clip_seconds"]
    hop = 0.25
    say("  Scoring moments with the built-in heuristic (no ANTHROPIC_API_KEY set)...")
    db = loudness_track(video, hop)
    speech = np.zeros(len(db), dtype=bool)
    for w in words:
        speech[int(w["start"] / hop): int(w["end"] / hop) + 1] = True
    voiced = db[db > -60]
    med = float(np.median(voiced)) if len(voiced) else -30.0
    p90 = float(np.percentile(voiced, 90)) if len(voiced) else -20.0

    cands = []
    for i, s0 in enumerate(sentences):
        start = strong_start_time(s0)
        for j in range(i, len(sentences)):
            end = sentences[j]["end"]
            dur = end - start
            if dur > mx:
                break
            if dur < mn:
                continue
            seg = sentences[i:j + 1]
            text = " ".join(s["text"] for s in seg)
            toks = [norm_word(t) for t in text.split()]
            a, b = int(start / hop), max(int(start / hop) + 1, int(end / hop))
            win = db[a:b]
            loud = float(np.percentile(win, 90) - med) if len(win) else 0.0
            # laughter / reactions: loud audio where nobody is speaking, plus transcript cues
            react = float(np.sum((db[a:b] > p90) & ~speech[a:b])) * hop + 2.0 * len(LAUGH.findall(text))
            rate = len(toks) / dur
            qs = sum(1 for s in seg if s["text"].rstrip().endswith("?"))
            hyp = sum(1 for t in toks if t in hype)
            first = norm_word(s0["words"][0]["word"]) if s0["words"] else ""
            strong = (1.0 if s0["text"].rstrip().endswith("?") else 0.0) + \
                     (0.5 if first in HOOK_STARTERS or first in hype else 0.0) - \
                     (1.0 if first in LEADING_FILLERS else 0.0) - \
                     (2.5 if BACKREF.search(strip_fillers(s0["text"])) else 0.0)
            # ending on a complete sentence is preferred
            ends_clean = 1.0 if SENT_END.search(sentences[j]["text"]) else 0.0
            cands.append({"start": start, "end": end + 0.25, "i": i, "j": j,
                          "f": {"loudness": loud, "laughter": react, "speech_rate": rate,
                                "questions": min(qs, 3), "hype_words": min(hyp, 6),
                                "strong_start": strong + 0.5 * ends_clean}})
    if not cands:
        warn("No sentence ranges fit the min/max clip length.")
        return []

    keys = list(wts)
    mat = np.array([[c["f"][k] for k in keys] for c in cands], dtype=float)
    std = mat.std(axis=0)
    std[std == 0] = 1.0
    z = (mat - mat.mean(axis=0)) / std
    raw = z @ np.array([wts[k] for k in keys], dtype=float)
    order = raw.argsort()
    pct = np.empty_like(raw)
    pct[order] = np.linspace(0, 1, len(raw)) if len(raw) > 1 else 1.0
    for c, r, p, zz in zip(cands, raw, pct, z):
        c["raw"] = float(r)
        c["score"] = int(round(1 + 9 * p))
        top = [keys[x] for x in np.argsort(-zz)[:2] if zz[x] > 0.3]
        c["reason"] = ("Strong on: " + ", ".join(t.replace("_", " ") for t in top)) if top \
            else "Balanced energy and pacing"

    cands.sort(key=lambda c: -c["raw"])
    chosen = pick_non_overlapping([{**c, "score": c["score"] + c["raw"] / 1000} for c in cands], n)
    out = []
    for c in chosen:
        seg = sentences[c["i"]:c["j"] + 1]
        out.append({
            "start": c["start"], "end": c["end"], "score": int(round(c["score"])),
            "hook_line": heuristic_hook(seg, hype), "reason": c["reason"],
            **heuristic_quote(seg, hype),
            "caption": "", "hashtags": [], "method": "heuristic",
        })
    return out


def strip_fillers(text: str) -> str:
    words = text.split()
    while words and norm_word(words[0]) in LEADING_FILLERS:
        words = words[1:]
    return " ".join(words) or text


def heuristic_quote(seg: list[dict], hype: set) -> dict:
    """Pick a short, punchy line for the quote style, plus emojis that fit it."""
    def punch(s):
        t = strip_fillers(s["text"]).strip()
        toks = [norm_word(x) for x in t.split()]
        return (2.0 * t.endswith("!") + 1.5 * t.endswith("?") + 1.5 * sum(x in hype for x in toks)
                + 2.0 * bool(LAUGH.search(t)) - (2 if BACKREF.search(t) else 0)
                - 0.25 * max(0, len(toks) - 10) - (3 if len(toks) < 3 else 0))
    best = max(seg, key=punch)
    words = strip_fillers(best["text"]).split()
    quote = " ".join(words[:10]).rstrip(",;:")
    if len(words) > 10:
        quote += "…"
    text = best["text"]
    emojis = "😭😂" if LAUGH.search(text) else "🤨" if text.rstrip().endswith("?") else \
        "😳" if text.rstrip().endswith("!") else "💀"
    return {"quote": quote[:1].upper() + quote[1:], "emojis": emojis}


def heuristic_hook(seg: list[dict], hype: set) -> str:
    """Pick on-screen hook text: a question near the start, else the punchiest early sentence."""
    early = seg[:3]
    pick = next((s for s in early if s["text"].rstrip().endswith("?")), None)
    if pick is None:
        def punch(s):
            toks = [norm_word(t) for t in s["text"].split()]
            return (sum(t in hype for t in toks) * 2 - (3 if BACKREF.search(strip_fillers(s["text"])) else 0)
                    - abs(len(toks) - 8) * 0.1)
        pick = max(early, key=punch)
    words = strip_fillers(pick["text"]).split()
    hook = " ".join(words[:9])
    if len(words) > 9:
        hook = hook.rstrip(",.;:") + "…"
    return hook[:1].upper() + hook[1:]


# --------------------------------------------------------------------------------------
# 4a. Face tracking
# --------------------------------------------------------------------------------------

def face_track(video: Path, start: float, dur: float, src_w: int, crop_w: int, cfg: dict):
    """Return list of (t, crop_x) keyframes, or None if faces aren't found reliably."""
    import cv2

    fcfg = cfg["face_tracking"]
    if not hasattr(cv2, "CascadeClassifier"):
        warn("This OpenCV version has no face detector (need opencv-python-headless<5).")
        return None
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    step = max(1, int(round(fps / fcfg["samples_per_second"])))
    ts, xs = [], []
    idx = 0
    prev = None
    while True:
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - start
        if t > dur:
            break
        if idx % step == 0 and t >= -0.5:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            scale = 480.0 / w
            small = cv2.resize(frame, (480, int(h * scale)))
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                             minSize=(int(0.06 * 480), int(0.06 * 480)))
            cx = None
            if len(faces):
                # prefer big faces, and faces near the previous position (fewer jumps)
                def rank(f):
                    fx, fy, fw, fh = f
                    c = (fx + fw / 2) / scale
                    near = 0 if prev is None else abs(c - prev) / src_w
                    return fw * fh * (1.0 - min(near, 0.8))
                fx, fy, fw, fh = max(faces, key=rank)
                cx = (fx + fw / 2) / scale
                prev = cx
            ts.append(max(0.0, t))
            xs.append(cx)
        idx += 1
    cap.release()
    if not ts:
        return None
    found = [x is not None for x in xs]
    if sum(found) / len(found) < fcfg["min_detection_rate"]:
        return None

    arr = np.array([np.nan if x is None else x for x in xs], dtype=float)
    good = ~np.isnan(arr)
    arr = np.interp(np.arange(len(arr)), np.flatnonzero(good), arr[good])
    # 1) median filter to drop one-off false detections
    k = 5
    pad = np.pad(arr, (k // 2, k // 2), mode="edge")
    arr = np.array([np.median(pad[i:i + k]) for i in range(len(arr))])
    # 2) deadzone: the virtual camera only moves when the face leaves the middle area
    dz = fcfg["deadzone"] * src_w
    cam = np.empty_like(arr)
    cam[0] = arr[0]
    for i in range(1, len(arr)):
        d = arr[i] - cam[i - 1]
        cam[i] = cam[i - 1] + (d - math.copysign(dz, d) if abs(d) > dz else 0.0)
    # 3) zero-phase exponential smoothing (forward + backward) for a gentle pan
    a = fcfg["smoothing"]
    for _ in range(2):
        for i in range(1, len(cam)):
            cam[i] = cam[i - 1] + a * (cam[i] - cam[i - 1])
        for i in range(len(cam) - 2, -1, -1):
            cam[i] = cam[i + 1] + a * (cam[i] - cam[i + 1])
    xs_crop = np.clip(cam - crop_w / 2, 0, src_w - crop_w)
    return list(zip(ts, xs_crop.tolist()))


def write_sendcmd(keys: list[tuple[float, float]], dur: float, fps: float, path: Path) -> float:
    """Write per-frame crop x commands; returns first x."""
    t_in = np.array([k[0] for k in keys])
    x_in = np.array([k[1] for k in keys])
    times = np.arange(0, dur + 1.0 / fps, 1.0 / fps)
    xs = np.interp(times, t_in, x_in)
    with open(path, "w", encoding="utf-8") as f:
        for t, x in zip(times, xs):
            f.write(f"{t:.3f} crop@face x {int(round(x)) // 2 * 2};\n")
    return float(xs[0])


# --------------------------------------------------------------------------------------
# 4b. ASS subtitles: captions, hook, credit
# --------------------------------------------------------------------------------------

def ass_color(hex_color: str, alpha: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    a = int(round((1 - alpha) * 255))
    return f"&H{a:02X}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def group_words(words: list[dict], cc: dict) -> list[list[dict]]:
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur:
            gap = w["start"] - cur[-1]["end"]
            chars = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
            punct = cur[-1]["word"].endswith((".", ",", "?", "!", ";", ":"))
            if len(cur) >= cc["max_words"] or gap > 0.6 or \
                    (len(cur) >= cc["min_words"] and (punct or chars > cc["max_chars"])):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        if groups and len(cur) == 1 and len(groups[-1]) < cc["max_words"] \
                and cur[0]["start"] - groups[-1][-1]["end"] < 0.6:
            groups[-1].extend(cur)  # avoid a lonely last word
        else:
            groups.append(cur)
    return groups


def build_ass(words: list[dict], clip_start: float, clip_dur: float, hook: str,
              handle: str, cfg: dict) -> str:
    cc, hc, kc = cfg["captions"], cfg["hook"], cfg["credit"]
    W, H = 1080, 1920
    bold = -1 if cc.get("bold", True) else 0
    corner_align = {"bottom-left": 1, "bottom-right": 3, "top-left": 7, "top-right": 9}
    calign = corner_align.get(kc.get("corner", "top-left"), 7)
    credit_mv = 110 if calign in (7, 9) else 90

    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{cc['font']},{cc['font_size']},{ass_color(cc['color'])},{ass_color(cc['color'])},{ass_color(cc['outline_color'])},{ass_color('#000000', 0.5)},{bold},0,0,0,100,100,0,0,1,{cc['outline']},{cc['shadow']},2,70,70,{cc['margin_v']},1
Style: Hook,{hc['font']},{hc['font_size']},{ass_color(hc['color'])},{ass_color(hc['color'])},{ass_color(hc['box_color'])},{ass_color(hc['box_color'])},-1,0,0,0,100,100,0,0,3,18,0,8,90,90,{hc['margin_v']},1
Style: Credit,{kc['font']},{kc['font_size']},{ass_color(kc['color'], kc['opacity'])},{ass_color(kc['color'])},{ass_color('#000000', 0.8)},{ass_color('#000000', 0.5)},-1,0,0,0,100,100,0,0,1,3,1,{calign},60,60,{credit_mv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hi = ass_color(cc["highlight_color"])
    base = ass_color(cc["color"])
    lines = []
    rel = [{**w, "start": w["start"] - clip_start, "end": w["end"] - clip_start}
           for w in words if w["end"] > clip_start and w["start"] < clip_start + clip_dur]
    quote_style = cfg.get("caption_style") == "quote"
    groups = [] if quote_style else group_words(rel, cc)
    for gi, g in enumerate(groups):
        nxt_start = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else clip_dur
        g_end = min(nxt_start, g[-1]["end"] + 0.5, clip_dur)
        texts = [w["word"] for w in g]
        if cc.get("uppercase", True):
            texts = [t.upper() for t in texts]
        texts = [ass_escape(t) for t in texts]
        for wi, w in enumerate(g):
            s = max(0.0, w["start"] if wi else g[0]["start"])
            e = g[wi + 1]["start"] if wi + 1 < len(g) else g_end
            if e - s < 0.02:
                continue
            parts = [f"{{\\c{hi}}}{t}{{\\c{base}}}" if k == wi else t for k, t in enumerate(texts)]
            lines.append(f"Dialogue: 1,{ass_time(s)},{ass_time(e)},Caption,,0,0,0,,{' '.join(parts)}")
    if hc.get("enabled", True) and hook and (not quote_style or cfg["quote"].get("show_hook")):
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(min(hc['seconds'], clip_dur))},Hook,,0,0,0,,"
                     f"{{\\fad(120,250)}}{ass_escape(hook)}")
    if kc.get("enabled", True) and handle:
        lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(clip_dur)},Credit,,0,0,0,,{ass_escape(handle)}")
    return head + "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# 4b-2. "Quote" caption style: one big quote + colour emoji, drawn as a transparent PNG
# (ffmpeg's subtitle renderer can't draw colour emoji, so this part uses Pillow)
# --------------------------------------------------------------------------------------

TEXT_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",   # Mac
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",                        # Windows
    "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",  # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
EMOJI_FONT_CANDIDATES = [
    "/System/Library/Fonts/Apple Color Emoji.ttc",         # Mac
    "C:/Windows/Fonts/seguiemj.ttf",                       # Windows
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",   # Linux
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
]


def first_existing(paths: list[str], override: str | None) -> str | None:
    for p in ([override] if override else []) + paths:
        if p and Path(p).expanduser().exists():
            return str(Path(p).expanduser())
    return None


def _is_emoji_cp(cp: int) -> bool:
    return (0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF or 0x2B00 <= cp <= 0x2BFF
            or 0x2300 <= cp <= 0x23FF or cp in (0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122, 0x2139,
                                                  0x3030, 0x303D))


def split_emoji(text: str) -> list[tuple[str, str, bool]]:
    """Split into tokens: (kind 'word'|'emoji', text, space_before)."""
    tokens, i, n, space = [], 0, len(text), False
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if ch.isspace():
            space, i = True, i + 1
            continue
        if _is_emoji_cp(cp):
            j = i + 1
            if 0x1F1E6 <= cp <= 0x1F1FF and j < n and 0x1F1E6 <= ord(text[j]) <= 0x1F1FF:
                j += 1  # flag = two regional indicators
            while j < n:
                c = ord(text[j])
                if c in (0xFE0F, 0x20E3) or 0x1F3FB <= c <= 0x1F3FF:
                    j += 1
                elif c == 0x200D and j + 1 < n:
                    j += 2
                else:
                    break
            tokens.append(("emoji", text[i:j], space))
            i, space = j, False
            continue
        j = i
        while j < n and not text[j].isspace() and not _is_emoji_cp(ord(text[j])):
            j += 1
        tokens.append(("word", text[i:j], space))
        i, space = j, False
    return tokens


_emoji_cache: dict = {}


def render_emoji(cluster: str, height: int, font_path: str):
    """Render one emoji with the system colour-emoji font, scaled to `height` px."""
    from PIL import Image, ImageDraw, ImageFont

    key = (cluster, height, font_path)
    if key in _emoji_cache:
        return _emoji_cache[key]
    img = None
    # colour emoji fonts are often bitmap fonts that only load at fixed sizes
    for size in (height, 109, 160, 137, 96, 64):
        try:
            font = ImageFont.truetype(font_path, size)
            canvas = Image.new("RGBA", (size * 3, size * 2), (0, 0, 0, 0))
            ImageDraw.Draw(canvas).text((size // 2, size // 4), cluster, font=font, embedded_color=True)
        except (OSError, ValueError):
            continue
        bbox = canvas.getbbox()
        if bbox:
            img = canvas.crop(bbox)
            break
    if img is not None:
        img = img.resize((max(1, round(img.width * height / img.height)), height), Image.LANCZOS)
    _emoji_cache[key] = img
    return img


def render_quote_png(text: str, path: Path, cfg: dict) -> tuple[int, int] | None:
    """Draw the quote centred on a 1080-wide transparent PNG. Returns (width, height)."""
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
    except ImportError:
        warn("Pillow is not installed (pip install -r requirements.txt) - skipping the quote text.")
        return None
    qc = cfg["quote"]
    font_path = first_existing(TEXT_FONT_CANDIDATES, qc.get("font_file"))
    if not font_path:
        warn("No bold font found for the quote text - set quote.font_file in config.yaml.")
        return None
    emoji_font = first_existing(EMOJI_FONT_CANDIDATES, qc.get("emoji_font_file"))
    stroke = int(qc["outline"])
    max_w = 1080 - 2 * int(qc["side_margin"])
    tokens = split_emoji(text)
    if not emoji_font and any(k == "emoji" for k, _, _ in tokens):
        warn("Couldn't draw emoji (no colour emoji font found) - leaving them out.")

    def layout(size: int):
        font = ImageFont.truetype(font_path, size)
        emo_h = int(size * 1.05)
        space_w = font.getlength(" ")
        items = []  # (kind, obj, width, space_before)
        for kind, tok, sp in tokens:
            if kind == "emoji":
                im = render_emoji(tok, emo_h, emoji_font) if emoji_font else None
                if im is not None:
                    items.append(("emoji", im, im.width, sp))
            else:
                items.append(("word", tok, font.getlength(tok) + 2 * stroke, sp))
        lines, cur, cur_w = [], [], 0.0
        for it in items:
            gap = (space_w if it[3] else (6 if it[0] == "emoji" else 0)) if cur else 0
            if cur and cur_w + gap + it[2] > max_w:
                lines.append((cur, cur_w))
                cur, cur_w, gap = [], 0.0, 0
            cur.append((it, gap))
            cur_w += gap + it[2]
        if cur:
            lines.append((cur, cur_w))
        return font, emo_h, lines

    # shrink the text (down to 75%) until emoji aren't stranded on their own line
    base = int(qc["font_size"])
    for size in range(base, int(base * 0.75) - 1, -2):
        font, emo_h, lines = layout(size)
        orphan = len(lines) > 1 and all(it[0] == "emoji" for it, _ in lines[-1][0])
        if not orphan:
            break
    if not lines:
        return None
    asc, desc = font.getmetrics()
    pad = 40
    line_h = int(max(asc + desc, emo_h) * 1.12) + 2 * stroke
    W, H = 1080, line_h * len(lines) + 2 * pad
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fg)
    for li, (line, lw) in enumerate(lines):
        x = (W - lw) / 2
        baseline = pad + li * line_h + stroke + asc + (line_h - 2 * stroke - asc - desc) / 2
        for (kind, obj, w, _), gap in line:
            x += gap
            if kind == "word":
                draw.text((x + stroke, baseline), obj, font=font, fill=qc["color"], anchor="ls",
                          stroke_width=stroke, stroke_fill=qc["outline_color"])
            else:
                y = int(baseline - asc * 0.92 + (asc * 0.92 + desc * 0.25 - obj.height) / 2)
                fg.alpha_composite(obj, (int(x), max(0, y)))
            x += w
    # soft drop shadow under everything
    alpha = fg.getchannel("A").filter(ImageFilter.GaussianBlur(8))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow.putalpha(alpha.point(lambda a: int(a * 0.6)))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.alpha_composite(shadow, (0, 6))
    out.alpha_composite(fg)
    out.save(path)
    return W, H


def quote_text(moment: dict, cfg: dict) -> str:
    q = (moment.get("quote") or moment.get("hook_line") or "").strip().strip('"“”')
    if not q:
        return ""
    if cfg["quote"].get("uppercase"):
        q = q.upper()
    if cfg["quote"].get("wrap_in_quotes", True):
        q = f"“{q}”"
    emojis = (moment.get("emojis") or "").strip()
    return f"{q} {emojis}".strip()


# --------------------------------------------------------------------------------------
# 4c. Render
# --------------------------------------------------------------------------------------

def measure_loudness(video: Path, start: float, dur: float, cfg: dict) -> dict | None:
    v = cfg["video"]
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
         "-vn", "-af", f"loudnorm=I={v['loudness_lufs']}:TP={v['true_peak']}:LRA=11:print_format=json",
         "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr or "", re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    try:
        if not math.isfinite(float(data["input_i"])):
            return None
    except (ValueError, KeyError):
        return None
    return data


def render_clip(video: Path, info: dict, moment: dict, handle: str, words: list[dict],
                out_mp4: Path, work: Path, cfg: dict) -> str:
    work.mkdir(parents=True, exist_ok=True)
    v = cfg["video"]
    fps = float(v.get("fps") or 30)
    start, end = moment["start"], min(moment["end"], info["duration"] or moment["end"])
    dur = end - start
    sw, sh = info["width"], info["height"]

    (work / "clip.ass").write_text(build_ass(words, start, dur, moment["hook_line"], handle, cfg),
                                   encoding="utf-8")

    mode = cfg.get("crop_mode", "face")
    target_ar = 9 / 16
    src_ar = sw / sh
    vf = None
    if abs(src_ar - target_ar) < 0.02:
        mode_used = "scale"
        vf = f"[0:v]scale=1080:1920:flags=lanczos,setsar=1,fps={fps:g}[pre]"
    elif mode == "face" and src_ar > target_ar:
        crop_w = int(sh * target_ar) // 2 * 2
        say(f"    tracking faces...")
        keys = face_track(video, start, dur, sw, crop_w, cfg)
        if keys:
            x0 = write_sendcmd(keys, dur, fps, work / "crop.cmd")
            mode_used = "face"
            vf = (f"[0:v]fps={fps:g},sendcmd=f=crop.cmd,crop@face=w={crop_w}:h={sh // 2 * 2}:"
                  f"x={int(x0) // 2 * 2}:y=0,scale=1080:1920:flags=lanczos,setsar=1[pre]")
        else:
            say("    no steady face found - using blurred-background layout")
    if vf is None:
        mode_used = "blur"
        vf = ("[0:v]split=2[bgs][fgs];"
              "[bgs]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
              "boxblur=luma_radius=12:luma_power=2,scale=1080:1920,eq=brightness=-0.06[bg];"
              "[fgs]scale=1080:1920:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps:g}[pre]")

    extra_inputs = []
    quote_png = None
    if cfg.get("caption_style") == "quote":
        qtext = quote_text(moment, cfg)
        size = render_quote_png(qtext, work / "quote.png", cfg) if qtext else None
        if size:
            quote_png = size
            extra_inputs = ["-i", "quote.png"]
    if quote_png:
        qy = int(cfg["quote"]["position"] * 1920 - quote_png[1] / 2)
        vf += f";[pre][1:v]overlay=0:{qy}:format=auto,ass=clip.ass[v]"
    else:
        vf += ";[pre]ass=clip.ass[v]"
    filters = vf
    maps = ["-map", "[v]"]
    if info["has_audio"]:
        lufs, tp = v["loudness_lufs"], v["true_peak"]
        meas = measure_loudness(video, start, dur, cfg)
        if meas:
            ln = (f"loudnorm=I={lufs}:TP={tp}:LRA=11:measured_I={meas['input_i']}:"
                  f"measured_TP={meas['input_tp']}:measured_LRA={meas['input_lra']}:"
                  f"measured_thresh={meas['input_thresh']}:offset={meas['target_offset']}:linear=true")
        else:
            ln = f"loudnorm=I={lufs}:TP={tp}:LRA=11"
        filters += f";[0:a:0]{ln},aresample=48000[a]"
        maps += ["-map", "[a]"]

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video), *extra_inputs, "-filter_complex", filters, *maps,
           "-c:v", "libx264", "-preset", v["preset"], "-crf", str(v["crf"]), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", v["audio_bitrate"], "-ar", "48000",
           "-movflags", "+faststart", str(out_mp4.resolve())]
    run(cmd, cwd=work)  # run inside the work folder so filter file paths need no escaping
    return mode_used


# --------------------------------------------------------------------------------------
# 5. Caption text files
# --------------------------------------------------------------------------------------

STOP = set("""a an the and or but so to of in on at for with from by is are was were be been being it
its this that these those i you he she we they me him her us them my your our their what which who whom
not no yes do does did have has had just like really very can could would should will about into than
then there here when where how why all any some more most other such only own same too also out up down
over again once because if as until while um uh yeah okay gonna know think going get got one thing things
people lot kind way""".split())


def clip_text(words: list[dict], start: float, end: float) -> str:
    return " ".join(w["word"] for w in words if w["start"] >= start - 0.05 and w["end"] <= end + 0.05)


def default_hashtags(text: str) -> list[str]:
    toks = [norm_word(t) for t in text.split()]
    counts: dict[str, int] = {}
    for t in toks:
        if len(t) > 3 and t not in STOP and t.isalpha():
            counts[t] = counts.get(t, 0) + 1
    topic = [f"#{t}" for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:2]]
    return topic + ["#shorts", "#fyp", "#reels"]


def clean_hashtags(tags: list[str], fallback_text: str) -> list[str]:
    out = []
    for t in tags or []:
        t = "#" + re.sub(r"[^\w]", "", t.lstrip("#"))
        if len(t) > 1 and t.lower() not in [o.lower() for o in out]:
            out.append(t)
    for t in default_hashtags(fallback_text):
        if len(out) >= 3:
            break
        if t.lower() not in [o.lower() for o in out]:
            out.append(t)
    return out[:5]


def make_caption(moment: dict, text: str) -> str:
    cap = moment.get("caption") or moment.get("hook_line") or text
    cap = re.sub(r"\s+", " ", cap).strip()
    if len(cap) > 149:
        cap = cap[:146].rsplit(" ", 1)[0].rstrip(",.;:") + "..."
    return cap


def write_post_txt(path: Path, moment: dict, text: str, source: str, handle: str) -> str:
    caption = make_caption(moment, text)
    tags = clean_hashtags(moment.get("hashtags", []), text)
    body = f"{caption}\n\n{' '.join(tags)}\n\nFull video: {source} by {handle}\n"
    path.write_text(body, encoding="utf-8")
    return caption


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

REPORT_FIELDS = ["video_title", "source", "creator_handle", "permission", "clip", "start", "end",
                 "duration", "start_seconds", "end_seconds", "score", "hook", "reason", "method",
                 "crop", "file"]


def process_source(row: dict, cfg: dict, args, used_names: set) -> list[dict]:
    downloads = (HERE / cfg["downloads_dir"]).resolve() if not Path(cfg["downloads_dir"]).is_absolute() \
        else Path(cfg["downloads_dir"])
    outroot = (HERE / cfg["output_dir"]).resolve() if not Path(cfg["output_dir"]).is_absolute() \
        else Path(cfg["output_dir"])

    say("\n[1/5] Getting the video")
    video, title = get_video(row["source"], downloads)
    info = probe(video)
    say(f"  {video.name}: {info['width']}x{info['height']}, {hms(info['duration'])}")

    say("[2/5] Transcribing")
    transcript = transcribe(video, cfg)
    words = all_words(transcript)
    if len(words) < 10:
        warn("Almost no speech found in this video - skipping it.")
        return []
    sentences = build_sentences(words)

    name = safe_name(title)
    base_name, k = name, 2
    while name in used_names:
        name = f"{base_name} ({k})"
        k += 1
    used_names.add(name)
    outdir = outroot / name
    outdir.mkdir(parents=True, exist_ok=True)

    say("[3/5] Finding the best moments")
    use_claude = bool(os.environ.get("ANTHROPIC_API_KEY")) and not args.no_claude
    method = "claude" if use_claude else "heuristic"
    sig = {"method": method, "n": cfg["clips_per_video"], "v": 2, "min": cfg["min_clip_seconds"],
           "max": cfg["max_clip_seconds"], "model": cfg["claude"]["model"] if use_claude else None,
           "transcript_model": transcript.get("model")}
    cache = outdir / "moments.json"
    moments = None
    if cache.exists() and not args.refind:
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("signature") == sig:
                moments = cached["moments"]
                say(f"  Reusing moments from {cache.name} (use --refind to search again)")
        except (json.JSONDecodeError, KeyError):
            pass
    if moments is None:
        moments = []
        if use_claude:
            moments = find_moments_claude(title, sentences, cfg)
            if not moments:
                warn("Claude returned no usable moments - falling back to the heuristic.")
                sig["method"] = "heuristic"
        if not moments:
            moments = find_moments_heuristic(video, sentences, words, cfg)
        moments.sort(key=lambda m: (-m["score"], m["start"]))
        cache.write_text(json.dumps({"signature": sig, "moments": moments}, indent=1, ensure_ascii=False),
                         encoding="utf-8")
    if not moments:
        warn("No clips found for this video.")
        return []
    for i, m in enumerate(moments, 1):
        say(f"  #{i} {hms(m['start'])} -> {hms(m['end'])} ({m['end'] - m['start']:.1f}s) "
            f"score {m['score']}: {m['hook_line']}")

    say(f"[4/5] Cutting {len(moments)} clips (+ caption .txt files)")
    results = []
    for i, m in enumerate(moments, 1):
        stem = f"clip_{i:02d}"
        out_mp4 = outdir / f"{stem}.mp4"
        work = outdir / ".work" / stem
        say(f"  {stem}.mp4 ...")
        t0 = time.time()
        mode_used = render_clip(video, info, m, row["creator_handle"], words, out_mp4, work, cfg)
        if not cfg.get("keep_temp_files") and not args.keep_temp:
            shutil.rmtree(work, ignore_errors=True)
        say(f"    done in {time.time() - t0:.0f}s ({mode_used} layout)")

        text = clip_text(words, m["start"], m["end"])
        write_post_txt(outdir / f"{stem}.txt", m, text, row["source"], row["creator_handle"])
        results.append({
            "video_title": title, "source": row["source"], "creator_handle": row["creator_handle"],
            "permission": row["permission"], "clip": stem, "start": hms(m["start"]), "end": hms(m["end"]),
            "duration": f"{m['end'] - m['start']:.1f}", "start_seconds": f"{m['start']:.2f}",
            "end_seconds": f"{m['end']:.2f}", "score": m["score"], "hook": m["hook_line"],
            "reason": m.get("reason", ""), "method": m.get("method", method), "crop": mode_used,
            "file": str(out_mp4),
        })
    if not (cfg.get("keep_temp_files") or args.keep_temp):
        shutil.rmtree(outdir / ".work", ignore_errors=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn long videos into short vertical clips.")
    ap.add_argument("sources", type=Path, help="CSV with columns: source, creator_handle, permission")
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--refind", action="store_true", help="ignore saved moments and search again")
    ap.add_argument("--no-claude", action="store_true", help="use the heuristic even if an API key is set")
    ap.add_argument("--keep-temp", action="store_true", help="keep .ass / crop files for debugging")
    args = ap.parse_args()

    check_tools()
    cfg = load_config(args.config)
    if not args.sources.exists():
        say(f"ERROR: {args.sources} not found.")
        sys.exit(1)
    rows = read_sources(args.sources)
    if not rows:
        say("Nothing to do: no rows with a source and a permission.")
        return
    say(f"clipfarm: {len(rows)} video(s) to process. Moment finder: "
        f"{'Claude API' if os.environ.get('ANTHROPIC_API_KEY') and not args.no_claude else 'built-in heuristic'}.")
    say("Reminder: nothing is posted automatically. Check every clip before you upload it.")

    outroot = HERE / cfg["output_dir"] if not Path(cfg["output_dir"]).is_absolute() else Path(cfg["output_dir"])
    outroot.mkdir(parents=True, exist_ok=True)
    report_rows, failures, used = [], [], set()
    for n, row in enumerate(rows, 1):
        say(f"\n=== Video {n}/{len(rows)}: {row['source']}  (credit {row['creator_handle']}) ===")
        try:
            report_rows += process_source(row, cfg, args, used)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going with the next video
            failures.append((row["source"], str(e)))
            say(f"  ERROR on this video: {e}\n  Moving on to the next one.")

    say("\n[5/5] Writing the report")
    report = outroot / "report.csv"
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        w.writeheader()
        w.writerows(report_rows)
    say(f"\nDone. {len(report_rows)} clip(s) made. Report: {report}")
    if failures:
        say(f"{len(failures)} video(s) failed:")
        for s, e in failures:
            say(f"  - {s}: {e.splitlines()[0] if e else 'unknown error'}")


if __name__ == "__main__":
    main()
