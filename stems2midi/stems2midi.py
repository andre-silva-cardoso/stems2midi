#!/usr/bin/env python3
"""stems2midi — split a song into stems and transcribe the bass stem to MIDI.

Usable three ways:

* CLI:      python stems2midi.py song.mp3 [-o out_dir] [options]
* Library:  from stems2midi import run_pipeline
* Plugin:   plugins/stems2midi/routes.py spawns this file as a subprocess with
            ``--json-progress`` so the heavy ML stack (PyTorch / Demucs) runs in
            its own interpreter and never blocks or bloats the FeedBack server.

Pipeline
────────
1. Source separation with Demucs. The default ``htdemucs_6s`` model yields six
   stems: drums, bass, other, vocals, guitar, piano. 4-stem models
   (``htdemucs``, ``htdemucs_ft``) are cleaner for bass/drums/vocals but have
   no dedicated guitar stem (guitar ends up in "other").
2. Optional backing track = sum of every stem except the ones removed
   (by default "bass"), handy for play-along practice.
3. Stem → MIDI:
   * ``pyin``  (default for bass) — monophonic pitch tracking (librosa pYIN)
     + onset-aware note segmentation. Robust for bass lines, no extra deps.
   * ``basic-pitch`` — Spotify's polyphonic transcriber, if installed. Better
     for chords (guitar/piano); for bass it is reduced to a monophonic line.
4. MIDI written with mido: one track, GM program 33 (Electric Bass, finger),
   tempo = detected BPM (or ``--bpm``), optional beat-grid quantisation.

Heavy imports (torch, demucs, librosa, basic_pitch) are lazy so ``--check``
and the plugin's status probe stay fast and never crash on a missing package.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import warnings
import logging
import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

__version__ = "2.2.3"

log = logging.getLogger("feedBack.plugin.stems2midi.core")

ProgressCB = Optional[Callable[[float, str, str], None]]  # (fraction 0..1, stage, message)

MODELS = {
    "htdemucs_6s": "6 stems: drums, bass, other, vocals, guitar, piano",
    "htdemucs": "4 stems: drums, bass, other, vocals (fast)",
    "htdemucs_ft": "4 stems, fine-tuned (best bass/drums/vocals, ~4x slower)",
    "roformer": "6 stems with BS-RoFormer SW (best bass; needs audio-separator, ~0.7 GB model)",
}
ROFORMER_MODEL = "BS-Roformer-SW.ckpt"
GUITAR_STANDARD = (40, 45, 50, 55, 59, 64)      # E2 A2 D3 G3 B3 E4
LEAD_XML = "lead_RS2.xml"        # audio-separator's name (jarredou's 6-stem BS-RoFormer)
DEFAULT_MODEL = "htdemucs_6s"
ALL_STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")

# General MIDI programs (0-based) per stem, used for the transcribed track.
GM_PROGRAMS = {
    "bass": 33,     # Electric Bass (finger)
    "guitar": 29,   # Overdriven Guitar
    "piano": 0,     # Acoustic Grand Piano
    "vocals": 52,   # Choir Aahs
    "other": 81,    # Lead 2 (sawtooth)
}

# Default pitch range per stem (note names, librosa notation).
PITCH_RANGES = {
    "bass": ("B0", "G4"),     # 5-string low B .. 24th fret on G
    "guitar": ("D2", "E6"),
    "piano": ("A0", "C8"),
    "vocals": ("C2", "C6"),
    "other": ("C1", "C7"),
}

# Transcription tuning (pYIN at 11025 Hz, hop 128 ≈ 11.6 ms). Chosen by a
# sweep over synthetic bass lines (plucked 16ths, octave jumps, full mix).
PYIN_FRAME = 1024
PYIN_MAX_TRANSITION = 35.92   # librosa default; higher values hurt on mixes
ONSET_NFFT = 512
ONSET_REL = 0.2      # onset peak threshold, fraction of the local maximum (benchmark-tuned; 0.3 until 1.9.4)
SOFT_ONSET_REL = 0.15  # weaker onsets: re-plucks of a ringing note, kept only with a pluck click (split_soft_repeats)
PYIN_BLOCK_S = 30.0  # progress granularity

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".wma", ".aiff", ".aif", ".opus", ".webm", ".mp4"}


# ─────────────────────────────────────────────────────────────────────────────
#  Data types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Note:
    start: float      # seconds
    end: float        # seconds
    pitch: int        # MIDI note number
    velocity: int = 90
    legato: bool = False      # started without its own attack (hammer-on/pull-off/slide)
    tech: str | None = None   # "slap" | "pop" (see apply_slap)
    string: int | None = None # string to play it on (0 = lowest), e.g. from a Guitar Pro tab

    @property
    def duration(self) -> float:
        return self.end - self.start


DEFAULT_STEMS = ("bass", "guitar", "drums", "vocals", "piano")   # saved by default (a model may lack some)


@dataclass
class Options:
    model: str = DEFAULT_MODEL
    device: str = "auto"                    # auto | cpu | cuda | mps
    stems: tuple = DEFAULT_STEMS            # stems to write ("all" expands)
    backing: bool = True                    # write a mix without `backing_remove`
    backing_remove: tuple = ("bass",)
    midi_stems: tuple = ("bass",)           # stems to transcribe
    engine: str = "auto"                    # auto | pyin | basic-pitch
    quantize: int = 0                       # 0 = off, else grid per whole note (8, 16, 32)
    bpm: float | None = None                # override tempo
    beats: list | None = None               # beat times from an earlier run (re-transcribing a result folder)
    downbeats: list | None = None           # their bars' first beats (Beat This!), from the earlier run
    beat_tracker: str = "auto"              # auto (Beat This! when installed) | beat_this | librosa
    fmin: str | None = None                 # override pitch range low (note name)
    fmax: str | None = None                 # override pitch range high
    min_note_ms: float = 60.0
    shifts: int = 1                         # Demucs test-time augmentation
    overlap: float = 0.25
    audio_format: str = "wav"               # wav | flac
    skip_separation: bool = False           # input already is the stem to transcribe
    repo: str | None = None                 # local folder with Demucs weights (offline)
    tuning: str | None = "auto"             # bass tuning for the tab ("auto" = 4-string E / E♭ / Drop D, "auto5" also 5-string B; None = no tab)
    slap: str | None = None                 # slap sections: "all" or "0:32-1:05, 130-162"
    rs_xml: bool = True                     # also write bass_RS2.xml (Rocksmith 2014) when there is a tab
    meta: dict = field(default_factory=dict)  # artist/title/album/year for the XML (default: from the file name)
    rs_shift: float = 0.0                   # move the XML this many seconds later (EOF lead-in silence)
    parts: str | None = None                # song parts, first occurrences: "verse=0:21-0:42, chorus=0:42-1:05"
    review: bool = True                     # check the bass transcription against its stem, bar by bar
    notes_from: str | None = None           # MusicXML/MIDI of another transcriber (AnthemScore…) for the bass
    notes_use: str = "all"                  # where: all | doubtful (bars the review flags) | "12-30, 1:02-1:30"
    notes_track: str | None = None          # Guitar Pro: track number (from 1) or name (default: the bass track)
    sections_from: str | None = None        # Guitar Pro with one example of each part (markers) → placed on the song
    only: str | None = None                 # the bass guitar plays only here: "2:50-5:15" / "40-90" (bars)
    sustained: bool = False                 # ballad: long notes, re-plucks only with a clear level rise
    phrase_bars: int = 4                    # Rocksmith phrases (Riff Repeater units) every N bars; 0 = per section
    lyrics: str | None = None               # lyrics text → vocals.ultrastar.txt + vocals_RS2.xml
    language: str | None = None             # lyrics language (pt, en…; None = guess)
    lyrics_aligner: str = "auto"            # auto | mms | simple
    keep_accents: bool = False              # lyrics files: keep ã, ç… (default: plain letters)
    five_string: str = "auto"               # 5-string tab in Rocksmith: auto | bass (4-string B) | rhythm (also a Rhythm XML)
    max_fret: int = 24
    suggest: bool = True                    # look for options worth a re-run (suggest.py)
    charter: str = ""                       # DLC Builder project author (charter name, e.g. ALSRC)
    tone: str = ""                          # base tone from DLC Builder's tone collection (name / "Artist - Title - Name")
    dlc_project: bool = True                # write a DLC Builder project (.rs2dlc) next to the XML
    fetch_meta: bool = False                # look up album art + lyrics (iTunes / LRCLIB) into the folder
    gp_export: bool = True                  # bass.gp5 (whole song, parts as markers) + bass.examples.gp5
    lead: bool = False                      # also a Lead arrangement from the guitar stem (one note at a time)
    lead_notes_from: str | None = None      # Guitar Pro / MIDI / MusicXML of the lead guitar (whole song)
    lead_sections_from: str | None = None   # Guitar Pro with one example of each part of the lead guitar
    lead_track: str | None = None           # their track: number (from 1) or name (default: the lead guitar track)
    rhythm_notes_from: str | None = None    # Guitar Pro tab with the rhythm guitar (chords) → rhythm_RS2.xml
    rhythm_bonus_from: str | None = None    # another tab of the rhythm guitar → rhythm_bonus_RS2.xml (Bonus)
    rhythm_bonus_track: str | None = None
    chord_roots: bool = True                # bass: a fifth where chords.txt's chord has no root → the root
    rhythm_track: str | None = None         # its track (default: named rhythm / acoustic, or the one with chords)
    rhythm_shapes: str = "both"             # both: as tabbed + an alternate with up3; up3 / top3 / full: one
    rhythm_tone: str = ""                   # the rhythm guitar's base tone: acoustic, collection name or song.rs2dlc:KEY
    rhythm: bool = False                    # a Rhythm arrangement drafted from the guitar stem (chords + strumming)
    chords: str = "auto"                    # its chords: a list, a chord sheet file, or auto
    strum: str = "auto"                     # its strumming: one bar of 1/16s (D U x P .), words, or auto
    drums_check: bool = True                # compare the bass attacks with the drums (bass.review.txt)
    picked: bool = False                    # played with a pick (Rocksmith bassPick)
    fewer_open: bool = False                # fretting: fretted notes over open strings (charter style)
    auto_sustained: bool = True             # most notes = held notes cut in pieces → transcribe as --sustained
    cents_min: float = 15.0                 # recording's A440 offset written as centOffset from this many cents
    feedpak: bool = True                    # Artist - Title.feedpak (FeedBack's own song package, stems)
    feedpak_dir: str = ""                   # also copy the .feedpak there (e.g. FeedBack's songs folder)


@dataclass
class Result:
    out_dir: str
    stems: dict = field(default_factory=dict)     # name -> file
    midi: dict = field(default_factory=dict)      # stem -> .mid
    notes: dict = field(default_factory=dict)     # stem -> .notes.json
    tabs: dict = field(default_factory=dict)      # stem -> .tab.txt
    rsxml: dict = field(default_factory=dict)     # stem -> Rocksmith 2014 arrangement XML
    review: dict = field(default_factory=dict)    # stem -> bars to review (.review.txt)
    lyrics: dict = field(default_factory=dict)    # ultrastar / xml file names, aligner, counts
    tuning: list | None = None                    # open-string MIDI pitches used for the tab
    bpm: float | None = None
    device: str | None = None
    model: str | None = None
    elapsed: float = 0.0
    warnings: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)  # [{"option", "value", "why"}] worth a re-run
    rerun: str = ""                                   # the re-run command with them
    project: str = ""                                 # DLC Builder project (.rs2dlc)
    feedpak: str = ""                                 # FeedBack package (.feedpak)
    gp: dict = field(default_factory=dict)            # "song" / "examples" → Guitar Pro 5 files
    fetched: dict = field(default_factory=dict)       # cover / lyrics files looked up on the web
    problems: list = field(default_factory=list)      # the worst signs: the result likely needs work


# ─────────────────────────────────────────────────────────────────────────────
#  Environment probe
# ─────────────────────────────────────────────────────────────────────────────

def _try_version(mod: str, dist: str | None = None):
    try:
        m = __import__(mod)
        v = getattr(m, "__version__", None)
        if v is None:
            from importlib.metadata import version
            v = version(dist or mod)
        return str(v)
    except Exception:
        return None


def _dist_version(dist: str):
    try:
        from importlib.metadata import version
        return str(version(dist))
    except Exception:
        return None


def find_ffmpeg() -> str | None:
    """ffmpeg (for m4a / aac / wma …): on the PATH, else $STEMS2MIDI_FFMPEG, else
    the one the installer put next to the venv (``INSTALAR.bat -FFmpeg`` →
    <install>\\ffmpeg\\…\\bin). A found one is put on this process's PATH so
    librosa / audioread and audio-separator see it too."""
    hit = shutil.which("ffmpeg")
    if hit:
        return hit
    cands = []
    env = os.environ.get("STEMS2MIDI_FFMPEG")
    if env:
        cands.append(Path(env))
    for root in (Path(sys.executable).resolve().parents[2] if len(Path(sys.executable).resolve().parents) > 2 else None,
                 Path(__file__).resolve().parent.parent):
        if root is not None and (root / "ffmpeg").is_dir():
            cands += sorted((root / "ffmpeg").glob("**/bin/ffmpeg.exe")) + sorted((root / "ffmpeg").glob("**/bin/ffmpeg"))
    for c in cands:
        c = c / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg") if c.is_dir() else c
        if c.is_file():
            os.environ["PATH"] = str(c.parent) + os.pathsep + os.environ.get("PATH", "")
            return str(c)
    return None


def check_environment() -> dict:
    """Report which optional dependencies are importable and which device
    Demucs would use. Never raises."""
    info = {
        "stems2midi": __version__,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "numpy": np.__version__,
        "torch": _try_version("torch"),
        "demucs": _try_version("demucs"),
        "audio_separator": _dist_version("audio-separator"),     # not imported: it loads torch + onnxruntime
        "librosa": _try_version("librosa"),
        "soundfile": _try_version("soundfile"),
        "mido": _try_version("mido"),
        "torchaudio": _try_version("torchaudio"),
        "pyphen": _try_version("pyphen"),
        "guitarpro": _try_version("guitarpro", "PyGuitarPro"),
        "basic_pitch": None,
        "ffmpeg": find_ffmpeg(),
        "cuda": False,
        "gpu": None,
        "mps": False,
    }
    try:
        import importlib.util
        if importlib.util.find_spec("basic_pitch") is not None:
            from importlib.metadata import version
            info["basic_pitch"] = version("basic-pitch")
    except Exception:
        info["basic_pitch"] = None
    if info["torch"]:
        try:
            import torch
            info["cuda"] = bool(torch.cuda.is_available())
            if info["cuda"]:
                info["gpu"] = torch.cuda.get_device_name(0)
            info["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:
            pass
    info["can_separate"] = bool(info["torch"] and info["demucs"] and info["soundfile"])
    info["can_transcribe"] = bool(info["librosa"] and info["mido"])
    info["device"] = "cuda" if info["cuda"] else ("mps" if info["mps"] else "cpu")
    try:
        info["lyrics_mms"] = bool(info["torchaudio"]) and _sibling("lyrics").mms_available()
    except Exception:
        info["lyrics_mms"] = False
    return info


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


# ─────────────────────────────────────────────────────────────────────────────
#  Audio I/O
# ─────────────────────────────────────────────────────────────────────────────

_MPG123_NOISE = re.compile(r"libmpg123|mpg123.*id3|process_comment|No comment text", re.I)


class quiet_decoder:
    """Hide libmpg123's notes about odd ID3 tags ("…id3.c:process_comment():587]
    error: No comment text / valid description?" — an MP3 with an empty comment
    tag). The C library prints them straight to stderr while libsndfile reads
    an MP3; they change nothing. Other stderr output is passed on."""

    def __enter__(self):
        import tempfile
        try:
            sys.stderr.flush()
            self._fd = os.dup(2)
            self._tmp = tempfile.TemporaryFile()
            os.dup2(self._tmp.fileno(), 2)
        except (OSError, ValueError, AttributeError):
            self._fd = None
        return self

    def __exit__(self, *exc):
        if self._fd is None:
            return False
        try:
            os.dup2(self._fd, 2)
            os.close(self._fd)
            self._tmp.seek(0)
            text = self._tmp.read().decode("utf-8", "replace")
            self._tmp.close()
            keep = [ln for ln in text.splitlines() if ln.strip() and not _MPG123_NOISE.search(ln)]
            if keep:
                print("\n".join(keep), file=sys.stderr)
        except (OSError, ValueError):
            pass
        return False


class mp3_without_tags:
    """An MP3's audio without its ID3v2 tag, as a temporary copy — libmpg123
    complains about odd tags (an empty comment) on stderr, and on Windows that
    can't be hidden from Python. Other files: the file itself."""

    def __init__(self, path: str | Path):
        self.path, self._tmp = str(path), None

    def __enter__(self) -> str:
        if not self.path.lower().endswith(".mp3"):
            return self.path
        try:
            with open(self.path, "rb") as f:
                head = f.read(10)
                if len(head) < 10 or head[:3] != b"ID3":
                    return self.path
                size = (head[6] << 21) | (head[7] << 14) | (head[8] << 7) | head[9]
                f.seek(10 + size + (10 if head[5] & 0x10 else 0))
                import tempfile
                fd, self._tmp = tempfile.mkstemp(suffix=".mp3", prefix="s2m_")
                with os.fdopen(fd, "wb") as out:
                    shutil.copyfileobj(f, out, 1 << 20)
            return self._tmp
        except OSError:
            self._cleanup()
            return self.path

    def _cleanup(self):
        if self._tmp:
            try:
                os.unlink(self._tmp)
            except OSError:
                pass
            self._tmp = None

    def __exit__(self, *exc):
        self._cleanup()
        return False


def load_audio(path: str | Path, samplerate: int, channels: int = 2) -> np.ndarray:
    """Decode any common audio file to float32 ``(channels, samples)`` at
    ``samplerate``. Tries soundfile (libsndfile ≥1.1 reads MP3), then librosa
    (audioread / ffmpeg), then a direct ffmpeg pipe."""
    path = str(path)
    data, sr = None, None
    errors = []
    try:
        import soundfile as sf
        with quiet_decoder(), mp3_without_tags(path) as plain:
            d, sr = sf.read(plain, dtype="float32", always_2d=True)
        data = d.T
    except Exception as e:  # unsupported container (m4a, wma…)
        errors.append(f"soundfile: {e}")
    if data is None:
        find_ffmpeg()                      # puts the installer's ffmpeg on PATH for audioread too
        try:
            import librosa
            d, sr = librosa.load(path, sr=None, mono=False)
            data = np.atleast_2d(d).astype(np.float32)
        except Exception as e:
            errors.append(f"librosa: {e}")
    ff = find_ffmpeg() if data is None else None
    if data is None and ff:
        try:
            raw = subprocess.run(
                [ff, "-v", "error", "-i", path, "-f", "f32le", "-ac", str(channels),
                 "-ar", str(samplerate), "-"],
                capture_output=True, check=True,
            ).stdout
            data = np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).T.copy()
            sr = samplerate
        except Exception as e:
            errors.append(f"ffmpeg: {e}")
    if data is None:
        raise RuntimeError("Could not decode audio file. Install ffmpeg for m4a/aac/wma "
                           "(ATUALIZAR.bat -FFmpeg). " + " | ".join(errors))

    # channel layout
    if data.shape[0] == 1 and channels == 2:
        data = np.repeat(data, 2, axis=0)
    elif data.shape[0] > channels:
        data = data[:channels] if channels > 1 else data.mean(axis=0, keepdims=True)
    elif channels == 1 and data.shape[0] > 1:
        data = data.mean(axis=0, keepdims=True)

    if sr != samplerate:
        data = resample(data, sr, samplerate)
    return np.ascontiguousarray(data, dtype=np.float32)


def resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return data
    try:
        import soxr  # fast, ships with librosa
        return soxr.resample(data.T, sr_from, sr_to).T.astype(np.float32)
    except Exception:
        pass
    try:
        import julius, torch  # ships with demucs
        return julius.resample_frac(torch.from_numpy(data), sr_from, sr_to).numpy()
    except Exception:
        pass
    import librosa
    return librosa.resample(data, orig_sr=sr_from, target_sr=sr_to)


def write_audio(path: Path, data: np.ndarray, samplerate: int, fmt: str = "wav") -> Path:
    """Write ``(channels, samples)`` float audio. Rescales if it would clip."""
    import soundfile as sf
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.999:
        data = data * (0.999 / peak)
    path = path.with_suffix("." + fmt)
    subtype = "PCM_24" if fmt in ("wav", "flac") else None
    sf.write(str(path), data.T, samplerate, subtype=subtype)
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Source separation (Demucs)
# ─────────────────────────────────────────────────────────────────────────────

def _load_demucs_model(name: str, repo: str | None = None):
    from demucs.pretrained import get_model
    model = get_model(name, repo=Path(repo) if repo else None)
    model.eval()
    return model


def roformer_dir(repo: str | None = None) -> Path:
    """Where audio-separator keeps its models: --repo, $STEMS2MIDI_MODELS, or a
    folder per user (not audio-separator's /tmp default, which gets cleared)."""
    if repo:
        return Path(repo)
    env = os.environ.get("STEMS2MIDI_MODELS")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) / "stems2midi" / "models") if base else Path.home() / ".cache" / "stems2midi" / "models"


def separate_roformer(input_path: str | Path, device: str = "auto", progress: ProgressCB = None,
                      repo: str | None = None, model_file: str = ROFORMER_MODEL) -> tuple[dict, int, str]:
    """BS-RoFormer SW (6 stems) through the audio-separator package. Same
    return as :func:`separate`. The model (~0.7 GB) is downloaded on the first
    run into :func:`roformer_dir`."""
    import tempfile
    try:
        from audio_separator.separator import Separator
    except ImportError as e:
        raise RuntimeError(f"the roformer model needs the audio-separator package ({e}): run "
                           "INSTALAR.bat -Roformer (or pip install \"audio-separator[cpu]\" audioread in the "
                           "engine's Python)") from e
    cb = progress or (lambda *_: None)
    dev = resolve_device(device)
    mdir = roformer_dir(repo)
    mdir.mkdir(parents=True, exist_ok=True)
    have = (mdir / model_file).is_file()
    cb(0.0, "model", f"Loading BS-RoFormer ({model_file})…" if have else
       f"Downloading BS-RoFormer ({model_file}, ~0.7 GB, first run only) to {mdir}…")

    class _Separator(Separator):
        # audio-separator insists on ffmpeg only to read/write audio through pydub; we
        # hand it a WAV and let it write with soundfile, so ffmpeg isn't needed
        def check_ffmpeg_installed(self):
            if shutil.which("ffmpeg"):
                super().check_ffmpeg_installed()

        # it checks the SHA-256 of the 0.7 GB model on every run (looks like a new
        # download): once a file has passed, it is remembered by size + date
        def verify_model_file_checksum(self, path, filename=None):
            p = Path(path)
            mark = p.with_name(p.name + ".verified")
            final = not p.name.endswith(".partial")
            try:
                st = p.stat()
                sig = f"{st.st_size}:{int(st.st_mtime)}"
            except OSError:
                sig = ""
            if final and sig and mark.is_file() and mark.read_text() == sig:
                return True
            ok = super().verify_model_file_checksum(path, filename)
            if ok and final and sig:
                try:
                    mark.write_text(sig)
                except OSError:
                    pass
            return ok

        def download_file_if_not_exists(self, url, output_path, verify_checksum=False):
            if not os.path.isfile(output_path):
                cb(0.01, "model", f"Downloading {Path(output_path).name} (first run only)…")
            return super().download_file_if_not_exists(url, output_path, verify_checksum)

    with tempfile.TemporaryDirectory(prefix="s2m_rof_") as tmp:
        cb(0.0, "decode", "Decoding audio…")
        wav = write_audio(Path(tmp) / "input", load_audio(input_path, 44100, channels=2), 44100, "wav")
        out_dir = Path(tmp) / "out"
        out_dir.mkdir()
        # its log lines aren't errors (e.g. "CUDAExecutionProvider not available in ONNXruntime":
        # ONNX isn't used by RoFormer, which runs on PyTorch / the GPU) — keep only real errors
        logging.getLogger("audio_separator").setLevel(logging.ERROR)
        sep = _Separator(log_level=logging.ERROR, model_file_dir=str(mdir), output_dir=str(out_dir),
                         output_format="WAV", sample_rate=44100, use_soundfile=True)
        sep.load_model(model_filename=model_file)
        cb(0.05, "separate", f"Separating stems with BS-RoFormer on {dev.upper()} (no progress shown)…")
        names = {k: k.lower() for k in ("Vocals", "Drums", "Bass", "Other", "Guitar", "Piano")}
        files = sep.separate(str(wav), names)
        tmp = out_dir
        stems = {}
        for f in files:
            p = Path(f) if Path(f).is_absolute() else Path(tmp) / Path(f).name
            stem = p.stem.lower()
            stem = next((k for k in ALL_STEMS if stem == k or f"({k})" in stem), stem)
            stems[stem] = load_audio(p, 44100, channels=2)
    if "bass" not in stems:
        raise RuntimeError(f"{model_file} gave no bass stem (got {', '.join(stems) or 'nothing'})")
    n = max(a.shape[1] for a in stems.values())
    stems = {k: np.pad(a, ((0, 0), (0, n - a.shape[1]))) for k, a in stems.items()}
    cb(1.0, "separate", "Separated.")
    return stems, 44100, dev


EMPTY_STEM_DB = 50.0   # bass stem's low end this far under the song's: the separator gave (almost) nothing


def empty_bass_gap(stems: dict, sr: int) -> float | None:
    """How many dB the bass stem's low end (40-250 Hz) is under the song's
    (the sum of the stems), over the whole song; None when there's no bass
    stem or the song has no low end to speak of."""
    if "bass" not in stems or len(stems) < 2:
        return None
    sg = _sibling("suggest")
    mono = {k: sg._mono(v, sr) for k, v in stems.items()}
    n = min(len(x) for x in mono.values())
    mix = np.sum([x[:n] for x in mono.values()], axis=0)
    em, eb = float(sg.low_end_frames(mix).mean()), float(sg.low_end_frames(mono["bass"][:n]).mean())
    if em <= 1e-9:
        return None
    return float(10 * np.log10(em / max(eb, 1e-14)))


PROBLEMS_FILE = "_PROBLEMS.txt"   # in a result folder with problems: easy to find in a batch
PROBLEM_EMPTY_DB = 30.0           # bass stem's low end this far under the song's
PROBLEM_BAD_SHARE = 0.25          # review: this share of the bars "likely wrong"
PROBLEM_HIGH_SHARE = 0.30         # bass notes above the 12th fret (the stem holds guitar / voice)


def find_problems(*, quality: str = "", bass_gap: float | None = None, review: list | None = None,
                  tab_stats: dict | None = None, notes: int | None = None) -> list[str]:
    """The signs that a result likely needs a lot of work (or a better source)."""
    out = []
    if quality:
        out.append(quality)
    if bass_gap is not None and bass_gap >= PROBLEM_EMPTY_DB:
        out.append(f"The bass stem is nearly empty ({bass_gap:.0f} dB under the song's low end): the notes "
                   "are probably other instruments. A better copy of the song, another separator "
                   "(--skip-separation with its bass stem) or a tab (--notes-from) is needed.")
    if review:
        bad = sum(b.get("level") == "bad" for b in review)
        rel = any(b.get("relative") for b in review)
        if rel or bad >= PROBLEM_BAD_SHARE * len(review):
            out.append(f"Review: {bad} of {len(review)} bars likely wrong"
                       + (" and the stem is hard to read (most bars look doubtful)" if rel else "")
                       + " — check the whole song, not only the listed bars.")
    if tab_stats and notes:
        hi = int(tab_stats.get("above_12") or 0)
        if hi >= PROBLEM_HIGH_SHARE * notes:
            out.append(f"{hi} of {notes} bass notes above the 12th fret: the stem probably holds guitar, "
                       "piano or voice rather than bass.")
    return out


def write_problems(folder: Path, problems: list[str], song: str = "") -> None:
    """_PROBLEMS.txt in the result folder (removed when a later run finds none)."""
    f = Path(folder) / PROBLEMS_FILE
    if problems:
        f.write_text((f"{song}\n" if song else "") + "".join(f"- {x}\n" for x in problems), encoding="utf-8")
    elif f.is_file():
        try:
            f.unlink()
        except OSError:
            pass


def input_quality(path: str | Path) -> str:
    """A warning for a low-quality source (mono, under 32 kHz or a low bit
    rate): the separators are trained on full-band stereo music."""
    try:
        import soundfile as sf
        info = sf.info(str(path))
    except Exception:  # noqa: BLE001 — only a hint
        return ""
    bits = []
    if info.samplerate and info.samplerate < 32000:
        bits.append(f"{info.samplerate} Hz")
    if info.channels == 1:
        bits.append("mono")
    try:
        kbps = Path(path).stat().st_size * 8 / 1000 / max(1.0, float(info.duration)) * (
            1.0 if str(info.format).upper().startswith(("MP3", "MPEG", "OGG")) else 0.0)
    except (OSError, ValueError, TypeError):
        kbps = 0.0
    if 0 < kbps < 96:
        bits.append(f"~{kbps:.0f} kb/s")
    if not bits:
        return ""
    return ("The source file is low quality (" + ", ".join(bits) + "): the separation and the transcription "
            "suffer — a better copy of the song (44.1 kHz stereo, ≥ 192 kb/s) gives better stems.")


def separate(input_path: str | Path, model_name: str = DEFAULT_MODEL, device: str = "auto",
             shifts: int = 1, overlap: float = 0.25, progress: ProgressCB = None,
             repo: str | None = None, _model=None) -> tuple[dict, int, str]:
    """Run Demucs on ``input_path``. Returns ``({stem: (ch, n) ndarray}, sr, device)``.

    ``_model`` lets tests inject an (untrained) model without downloading weights.
    """
    if model_name == "roformer" and _model is None:
        return separate_roformer(input_path, device, progress, repo)
    import inspect
    import torch
    from demucs.apply import BagOfModels, apply_model

    cb = progress or (lambda *_: None)
    cb(0.0, "model", f"Loading Demucs model '{model_name}' (first run downloads it)…")
    model = _model if _model is not None else _load_demucs_model(model_name, repo)
    sr = int(model.samplerate)
    n_ch = int(getattr(model, "audio_channels", 2))

    cb(0.0, "decode", "Decoding audio…")
    wav = load_audio(input_path, sr, channels=n_ch)
    ref = wav.mean(axis=0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    mix = torch.from_numpy((wav - mean) / std)[None]

    # ── progress accounting ──────────────────────────────────────────────
    n_models = len(model.models) if isinstance(model, BagOfModels) else 1
    if isinstance(model, BagOfModels):
        seg = min(float(getattr(m, "segment", 8.0) or 8.0) for m in model.models)
    else:
        seg = float(getattr(model, "segment", 8.0) or 8.0)
    stride = max(1, int((1 - overlap) * int(sr * seg)))
    n_chunks = max(1, math.ceil(mix.shape[-1] / stride))
    total = n_models * max(1, shifts) * n_chunks
    done = {"n": 0, "t": 0.0}

    def _tick():
        done["n"] += 1
        now = time.monotonic()
        if now - done["t"] > 0.4 or done["n"] >= total:
            done["t"] = now
            cb(min(1.0, done["n"] / total), "separate", f"Separating stems… ({done['n']}/{total})")

    kwargs = dict(shifts=shifts, split=True, overlap=overlap)
    supports_cb = "callback" in inspect.signature(apply_model).parameters
    patched = None
    if supports_cb:  # demucs ≥ 4.1
        kwargs["callback"] = lambda d: _tick() if d.get("state") == "end" else None
    else:            # demucs 4.0.x: hijack its tqdm progress bar
        import demucs.apply as dapply

        class _Bar:
            @staticmethod
            def tqdm(it, **_kw):
                for x in it:
                    yield x
                    _tick()

        patched = dapply.tqdm
        dapply.tqdm = _Bar
        kwargs["progress"] = True

    dev = resolve_device(device)
    cb(0.0, "separate", f"Separating stems on {dev.upper()}…")
    try:
        try:
            with torch.no_grad():
                out = apply_model(model, mix, device=dev, **kwargs)[0]
        except RuntimeError as e:  # CUDA OOM → retry on CPU
            if dev != "cpu" and "out of memory" in str(e).lower():
                log.warning("GPU out of memory, retrying on CPU")
                cb(0.0, "separate", "GPU out of memory — retrying on CPU…")
                torch.cuda.empty_cache()
                done["n"] = 0
                dev = "cpu"
                with torch.no_grad():
                    out = apply_model(model, mix, device="cpu", **kwargs)[0]
            else:
                raise
    finally:
        if patched is not None:
            import demucs.apply as dapply
            dapply.tqdm = patched

    out = out * std + mean
    stems = {name: out[i].cpu().numpy() for i, name in enumerate(model.sources)}
    return stems, sr, dev


# ─────────────────────────────────────────────────────────────────────────────
#  Monophonic transcription (pYIN + onset-aware segmentation)
# ─────────────────────────────────────────────────────────────────────────────

def estimate_tuning(midi_f: np.ndarray, rms_db: np.ndarray, gate_db: float = -30.0) -> float:
    """Global tuning offset in semitones (−0.5…0.5): circular mean of how far
    the loud voiced frames sit from equal temperament. Recordings are often
    10–30 cents off A440; without this, ±1-semitone flicker splits notes."""
    ok = np.isfinite(midi_f) & (rms_db > gate_db)
    if ok.sum() < 50:
        return 0.0
    frac = midi_f[ok] - np.round(midi_f[ok])
    return float(np.angle(np.mean(np.exp(2j * np.pi * frac))) / (2 * np.pi))


AUTO_SUSTAINED_SHARE = 0.5   # this share of the notes = one held note cut in pieces → --sustained by itself
TUNING_MIN_CENTS = 15   # a recording this far from A440 (A444 / A436) gets a cent offset (--cents-min)


def notes_cents(y: np.ndarray, sr: int, notes, max_notes: int = 80) -> int | None:
    """How far the recording sits from A440, in cents (−50…+50), measured
    against the transcribed notes themselves: the pitch heard during each long
    note minus the note. Tape-speed recordings are often 20–50 cents off —
    the tab is right, but a bass tuned to A440 sounds out of tune with the song
    unless the tuner gets the offset (Rocksmith / FeedBack centOffset).
    ``notes``: (start, duration, midi) tuples. None when too few notes to say."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    long_ = sorted((n for n in notes if n[1] >= 0.25 and 20 <= n[2] <= 90), key=lambda n: -n[1])[: max_notes * 3]
    if len(long_) < 8:
        return None
    long_ = sorted(long_, key=lambda n: n[0])[:: max(1, len(long_) // max_notes)][:max_notes]
    tsr = 11025
    devs = []
    for t, d, m in long_:
        a, b = int((t + 0.04) * sr), int((t + min(d, 0.6)) * sr)
        seg = y[max(0, a): b]
        if seg.size < sr * 0.18:
            continue
        seg = librosa.resample(seg, orig_sr=sr, target_sr=tsr) if sr != tsr else seg
        frame = 2048 if m < 40 else 1024
        if seg.size < frame + 256:
            continue
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            f0, v, _p = librosa.pyin(seg, fmin=librosa.midi_to_hz(m - 6), fmax=librosa.midi_to_hz(m + 6),
                                     sr=tsr, frame_length=frame, hop_length=256, center=False)
            dv = 69 + 12 * np.log2(f0[v & np.isfinite(f0)] / 440.0) - m
        dv = dv[np.abs(dv) < 0.9]                       # the note itself, not a neighbour
        if dv.size >= 3:
            devs.append(float(np.median(dv)))
    if len(devs) < 8:
        return None
    c = float(np.median(devs))
    return int(round(max(-0.5, min(0.5, c)) * 100))


def ensure_tuning_cents(notes_json: Path, again: bool = False) -> int | None:
    """Result folders from before 1.8.8 have no ``tuning_cents``: measure it
    from the stem next to the notes (bass.wav / guitar.wav) and keep it in the
    notes file, so the XML / feedpak get the cent offset without a re-run."""
    notes_json = Path(notes_json)
    try:
        pl = json.loads(notes_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "tuning_cents" in pl and not again:
        return pl["tuning_cents"]
    stem = str(pl.get("stem") or notes_json.name.split(".")[0])
    wav = next((notes_json.with_name(f"{stem}{ext}") for ext in (".wav", ".flac")
                if notes_json.with_name(f"{stem}{ext}").is_file()), None)
    if wav is None or not pl.get("notes"):
        return None
    y = load_audio(wav, 22050, channels=1)[0]
    cents = notes_cents(y, 22050, [(float(n["t"]), float(n.get("d", 0)), int(n.get("m0") or n["m"]))
                                   for n in pl["notes"] if "m" in n])
    if cents is None:
        return None
    pl["tuning_cents"] = cents
    notes_json.write_text(json.dumps(pl, indent=1), encoding="utf-8")
    return cents


def recheck_folder(folder: Path, shift: float = 0.0, cents_min: float = TUNING_MIN_CENTS) -> list[str]:
    """``--recheck``: this version's checks on a finished result folder, without
    separating or transcribing again — the recording's distance from A440, the
    review (bass.review.txt) and bass vs drums (when the folder kept a drums
    stem). The notes stay as they are; the Rocksmith XML / feedpak are written
    again afterwards as for any folder run. Returns the lines to print."""
    folder = Path(folder)
    nj = folder / "bass.notes.json"
    lines: list[str] = []
    if not nj.is_file():
        return ["Recheck: no bass.notes.json in this folder."]
    cents = ensure_tuning_cents(nj, again=True)
    if cents is not None:
        lines.append(f"Tuning: the recording is {recording_cents_text(cents)}"
                     + (f" — centOffset {cents:+d} in the XML / feedpak." if abs(cents) >= cents_min
                        else f" — under {cents_min:g} cents (--cents-min), no cent offset."))
    pl = json.loads(nj.read_text(encoding="utf-8"))
    if not pl.get("notes") or not pl.get("tuning"):
        return lines + ["Recheck: no tab in bass.notes.json (nothing to review)."]
    wav = next((folder / f"bass.{e}" for e in ("wav", "flac") if (folder / f"bass.{e}").is_file()), None)
    if wav is None:
        return lines + ["Recheck: no bass stem (bass.wav) in the folder — review not done."]
    sr = 22050
    y = load_audio(wav, sr, channels=1)[0]
    rx, rv = _sibling("rsexport"), _sibling("review")
    checked = rv.review(y, sr, pl["notes"], rv.bars_from_beat_map(rx.beat_map_for(pl)),
                        cents=pl.get("tuning_cents") or 0)
    if shift:
        xd = [t for t, m in rx.beat_map_for(pl, shift=shift) if m > 0]
        for b in checked:
            b["bar"] = 1 + int(np.argmin(np.abs(np.array(xd) - (b["t"] + shift))))
    pl["review"] = checked
    rtext = rv.report(checked, shift)
    try:
        segs = pl.get("parts_auto")
        if segs is None:
            mix = result_audio(folder, sr)
            if mix is not None:
                segs = auto_parts(mix, sr, pl)
                pl["parts_auto"] = segs
        if segs:
            rtext += _sibling("structure").review_text(segs, checked, shift)
    except Exception as e:  # noqa: BLE001 — an extra
        log.debug("song parts for the review: %s", e)
    nb = sum(b["level"] == "bad" for b in checked)
    nc = sum(b["level"] == "check" for b in checked)
    lines.append(f"Review: {nb} bar(s) likely wrong, {nc} worth a check (of {len(checked)}) — bass.review.txt.")
    dpath = next((folder / f"drums.{e}" for e in ("wav", "flac") if (folder / f"drums.{e}").is_file()), None)
    if dpath is not None and pl.get("beats"):
        try:
            dc = _sibling("drumcheck")
            kick, hits = dc.drum_onsets(load_audio(dpath, sr, channels=1)[0], sr)
            c = dc.check([n["t"] - rx.ADVANCE_S for n in pl["notes"]], kick, hits, pl["beats"])
            pl["drums_check"] = {k: v for k, v in c.items() if k != "away"} | {"away": len(c["away"])}
            lines.append(dc.verdict(c)[0])
            rtext += dc.report(c, shift)
        except Exception as e:  # noqa: BLE001
            lines.append(f"Bass vs drums not compared: {e}")
    elif pl.get("drums_check"):
        lines.append("Bass vs drums: kept from the transcription (no drums stem in the folder to check again).")
        try:                                   # keep that block of the earlier bass.review.txt
            prev = (folder / "bass.review.txt").read_text(encoding="utf-8")
            i = prev.find("\nBass vs drums\n")
            if i >= 0:
                rtext = rtext.rstrip("\n") + "\n" + prev[i:]
        except OSError:
            pass
    else:
        lines.append("Bass vs drums: no drums stem in the folder (keep it with --stems all next time).")
    (folder / "bass.review.txt").write_text(rtext, encoding="utf-8")
    nj.write_text(json.dumps(pl, indent=1), encoding="utf-8")
    gap, quality = None, ""
    try:
        back = next((p for p in sorted(folder.glob("backing_no_*")) if p.suffix.lower() in (".wav", ".flac")), None)
        if back is not None:
            gap = empty_bass_gap({"bass": y[None, :], "backing": load_audio(back, sr, channels=1)}, sr)
        src = folder.parent / str(pl.get("source") or "")
        if pl.get("source") and src.is_file():
            quality = input_quality(src)
    except Exception as e:  # noqa: BLE001 — a check
        log.debug("recheck problems: %s", e)
    problems = find_problems(quality=quality, bass_gap=gap, review=checked, tab_stats=pl.get("tab_stats"),
                             notes=len(pl["notes"]))
    write_problems(folder, problems, str(pl.get("source") or folder.name))
    try:
        sj = folder / "stems2midi.json"
        if sj.is_file():
            info = json.loads(sj.read_text(encoding="utf-8"))
            info["problems"] = problems
            sj.write_text(json.dumps(info, indent=2), encoding="utf-8")
    except (OSError, ValueError):
        pass
    lines += [f"PROBLEM: {x}" for x in problems]
    if problems:
        lines.append(f"!!! {len(problems)} PROBLEM(S) — listed in {folder.name}{os.sep}{PROBLEMS_FILE}")
    return lines


def recording_cents_text(cents: int) -> str:
    """'+44 cents above A440 (A4 = 451.4 Hz)'."""
    return (f"{cents:+d} cents {'above' if cents > 0 else 'below'} A440 "
            f"(A4 = {440 * 2 ** (cents / 1200):.1f} Hz)")


def pick_onsets(env: np.ndarray, rms_db: np.ndarray, hop_s: float, rel: float = 0.3,
                rel_typical: float = 0.5, rise_db: float = 3.0, win_s: float = 2.0,
                wait_s: float = 0.06, gate_db: float = -42.0, percentile: float = 90.0,
                rise_curve: np.ndarray | None = None) -> list[int]:
    """Attack frames from the onset-strength curve, two-tier.

    * **Strong** attacks: the peak reaches `rel` of the loudest attack within
      ±`win_s` and rises `rel` above its recent floor.
    * **Weaker** attacks (re-plucks of the same note right after a big one,
      fast repeated 8ths/16ths): the peak reaches `rel_typical` of the
      *typical* attack height nearby (`percentile` of the local peaks) and the
      level actually rises ≥ `rise_db` (measured on `rise_curve`, a short
      23 ms-frame level in dB, when given) — that rise is what separates a
      real re-pluck from flux wiggles inside a ringing note.

    Tuned on five hand-made charts (benchmark.py): mean note-sequence F1
    0.73 → 0.76, with fast repeated-note songs 0.64 → 0.81.
    """
    import bisect
    from scipy.ndimage import maximum_filter1d

    env = np.asarray(env, dtype=float)
    n = len(env)
    w = max(3, int(win_s / hop_s))
    en_max = env / (maximum_filter1d(env, size=2 * w + 1) + 1e-9)
    pk = np.flatnonzero((env[1:-1] >= env[:-2]) & (env[1:-1] >= env[2:])) + 1
    pv = env[pk]
    wait = max(1, int(round(wait_s / hop_s)))
    rw = 4
    peaks: list[int] = []
    for i in range(2, n - 2):
        v = env[i]
        if v < env[i - 1] or v < env[i + 1] or v < env[i - 2] or v < env[i + 2]:
            continue
        if rms_db[min(len(rms_db) - 1, i + 3)] < gate_db:
            continue
        ok = en_max[i] >= rel and en_max[i] - np.median(en_max[max(0, i - 12):i]) >= rel
        if not ok:
            lo, hi = bisect.bisect_left(pk, i - w), bisect.bisect_right(pk, i + w)
            typical = float(np.percentile(pv[lo:hi], percentile)) if hi > lo else float(env.max() or 1.0)
            if v / (typical + 1e-9) >= rel_typical:
                rc = rms_db if rise_curve is None else rise_curve
                before = float(np.min(rc[max(0, i - rw):i + 1]))
                after = float(np.max(rc[i:min(n, i + rw + 1)]))
                ok = after - before >= rise_db
        if not ok:
            continue
        if peaks and i - peaks[-1] < wait:
            if v > env[peaks[-1]]:
                peaks[-1] = i
            continue
        peaks.append(i)
    return peaks


def segment_by_onsets(midi_f: np.ndarray, rms_db: np.ndarray, onsets: Sequence[int], hop_s: float,
                      min_note_s: float = 0.05, body_s: float = 0.11, release_db: float = 18.0,
                      legato_s: float = 0.09, tuning: float | None = None) -> list[Note]:
    """Onset-first note segmentation (one note per attack).

    For each attack: pitch = median of the tuning-corrected pitch track over
    the first ~110 ms (the fretted note — slides and the flat drift of a
    dying string come later and are ignored); end = next attack, a
    `release_db` drop from the attack level, or the string going unvoiced.
    A new pitch that holds ≥ `legato_s` without a new attack becomes its own
    note (hammer-on / pull-off / slide). Attacks with no pitch (dead/ghost
    notes) are skipped.

    Benchmarked against hand-made charts (benchmark.py): note-sequence F1
    0.73 → 0.81 and 0.70 → 0.80 on two songs vs. the earlier pitch-run
    segmentation (mean 0.77 over five songs).
    """
    from scipy.ndimage import median_filter

    n = midi_f.size
    tun = estimate_tuning(midi_f, rms_db) if tuning is None else tuning
    mc = midi_f - tun
    lab = np.where(np.isfinite(mc), np.round(mc), -1).astype(int)
    lab = median_filter(lab, size=5, mode="nearest")
    min_f = max(1, int(round(min_note_s / hop_s)))
    body = max(3, int(round(body_s / hop_s)))
    leg = max(2, int(round(legato_s / hop_s)))
    ref = float(np.nanmax(rms_db)) if rms_db.size else 0.0
    ons = sorted(set(int(o) for o in onsets if 0 <= int(o) < n))
    notes: list[Note] = []

    def add(a: int, b: int, p: int, vel: int, legato: bool = False):
        if b - a >= min_f:
            notes.append(Note(round(a * hop_s, 4), round(b * hop_s, 4), int(p), vel, legato))

    for k, s in enumerate(ons):
        lim = ons[k + 1] if k + 1 < len(ons) else min(n, s + int(4.0 / hop_s))
        if lim - s < min_f:
            continue
        pk = float(np.max(rms_db[s:min(lim, s + 8)]))
        e, unv = lim, 0
        for j in range(s + 3, lim):
            if rms_db[j] < pk - release_db:
                e = j
                break
            unv = unv + 1 if not np.isfinite(mc[j]) else 0
            if unv >= 4 and j - s > body:
                e = j - 3
                break
        b0, b1 = s + 2, min(e, s + body)
        vals = mc[b0:b1]
        vals = vals[np.isfinite(vals)]
        if vals.size < 3:
            vals = mc[s:e]
            vals = vals[np.isfinite(vals)]
            if vals.size < 3:
                continue  # unpitched attack: dead note / slap noise
        p = int(np.round(np.median(vals)))
        vel = int(np.clip(50 + (pk - (ref - 30)) / 30 * 65, 30, 120))
        cur_s, cur_p, cur_leg, j = s, p, False, b1
        while j < e:
            if lab[j] >= 0 and lab[j] != cur_p and rms_db[j] > pk - 10:
                r = j
                while r < e and lab[r] == lab[j]:
                    r += 1
                seg_v = mc[j:r]
                seg_v = seg_v[np.isfinite(seg_v)]
                # a real fretted note holds still; a glide/sag sweeps through
                stable = seg_v.size >= leg and float(np.ptp(seg_v)) < 0.6
                if r - j >= leg and stable and abs(int(lab[j]) - cur_p) <= 7:
                    add(cur_s, j, cur_p, vel, cur_leg)
                    cur_s, cur_p, cur_leg = j, int(lab[j]), True
                j = r
            else:
                j += 1
        add(cur_s, e, cur_p, vel, cur_leg)
    return notes


SUSTAINED_RISE_DB = 4.0   # --sustained: a same-pitch note is a re-pluck only if the level rises this much


def transcribe_pyin(y: np.ndarray, sr: int, fmin: str = "B0", fmax: str = "G4",
                    min_note_ms: float = 60.0, gate_db: float = -45.0,
                    progress: ProgressCB = None, sustained: bool = False,
                    debug: dict | None = None) -> list[Note]:
    """Monophonic transcription of a mono signal ``y`` at ``sr``. ``debug``: a dict that gets the
    curves (pitch, levels, onset strength) — dataset.py keeps them to re-run segmentation. ``sustained``
    (ballads, long notes over strings / pads): a same-pitch note only counts as
    a re-pluck when the level clearly rises, and double triggers are merged."""
    import librosa

    cb = progress or (lambda *_: None)
    target_sr = 11025  # bass fundamentals < 400 Hz → plenty of headroom, 2x faster
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    hop = 128
    # 93 ms analysis frame: long enough for low B (31 Hz), short enough not to
    # blend neighbouring notes (a longer frame hears E1+E2 as one E1).
    frame = PYIN_FRAME
    hop_s = hop / sr

    f_lo, f_hi = librosa.note_to_hz(fmin), librosa.note_to_hz(fmax)
    # pYIN cost is O(frames); process in ~30 s blocks so we can report progress
    block = int(PYIN_BLOCK_S * sr) // hop * hop
    ctx = frame // hop * hop  # real audio on both sides of a block, not padding
    f0_parts = []
    n_blocks = max(1, math.ceil(len(y) / block))
    for b in range(n_blocks):
        a = b * block
        lo_i = max(0, a - ctx)
        last = b == n_blocks - 1
        seg = y[lo_i: len(y) if last else a + block + ctx]
        # silent frames make NaNs that librosa/numba cast to int inside pyin
        # ("RuntimeWarning: invalid value encountered in cast"): harmless — those
        # frames come out unvoiced — so the warning isn't shown
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
            f0, vflag, _vprob = librosa.pyin(
                seg, fmin=f_lo, fmax=f_hi, sr=sr, frame_length=frame, hop_length=hop,
                fill_na=np.nan, center=True,
                max_transition_rate=PYIN_MAX_TRANSITION,
            )
        f0 = np.where(vflag, f0, np.nan)[(a - lo_i) // hop:]
        f0_parts.append(f0 if last else f0[: block // hop])
        cb((b + 1) / n_blocks * 0.85, "transcribe", f"Tracking pitch… {int((b + 1) / n_blocks * 100)}%")
    f0 = np.concatenate(f0_parts)
    f0 = _lift_floor(y, sr, f0, f_lo, f_hi, frame, hop)
    n = f0.size

    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0][:n]
    if rms.size < n:
        rms = np.pad(rms, (0, n - rms.size))
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    f0 = _fill_low(y, sr, f0, f_lo, frame, hop, rms_db)

    # short STFT for onsets: 16th notes at 140 BPM are only ~107 ms apart
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=ONSET_NFFT, fmax=2000)[:n]
    if onset_env.size < n:
        onset_env = np.pad(onset_env, (0, n - onset_env.size))
    # short-frame level (23 ms) to see the dip/rise of a re-plucked note
    rms_s = librosa.feature.rms(y=y, frame_length=256, hop_length=hop, center=True)[0][:n]
    if rms_s.size < n:
        rms_s = np.pad(rms_s, (0, n - rms_s.size))
    rise_curve = librosa.amplitude_to_db(rms_s + 1e-10, ref=np.max)
    onsets = pick_onsets(onset_env, rms_db, hop_s, rel=ONSET_REL, gate_db=gate_db, rise_curve=rise_curve)
    global _SOFT_ONSETS
    _SOFT_ONSETS = [o * hop_s for o in pick_onsets(onset_env, rms_db, hop_s, rel=SOFT_ONSET_REL, gate_db=gate_db,
                                                    rise_curve=rise_curve)]

    with np.errstate(divide="ignore", invalid="ignore"):
        midi_f = 69 + 12 * np.log2(f0 / 440.0)
    if debug is not None:
        debug.update(midi_f=midi_f, rms_db=rms_db, onset_env=onset_env, rise_curve=rise_curve,
                     hop_s=hop_s, onsets=list(onsets), soft=list(_SOFT_ONSETS))
    cb(0.95, "transcribe", "Segmenting notes…")
    notes = segment_by_onsets(midi_f, rms_db, onsets, hop_s, min_note_s=min_note_ms / 1000.0)
    if sustained:
        notes = merge_double_triggers(notes)
    notes = merge_weak_repeats(notes, onset_env, hop_s, REPEAT_MIN_ATTACK, rise_curve=rise_curve,
                               min_rise_db=SUSTAINED_RISE_DB if sustained else REPEAT_MIN_RISE_DB)
    return drop_semitone_blips(notes) if DROP_BLIPS else notes


FLICK_OFF_S = 0.035     # off the 1/16 and triplet grid by more than this …
FLICK_CROWD = 0.6       # … starting within this share of a 1/16 of a neighbour …
FLICK_MAX = 0.75        # … and shorter than this share of a 1/16


def drop_offbeat_flicks(notes: list[Note], beats=None, bpm: float = 0.0) -> tuple[list[Note], list[float]]:
    """Notes the song's rhythm can't have: shorter than 3/4 of a 1/16, off the
    1/16 and triplet grid, and crowding a neighbour (starting within 0.6 of a
    1/16 of it). Strum or fret noise on an acoustic track, or a slide's
    passing pitch — André Sardet "Foi Feitiço" (acoustic): 19, mostly a
    semitone off; The Final Countdown: 2 (in the synth intro). They go into
    the note before (or are dropped when there is none). Returns (notes,
    start times of the ones that went)."""
    b = np.asarray(beats if beats is not None else [], float)
    if len(notes) < 3 or len(b) < 4:
        return notes, []
    step = float(np.median(np.diff(b)))
    s16 = step / 4
    pre = np.arange(b[0] - step, notes[0].start - step, -step)[::-1]
    post = np.arange(b[-1] + step, notes[-1].end + step, step)
    bb = np.concatenate([pre, b, post])
    d = np.diff(bb)
    grid = np.sort(np.concatenate([bb] + [bb[:-1] + k * d for k in (0.25, 0.5, 0.75, 1 / 3, 2 / 3)]))
    ns = sorted(notes, key=lambda x: x.start)

    def off(t):
        return float(np.min(np.abs(grid - t)))
    out: list[Note] = []
    gone: list[float] = []
    for i, n in enumerate(ns):
        prv = out[-1] if out else None
        nxt = ns[i + 1] if i + 1 < len(ns) else None
        crowd = (prv is not None and n.start - prv.start < FLICK_CROWD * s16) or \
                (nxt is not None and nxt.start - n.start < FLICK_CROWD * s16)
        if crowd and n.duration < FLICK_MAX * s16 and off(n.start) > FLICK_OFF_S \
                and not (nxt is not None and nxt.start - n.start < FLICK_CROWD * s16 and off(nxt.start) > FLICK_OFF_S
                         and nxt.duration < FLICK_MAX * s16 and prv is None):
            gone.append(round(n.start, 3))
            if prv is not None and n.start - prv.end < 0.05:
                out[-1] = replace(prv, end=max(prv.end, n.end))
            continue
        out.append(n)
    return out, gone


_SOFT_ONSETS: list[float] = []   # the last transcribe_pyin's weaker onsets (s)
SOFT_CLICK_DB = 10.0     # a re-pluck: the 1.5–6 kHz band (pick / finger click) rises this much …
SOFT_LOW_DB = 3.0        # … and the bass's 30–400 Hz band this much
SOFT_GRID_S = 0.05       # … within this of the 1/16 grid
SOFT_MIN_S = 0.09        # pieces at least this long


def _band_rise(y: np.ndarray, sr: int, lo: float, hi: float, hop: int = 128, win_s: float = 0.05):
    """dB rise of a band's level: max over the next ``win_s`` − min over the last (per frame)."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    sos = butter(4, [lo, min(hi, sr / 2 * 0.95)], btype="band", fs=sr, output="sos")
    e = librosa.feature.rms(y=sosfiltfilt(sos, y), frame_length=256, hop_length=hop)[0]
    db = 20 * np.log10(e + 1e-9)
    k = max(1, int(win_s * sr / hop))
    return (maximum_filter1d(db, size=k + 1, origin=-(k // 2)) - minimum_filter1d(db, size=k + 1, origin=k // 2),
            hop / sr)


def split_soft_repeats(notes: list[Note], y: np.ndarray, sr: int, beats=None,
                       soft: Sequence[float] | None = None) -> tuple[list[Note], int]:
    """Fast repeats of one note that the onset threshold misses (palm-muted 8ths, picked 16ths: the
    low end hardly dips between them). A weaker onset inside a note splits it when it sits on the
    1/16 grid and the stem shows a pick / finger click (1.5–6 kHz rise ≥ 10 dB) with a low-band rise
    (≥ 3 dB). With ONSET_REL 0.3 → 0.2, vs. seven reference charts on BS-RoFormer stems (note F1):
    The Final Countdown +0.09, À minha maneira +0.06, Nestor +0.05, In the End +0.05, Drive +0.03,
    Engate −0.01, Circo −0.02 (mean +0.04). Returns (notes, splits)."""
    import librosa
    soft = list(_SOFT_ONSETS if soft is None else soft)
    b = np.asarray(beats if beats is not None else [], float)
    if not soft or len(b) < 4 or not notes:
        return notes, 0
    y = np.asarray(y, np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050
    click, hs = _band_rise(y, sr, 1500.0, 6000.0)
    low, _ = _band_rise(y, sr, 30.0, 400.0)
    step = float(np.median(np.diff(b)))
    pre = np.arange(b[0] - step, notes[0].start - step, -step)[::-1]
    post = np.arange(b[-1] + step, max(n.end for n in notes) + step, step)
    bb = np.concatenate([pre, b, post])
    grid = np.sort(np.concatenate([bb] + [bb[:-1] + k * np.diff(bb) for k in (0.25, 0.5, 0.75)]))
    soft = sorted(soft)
    import bisect
    out: list[Note] = []
    added = 0
    for n in sorted(notes, key=lambda x: x.start):
        cuts: list[float] = []
        i = bisect.bisect_left(soft, n.start + SOFT_MIN_S)
        while i < len(soft) and soft[i] <= n.end - 0.6 * SOFT_MIN_S:
            t = soft[i]
            i += 1
            if float(np.min(np.abs(grid - t))) > SOFT_GRID_S:
                continue
            a, z = max(0, int((t - 0.03) / hs)), int((t + 0.03) / hs) + 1
            if a >= len(click) or click[a:z].max() < SOFT_CLICK_DB or low[a:z].max() < SOFT_LOW_DB:
                continue
            if t - (cuts[-1] if cuts else n.start) >= SOFT_MIN_S:
                cuts.append(t)
        if not cuts:
            out.append(n)
            continue
        edges = [n.start] + cuts + [n.end]
        for k in range(len(edges) - 1):
            out.append(replace(n, start=round(edges[k], 4), end=round(edges[k + 1], 4),
                               legato=n.legato if k == 0 else False))
        added += len(cuts)
    return out, added


DROP_BLIPS = True
BLIP_MAX_S = 0.2       # a pitch wobble this short …
BLIP_GAP_S = 0.03


def drop_semitone_blips(notes: list[Note]) -> list[Note]:
    """A short note with no attack of its own, one semitone off the note it
    grew out of, right before a re-plucked note (A A♯ A, the A♯ ~130 ms):
    the pitch of a fading / muted note wobbling just before the next pluck,
    not a note. It goes back into the note before. On The Final Countdown
    (vs. its Guitar Pro tab) these were 76 of the 131 extra notes; none
    matched a tab note."""
    out: list[Note] = []
    for j, n in enumerate(notes):
        if out and n.legato and n.duration <= BLIP_MAX_S and j + 1 < len(notes):
            a, c = out[-1], notes[j + 1]
            if (abs(n.pitch - a.pitch) == 1 and n.start - a.end < BLIP_GAP_S
                    and c.start - n.end < BLIP_GAP_S and not c.legato
                    and c.pitch != n.pitch and abs(c.pitch - a.pitch) <= 2):
                a.end = n.end
                continue
        out.append(n)
    return out


def _lift_floor(y: np.ndarray, sr: int, f0: np.ndarray, f_lo: float, f_hi: float,
                frame: int, hop: int) -> np.ndarray:
    """pYIN can't go below ``fmin``: a note heard an octave too low (the bass's
    sub-octave) under ``fmin`` comes out *at* ``fmin`` — a wrong note, not just
    a wrong octave (A1 heard as A0 → A#0 → A#1). Those frames are tracked again
    with a longer frame down to an octave lower, so the pitch class is right and
    folding by octaves later gives the note."""
    import librosa
    floor = np.isfinite(f0) & (f0 < f_lo * 2 ** (0.5 / 12))
    if not floor.any():
        return f0
    out = f0.copy()
    pad = frame // hop + 2
    idx = np.flatnonzero(floor)
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > 2 * pad:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    long = frame * 2                       # twice the frame: room for an octave lower
    for a, b in runs:
        a0, b0 = max(0, a - pad), min(f0.size, b + pad + 1)
        seg = y[a0 * hop: b0 * hop]
        if len(seg) < long:
            continue
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            g, v, _p = librosa.pyin(seg, fmin=f_lo / 2, fmax=f_lo * 2, sr=sr, frame_length=long, hop_length=hop,
                                    fill_na=np.nan, center=True, max_transition_rate=PYIN_MAX_TRANSITION)
        g = np.where(v, g, np.nan)
        for i in range(a, b + 1):
            if floor[i]:
                j = i - a0
                if j < g.size and np.isfinite(g[j]) and g[j] < f_lo * 2 ** (0.5 / 12):
                    out[i] = g[j]
    return out


LOW_FILL_FMIN = "D0"          # sub-bass notes under the tracker's floor (synth / 808 under a pop song)
LOW_FILL_DB = -30.0           # … looked for only where the stem is this loud and no pitch was found
LOW_FILL_MIN_S = 0.25


def _fill_low(y: np.ndarray, sr: int, f0: np.ndarray, f_lo: float, frame: int, hop: int,
              rms_db: np.ndarray) -> np.ndarray:
    """Notes far under ``fmin`` (F0 = 22 Hz, G#0 = 26 Hz: a synth / 808 sub-bass,
    a drop tuning) give no pitch at all — the frame is too short and the
    fundamental is weak, the 2nd–3rd harmonics carry the sound — so the bar
    stays empty. Where the stem is loud but no pitch was found for at least
    0.25 s, track again down to D0 with a 4× longer frame and keep the pitches
    found under ``fmin`` (they are moved up by octaves for the tab later).
    Halocene "Tattoo": F0 / G#0 for 6 s at 0:55 came out as nothing."""
    import librosa
    n = f0.size
    loud = (~np.isfinite(f0)) & (rms_db[:n] > LOW_FILL_DB)
    if not loud.any():
        return f0
    min_len = int(LOW_FILL_MIN_S * sr / hop)
    runs, i = [], 0
    while i < n:
        if loud[i]:
            j = i
            while j + 1 < n and loud[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        return f0
    out = f0.copy()
    long = frame * 4
    pad = long // hop
    lo = librosa.note_to_hz(LOW_FILL_FMIN)
    for a, b in runs:
        a0, b0 = max(0, a - pad), min(n, b + pad + 1)
        seg = y[a0 * hop: b0 * hop]
        if len(seg) < long:
            continue
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            g, v, _p = librosa.pyin(seg, fmin=lo, fmax=f_lo * 2, sr=sr, frame_length=long, hop_length=hop,
                                    fill_na=np.nan, center=True, max_transition_rate=PYIN_MAX_TRANSITION)
        g = np.where(v, g, np.nan)
        for k in range(a, b + 1):
            j = k - a0
            if j < g.size and np.isfinite(g[j]) and g[j] < f_lo:
                out[k] = g[j]
    return out


def merge_double_triggers(notes: list[Note], within: float = 0.15) -> list[Note]:
    """A very short note followed, at the same pitch, by another one right
    after (< ``within`` s from its start) is one note heard twice."""
    out: list[Note] = []
    for n in notes:
        if out and n.pitch == out[-1].pitch and out[-1].duration < 0.12 and n.start - out[-1].start < within:
            p = out[-1]
            out[-1] = Note(p.start, max(p.end, n.end), p.pitch, p.velocity, p.legato)
            continue
        out.append(n)
    return out


def stem_onsets(y: np.ndarray, sr: int, gate_db: float = -45.0) -> np.ndarray:
    """Attack times (s) of a mono stem — the same detector the transcription
    uses (``pick_onsets``)."""
    import librosa
    target_sr = 11025
    if sr != target_sr:
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    hop = 128
    rms = librosa.feature.rms(y=y, frame_length=PYIN_FRAME, hop_length=hop, center=True)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=ONSET_NFFT, fmax=2000)
    rs = librosa.feature.rms(y=y, frame_length=256, hop_length=hop, center=True)[0]
    rise = librosa.amplitude_to_db(rs + 1e-10, ref=np.max)
    n = min(len(env), len(rms_db), len(rise))
    on = pick_onsets(env[:n], rms_db[:n], hop / sr, rel=ONSET_REL, gate_db=gate_db, rise_curve=rise[:n])
    return np.asarray(on, float) * hop / sr


def notes_from_file(path: str | Path, y: np.ndarray, sr: int,
                    track: str | None = None, kind: str = "bass", beat_map=None,
                    shift: float = 0.0) -> tuple[list[Note], dict]:
    """Notes of another transcriber's MusicXML / MIDI / Guitar Pro file, lined
    up with the stem ``y`` (see notesimport.py). A Guitar Pro tab also gives
    each note's string and slap/pop/hammer-on/pull-off/slide, and ``info``
    its track and tuning ("gp"). ``beat_map`` (the folder's XML beat map, + ``shift``):
    a tab written on those bars (bass.gp5, song_tracks.gp5 …) is placed beat for beat
    instead of lined up by ear."""
    ni = _sibling("notesimport")
    gp = None
    if Path(path).suffix.lower() in ni.GP_EXTS:
        raw, gp = ni.read_gp(path, track, kind)
    else:
        raw = ni.read_notes(path, kind=kind)
    onsets = stem_onsets(y, sr)

    def ref_notes():            # only when no single tempo ratio fits: a quick transcription to follow
        return [(n.start, n.pitch) for n in transcribe_pyin(y, sr)]
    pair = None
    if gp and beat_map and gp.get("beats"):
        try:
            pair = _sibling("rhythmimport").same_bars_list(gp["beats"], beat_map)
        except Exception as e:  # noqa: BLE001
            log.debug("same bars: %s", e)
    if pair is not None:        # the tab is on this song's bars: beat for beat (XML time → stem time)
        f = _sibling("rhythmimport").time_map(*pair)
        back = _sibling("rsexport").ADVANCE_S - shift
        song = []
        for r in raw:
            t = float(f(r[0])) + back
            e = float(f(r[0] + r[1])) + back
            song.append((round(t, 4), round(max(0.03, e - t), 4), r[2]))
        on = np.sort(np.asarray(onsets, float))
        near = [bool(len(on)) and float(np.min(np.abs(on - t))) <= 0.06 for t, _d, _m in song]
        info = {"method": "bars", "ratio": 1.0, "offset": 0.0, "notes": len(song), "quality": 1.0,
                "on_attack": int(sum(near)), "share_on_attack": round(float(np.mean(near)) if near else 0.0, 3),
                "tempo_note": "on this song's bars, beat for beat", "src": list(range(len(raw))),
                "unmatched": []}
    else:
        song, info = ni.line_up([r[:3] for r in raw], onsets, pitch_score=ni.stem_pitch_score(y, sr),
                                ref_notes=ref_notes)
    song, info["shortened"] = ni.trim_to_sound(song, y, sr)
    notes = []
    dur = len(y) / sr
    info["outside"] = 0
    for (t, d, m), i in zip(song, info["src"]):
        if t < 0 or t >= dur:            # before / after the audio (count-in, a longer ending)
            info["outside"] += 1
            continue
        x = raw[i][3] if len(raw[i]) > 3 else {}
        if x.get("dead"):
            continue
        notes.append(Note(start=t, end=t + d, pitch=m, tech=x.get("tech"), legato=bool(x.get("lg")),
                          string=x.get("s")))
    info["gp"] = gp
    return make_monophonic(notes, prefer="high" if kind == "guitar" else "low"), info


def _mmss(t: float) -> str:
    m, sec = divmod(int(round(max(0.0, float(t)))), 60)
    return f"{m}:{sec:02d}"


def song_bars(notes: list[Note], beats, bpm: float, duration: float,
              shift: float = 0.0) -> list[tuple[int, float, float]]:
    """[(bar number as in the XML / EOF, start, end)] in the song's time — the
    bars of the Rocksmith beat map (an EOF lead-in adds bars before bar 1)."""
    rx = _sibling("rsexport")
    pl = {"notes": [{"t": n.start, "d": n.duration, "m": n.pitch} for n in notes],
          "beats": [float(b) for b in beats], "bpm": bpm, "duration": duration}
    downs = [t - shift for t, m in rx.beat_map_for(pl, shift=shift) if m > 0]
    return [(k + 1, a, b) for k, (a, b) in enumerate(zip(downs, downs[1:])) if b > a and b > 0]


def _compact_ranges(nums: list[int]) -> str:
    """[3, 4, 5, 9] → "3-5, 9"."""
    out, run = [], []
    for k in sorted(set(nums)):
        if run and k == run[-1] + 1:
            run.append(k)
        else:
            if run:
                out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = [k]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


def parse_bar_spec(spec: str, bars: list[tuple[int, float, float]],
                   shift: float = 0.0) -> list[tuple[float, float]]:
    """"12-30, 45" (bar numbers, as in EOF) or "1:02-1:30" (times in the song /
    MP3, as a player or a tab site gives them) → time ranges in the song.
    ``shift`` is kept for callers; times are not moved by it."""
    out = []
    by_num = {k: (a, b) for k, a, b in bars}
    for item in [x.strip() for x in str(spec or "").split(",") if x.strip()]:
        if ":" in item or "." in item:
            (a, b), = _fretting().parse_sections(item)
            out.append((a, b))
            continue
        lo, _, hi = item.partition("-")
        try:
            k0, k1 = int(lo), int(hi or lo)
        except ValueError:
            raise ValueError(f"not a bar range: {item!r} (use 12-30 or 1:02-1:30)")
        if k1 < k0 or k0 not in by_num:
            raise ValueError(f"bars {item}: the song has bars 1–{max(by_num) if by_num else 0}")
        out.append((by_num[k0][0], by_num.get(k1, by_num[max(by_num)])[1]))
    return out


def merge_notes(auto: list[Note], other: list[Note], ranges: list[tuple[float, float]],
                prefer: str = "low") -> list[Note]:
    """``auto`` notes outside ``ranges``, ``other`` notes inside them."""
    def inside(t):
        return any(a - 0.03 <= t < b - 0.03 for a, b in ranges)
    keep = [n for n in auto if not inside(n.start)] + [n for n in other if inside(n.start)]
    return make_monophonic(sorted(keep, key=lambda n: n.start), prefer=prefer)


# A same-pitch note that starts right where the previous one ends is kept as a
# re-pluck only if its attack reaches this share of the song's strong attacks
# (97th percentile of all onset-curve peaks). Quieter "attacks" are the wobble of a
# held note — e.g. a long note fading out at the end of a song, which was
# coming out as a string of short identical notes.
REPEAT_MIN_ATTACK = float(os.environ.get("STEMS2MIDI_REPEAT_MIN_ATTACK", 0.25))


REPEAT_MIN_RISE_DB = float(os.environ.get("STEMS2MIDI_REPEAT_MIN_RISE", 0.0))


def merge_weak_repeats(notes: list[Note], onset_env: np.ndarray, hop_s: float,
                       min_attack: float = REPEAT_MIN_ATTACK, gap_s: float = 0.03,
                       rise_curve: np.ndarray | None = None,
                       min_rise_db: float = REPEAT_MIN_RISE_DB) -> list[Note]:
    if len(notes) < 2 or min_attack <= 0 or not onset_env.size:
        return notes
    env = np.asarray(onset_env, dtype=float)
    pk = np.flatnonzero((env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:])) + 1
    if not pk.size:
        return notes
    typical = float(np.percentile(env[pk], 97)) or 1.0
    out = [notes[0]]
    for n in notes[1:]:
        prev = out[-1]
        if n.pitch == prev.pitch and n.start - prev.end <= gap_s:
            f = int(round(n.start / hop_s))
            att = float(np.max(env[max(0, f - 2):f + 3])) if f < env.size else 0.0
            rise = np.inf
            if rise_curve is not None and min_rise_db > 0 and 4 <= f < len(rise_curve) - 4:
                rise = float(np.max(rise_curve[f:f + 5]) - np.min(rise_curve[f - 4:f + 1]))
            if att < min_attack * typical or rise < min_rise_db:
                out[-1] = Note(prev.start, max(prev.end, n.end), prev.pitch, prev.velocity, prev.legato)
                continue
        out.append(n)
    return out


DOUBLE_MAX_S = 0.08          # same note twice within this (and < 0.6 of a 1/16): one sound cut in two
PAIR_MAX_S = 0.15            # same note twice within this: if only one of them is an attack, it's one note
ATTACK_DB = 6.0              # an attack: the bass's low band rises this much …
NO_ATTACK_DB = 3.0           # … no attack: under this,
QUIET_DB = 8.0               # or the bass this much quieter there than right after the other


def low_band_db(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """(level of the bass's low band 30–400 Hz in dB, seconds per frame)."""
    import librosa
    y = np.asarray(y, np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if sr != 11025:
        y = librosa.resample(y, orig_sr=sr, target_sr=11025)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=32))
    f = librosa.fft_frequencies(sr=11025, n_fft=1024)
    return librosa.amplitude_to_db(S[(f >= 30) & (f < 400)].sum(axis=0) + 1e-6), 32 / 11025


def merge_double_attacks(notes: list[Note], beats=None, bpm: float = 0.0, y=None, sr: int = 0,
                         max_gap: float = DOUBLE_MAX_S, pair_gap: float = PAIR_MAX_S) -> tuple[list[Note], int]:
    """The same note started twice a few tens of ms apart:

    * with the stem ``y``: within 0.15 s, when only one of the two starts is an
      attack (the bass's 30–400 Hz band rises ≥ 6 dB there; < 3 dB at the
      other, or the other ≥ 8 dB quieter before it), the other start goes — it sat in the dip before the attack
      (the end of the previous note, finger / pick / fret noise) or in the
      middle of the held note (a later start only under 3/4 of a 1/16: a
      re-pick of a ringing string may not show a rise);
    * one sound cut in two (up to 80 ms and 0.6 of a 1/16, a 1/32 or less):
      merged — from the first start with the stem, else the start nearer the
      1/16 grid (else the later one).

    Real fast repeats (each with its own attack, or neither showing one) stay.
    GNR "Sangue Oculto" / "Sub 16" / "Dunas": the fake starts sat in the dip
    before the attack or in the held note. Returns (notes, changed)."""
    if len(notes) < 2:
        return notes, 0
    b = np.asarray(beats if beats is not None else [], float)
    step = float(np.median(np.diff(b))) if len(b) > 1 else (60.0 / bpm if bpm else 0.5)
    lim = min(max_gap, 0.6 * step / 4)
    grid = None
    if len(b) > 1:
        pre = np.arange(b[0] - step, notes[0].start - step, -step)[::-1]
        post = np.arange(b[-1] + step, notes[-1].end + step, step)
        bb = np.concatenate([pre, b, post])
        grid = np.sort(np.concatenate([bb] + [bb[:-1] + k * np.diff(bb) for k in (0.25, 0.5, 0.75)]))
    env, fs = (low_band_db(y, sr) if y is not None and sr else (None, 0.0))

    def off(t):
        return float(np.min(np.abs(grid - t))) if grid is not None and len(grid) else 0.0

    def attack(t):
        i = int(t / fs)
        after = env[max(0, i - int(0.01 / fs)):min(len(env), i + int(0.05 / fs) + 1)]
        before = env[max(0, i - int(0.05 / fs)):min(len(env), i + int(0.01 / fs) + 1)]
        return float(after.max() - before.min()) if len(after) and len(before) else 0.0

    def quieter(t_quiet, dur, t_loud):
        i = int(t_quiet / fs)
        q = env[min(i, len(env) - 1):min(len(env), max(i + 1, int((t_quiet + dur) / fs) + 1))]
        j = int(t_loud / fs)
        loud = env[min(j, len(env) - 1):min(len(env), j + int(0.06 / fs) + 1)]
        return float(loud.max() - np.median(q)) if len(q) and len(loud) else 0.0
    out: list[Note] = []
    changed = 0
    for n in sorted(notes, key=lambda x: x.start):
        if out and n.pitch == out[-1].pitch:
            a = out[-1]
            g = n.start - a.start
            if env is not None and 0 < g < pair_gap:
                ka, kn = attack(a.start), attack(n.start)
                if kn >= ATTACK_DB and (ka < NO_ATTACK_DB or quieter(a.start, min(0.04, 0.6 * g), n.start)
                                        >= QUIET_DB):                  # the first start was no attack
                    out[-1] = n
                    changed += 1
                    continue
                if ka >= ATTACK_DB and kn < NO_ATTACK_DB and g < 0.75 * step / 4:
                    # the second wasn't (faster than a 1/16: a re-pick on a ringing string may not rise)
                    out[-1] = replace(a, end=max(a.end, n.end), velocity=max(a.velocity, n.velocity))
                    changed += 1
                    continue
            if 0 < g < lim:
                keep_first = env is not None or (grid is not None and off(a.start) + 0.01 < off(n.start))
                base = a if keep_first else n
                out[-1] = replace(base, end=max(a.end, n.end), velocity=max(a.velocity, n.velocity))
                changed += 1
                continue
        out.append(n)
    return out, changed


def make_monophonic(notes: list[Note], prefer: str = "low") -> list[Note]:
    """Collapse overlapping notes into a single line. For bass, overlaps are
    usually octave/harmonic ghosts, so the lowest note wins by default."""
    if not notes:
        return []
    notes = sorted(notes, key=lambda n: (n.start, n.pitch if prefer == "low"
                                         else -n.pitch if prefer == "high" else -n.velocity))
    out: list[Note] = []
    for n in notes:
        if out and n.start < out[-1].end - 1e-3:
            last = out[-1]
            better = (n.pitch < last.pitch if prefer == "low" else n.pitch > last.pitch if prefer == "high"
                      else n.velocity > last.velocity)
            if n.start - last.start < 0.05:  # practically simultaneous: pick one
                if better:
                    out[-1] = n
                continue
            if better or n.end > last.end:
                last.end = n.start  # truncate previous, new note takes over
                if last.duration < 0.03:
                    out.pop()
                out.append(n)
            continue
        out.append(n)
    return [n for n in out if n.duration > 0.02]


def transcribe_basic_pitch(path: str | Path, fmin: str, fmax: str, min_note_ms: float,
                           mono: bool, progress: ProgressCB = None) -> list[Note]:
    import librosa
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    cb = progress or (lambda *_: None)
    cb(0.1, "transcribe", "Running Basic Pitch…")
    _out, _midi, events = predict(
        str(path), ICASSP_2022_MODEL_PATH,
        minimum_note_length=min_note_ms,
        minimum_frequency=float(librosa.note_to_hz(fmin)),
        maximum_frequency=float(librosa.note_to_hz(fmax)),
        multiple_pitch_bends=False, melodia_trick=True,
    )
    notes = [Note(float(s), float(e), int(p), int(np.clip(round(a * 127), 20, 127)))
             for s, e, p, a, *_ in events]
    notes.sort(key=lambda n: (n.start, n.pitch))
    cb(0.95, "transcribe", f"Basic Pitch found {len(notes)} notes")
    return make_monophonic(notes) if mono else notes


# ─────────────────────────────────────────────────────────────────────────────
#  Tempo, quantisation, MIDI
# ─────────────────────────────────────────────────────────────────────────────

def align_shift(folder: str | Path, audio: str | Path, sr: int = 11025) -> float:
    """Shift (s) that puts a result folder's notes on ``audio``; prints it."""
    ref = result_audio(Path(folder), sr)
    if ref is None:
        raise ValueError(f"no stems (.wav/.flac) in {folder} to compare with")
    tgt = load_audio(audio, sr, channels=1)[0]
    off, conf = find_offset(ref, tgt, sr)
    print(f"Alignment to {Path(audio).name}: {off:+.3f} s (confidence {conf:g}"
          + (" — low, check the result" if conf < 1.03 else "") + ")")
    return off


def find_offset(ref: np.ndarray, target: np.ndarray, sr: int, max_shift_s: float = 30.0) -> tuple[float, float]:
    """Seconds by which the same music starts later in ``target`` than in
    ``ref`` (e.g. EOF's guitar.ogg with added lead-in vs. the original MP3),
    from the cross-correlation of their low-band onset curves. ``ref`` may be
    just the bass stem. Returns (offset_s, confidence: peak / next best peak)."""
    import librosa
    hop = 256

    def env(y):
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=hop, n_mels=24, fmax=300)
        e = librosa.onset.onset_strength(S=librosa.power_to_db(S), sr=sr, hop_length=hop)
        return (e - e.mean()) / (e.std() + 1e-9)

    a, b = env(ref), env(target)
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lag_max = int(max_shift_s * sr / hop)
    lags = np.r_[np.arange(0, lag_max + 1), np.arange(-lag_max, 0)]
    vals = np.r_[xc[:lag_max + 1], xc[n - lag_max:]]
    i = int(np.argmax(vals))
    k = lags[i]
    # sub-frame peak (parabola through the neighbours)
    l, c, r = (xc[(k - 1) % n], xc[k % n], xc[(k + 1) % n])
    frac = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) != 0 else 0.0
    others = np.abs(lags - k) > int(0.2 * sr / hop)
    second = float(np.max(vals[others])) if others.any() else 0.0
    conf = float(vals[i] / second) if second > 0 else float("inf")
    coarse = (k + frac) * hop / sr
    # refine on a 4× finer onset curve, ±60 ms around the coarse lag
    hop = fine_hop = 64          # env() picks up the new hop
    a, b = env(ref), env(target)
    k0 = int(round(coarse * sr / fine_hop))
    span = int(0.06 * sr / fine_hop)
    best, best_k = -np.inf, k0
    for kk in range(k0 - span, k0 + span + 1):
        if kk >= 0:
            m = min(len(a), len(b) - kk)
            v = float(np.dot(a[:m], b[kk:kk + m])) / max(m, 1) if m > 0 else -np.inf
        else:
            m = min(len(a) + kk, len(b))
            v = float(np.dot(a[-kk:-kk + m], b[:m])) / max(m, 1) if m > 0 else -np.inf
        if v > best:
            best, best_k = v, kk
    return round(best_k * fine_hop / sr, 3), round(conf, 2)


def result_audio(folder: Path, sr: int) -> np.ndarray | None:
    """The music of a result folder, rebuilt from its stems (bass + backing
    when there is a backing track, else every stem saved)."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".wav", ".flac"))
    backing = [p for p in files if p.stem.startswith("backing_no_")]
    if backing:
        removed = backing[0].stem[len("backing_no_"):].split("_")
        files = [backing[0]] + [p for p in files if p.stem in removed]
    else:
        files = [p for p in files if not p.stem.startswith("backing")]
    if not files:
        return None
    parts = [load_audio(p, sr, channels=1)[0] for p in files]
    n = max(len(x) for x in parts)
    return np.sum([np.pad(x, (0, n - len(x))) for x in parts], axis=0)


def estimate_tempo(y: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """Return (bpm, beat_times). Falls back to 120 BPM on silence."""
    import librosa
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    if not np.isfinite(bpm) or bpm <= 0:
        return 120.0, np.array([])
    beats = np.asarray(beats, dtype=float)
    # beat trackers love double/half time; fold into the range most songs are
    # notated in (use --bpm when the song really is > 170 BPM)
    while bpm >= 170:
        bpm /= 2
        beats = beats[::2]
    while bpm < 60:
        bpm *= 2
        if beats.size > 1:
            mids = (beats[:-1] + beats[1:]) / 2
            beats = np.sort(np.concatenate([beats, mids]))
    return round(bpm, 2), beats


BEAT_THIS_CKPT = "beat_this-final0.ckpt"


def beat_this_available() -> bool:
    import importlib.util as iu
    return iu.find_spec("beat_this") is not None


def beat_this_checkpoint(repo: str | None = None) -> str:
    """A local copy of Beat This!'s model (models folder), else "final0"
    (downloaded to torch's cache on the first use)."""
    for d in (roformer_dir(repo), Path.home() / ".cache" / "torch" / "hub" / "checkpoints"):
        for name in (BEAT_THIS_CKPT, "final0.ckpt"):
            if (d / name).is_file():
                return str(d / name)
    return "final0"


def estimate_beats_beat_this(y: np.ndarray, sr: int, device: str = "cpu",
                             repo: str | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """(bpm, beat times, downbeat times) with Beat This! (Foscarin, Schlüter &
    Widmer, ISMIR 2024) — finds the tempo level and the bar's first beat much
    better than librosa on fast songs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # rotary-embedding's autocast FutureWarning
        from beat_this.inference import Audio2Beats
        tracker = Audio2Beats(checkpoint_path=beat_this_checkpoint(repo),
                              device=device if device in ("cuda", "cpu") else "cpu", dbn=False)
        beats, downs = tracker(np.asarray(y, np.float32), sr)
    beats = np.asarray(beats, float)
    if beats.size < 8:
        raise ValueError("too few beats")
    bpm = round(60.0 / float(np.median(np.diff(beats))), 2)
    return bpm, beats, np.asarray(downs, float)


def quantize_notes(notes: list[Note], beats: np.ndarray, bpm: float, grid: int) -> list[Note]:
    """Snap note boundaries to a beat-synchronous grid. ``grid`` is the
    subdivision per whole note (16 → sixteenths). Following the tracked beats
    (not a fixed tempo) keeps drifting live recordings in sync."""
    if grid <= 0 or not notes:
        return notes
    per_beat = max(1, grid // 4)
    period = 60.0 / bpm
    if beats is None or len(beats) < 2:
        beats = np.arange(0.0, notes[-1].end + 2 * period, period)
    beats = np.asarray(beats, dtype=float)
    # extend the beat grid to cover the whole song at the local tempo
    head = np.arange(beats[0] - period, -period, -period)[::-1]
    tail_start = beats[-1] + period
    tail = np.arange(tail_start, max(tail_start, notes[-1].end + 2 * period), period)
    full = np.concatenate([head, beats, tail])
    grid_pts = np.concatenate([
        np.linspace(a, b, per_beat, endpoint=False) for a, b in zip(full[:-1], full[1:])
    ] + [full[-1:]])
    # Beat trackers report beats a few tens of ms late/early relative to the
    # actual attacks; a phase error near half a grid step snaps notes into the
    # wrong slot. Re-phase the grid so it best fits the detected note onsets.
    step = period / per_beat
    starts = np.array([n.start for n in notes])
    best, best_cost = 0.0, np.inf
    for shift in np.linspace(-step / 2, step / 2, 41):
        g = grid_pts + shift
        idx = np.clip(np.searchsorted(g, starts), 1, len(g) - 1)
        d = np.minimum(np.abs(starts - g[idx - 1]), np.abs(starts - g[idx]))
        cost = float(np.mean(np.minimum(d, step / 2)) + 0.05 * abs(shift))
        if cost < best_cost:
            best, best_cost = float(shift), cost
    grid_pts = grid_pts + best
    grid_pts = np.maximum(grid_pts[grid_pts > -step / 2], 0.0)

    def snap(t: float) -> int:
        return int(np.argmin(np.abs(grid_pts - t)))

    out: list[Note] = []
    for n in notes:
        a = snap(n.start)
        b = max(a + 1, snap(n.end))
        b = min(b, len(grid_pts) - 1)
        if b <= a:
            continue
        q = Note(float(grid_pts[a]), float(grid_pts[b]), n.pitch, n.velocity)
        if out and out[-1].pitch == q.pitch and abs(out[-1].start - q.start) < 1e-6:
            continue  # two fragments collapsed into one slot
        if out and out[-1].end > q.start:
            out[-1].end = q.start
        out.append(q)
    return [n for n in out if n.end > n.start]


def write_midi(notes: list[Note], path: Path, bpm: float = 120.0, program: int = 33,
               track_name: str = "Bass", channel: int = 0, ppq: int = 480) -> Path:
    import mido

    mid = mido.MidiFile(ticks_per_beat=ppq, type=1)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name="stems2midi", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=track_name, time=0))
    tr.append(mido.Message("program_change", program=int(program), channel=channel, time=0))
    ticks_per_s = ppq * bpm / 60.0
    events = []
    for n in notes:
        on = int(round(n.start * ticks_per_s))
        off = max(on + 1, int(round(n.end * ticks_per_s)))
        p = int(np.clip(n.pitch, 0, 127))
        events.append((on, 1, "note_on", p, int(np.clip(n.velocity, 1, 127))))
        events.append((off, 0, "note_off", p, 0))
    events.sort(key=lambda e: (e[0], e[1]))  # note_off before note_on on the same tick
    last = 0
    for tick, _o, kind, p, v in events:
        tr.append(mido.Message(kind, note=p, velocity=v, channel=channel, time=tick - last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tr)
    path = Path(path)
    mid.save(str(path))
    return path


def note_name(m: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[m % 12]}{m // 12 - 1}"


# ─────────────────────────────────────────────────────────────────────────────
#  Orchestration
# ─────────────────────────────────────────────────────────────────────────────

def _truthy(v) -> bool:
    """A flag that may come from stems2midi.ini as text ("yes", "no", "0"…)."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "yes", "true", "on", "sim", "s")
    return bool(v)


def slap_part_names(spec: str | None) -> list[str]:
    """"verse, chorus" (names of song parts) → ["verse", "chorus"]; [] for
    'all', 'auto' or time ranges."""
    if not spec:
        return []
    toks = [t.strip().lower() for t in str(spec).replace(";", ",").split(",") if t.strip()]
    if toks and all(t.isalpha() for t in toks) and toks not in (["all"], ["auto"]):
        return toks
    return []


def auto_parts(y: np.ndarray, sr: int, payload: dict) -> list[dict]:
    """Song parts from the audio (structure.py) on the XML's bar lines."""
    if y.ndim > 1:
        y = y.mean(axis=0)
    bm = _sibling("rsexport").beat_map_for(payload)
    t = [b for b, _m in bm]
    downs = [i for i, (_b, m) in enumerate(bm) if m > 0]
    return _sibling("structure").analyze(y, sr, t, downs)


def _tab_payload(fret, tuning, bpm, beats, duration) -> dict:
    """What rsexport needs from a fretting result (before notes.json exists)."""
    return {
        "bpm": bpm, "duration": float(duration), "beats": [float(b) for b in beats],
        "tuning": {"strings": list(tuning.strings), "offsets": tuning.offsets()},
        "anchors": [{"t": a.time, "f": a.fret, "w": a.width} for a in fret.anchors],
        "notes": [{"t": n.start, "d": n.end - n.start, "m": n.pitch, "v": n.velocity,
                   "s": n.string, "f": n.fret, **({"lg": 1} if n.legato else {})} for n in fret.notes],
    }


def _sibling(name: str):
    """Sibling module, importable however this file was launched (CLI,
    tools/ launcher via runpy, plugin subprocess, tests)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import importlib
    return importlib.import_module(name)


# --fewer-open-strings: an open string costs as much as a hand shift of one fret, and
# shifts cost less. Fit on the 45 charts (DjPavs / Dell / Shotfirer: string+fret
# agreement 0.67 → 0.76; their open strings 9 % of the notes, ours 19 % → 7 %).
# Not the default: André's own charts use open strings (0.91 → 0.85 with it).
FEWER_OPEN_COST = 1.0
FEWER_OPEN_SHIFT = 2.0


def _fretting():
    return _sibling("fretting")


def _expand_stems(stems: Iterable[str], available: Iterable[str]) -> list[str]:
    available = list(available)
    wanted = []
    for s in stems:
        s = s.strip().lower()
        if not s:
            continue
        if s == "all":
            return available
        wanted.append(s)
    return [s for s in available if s in wanted]


def pick_engine(stem: str, engine: str, has_basic_pitch: bool) -> str:
    if engine in ("pyin", "basic-pitch"):
        if engine == "basic-pitch" and not has_basic_pitch:
            raise RuntimeError("basic-pitch is not installed (pip install basic-pitch)")
        return engine
    # auto: monophonic tracker for bass/vocals, polyphonic for the rest
    if stem in ("bass", "vocals") or not has_basic_pitch:
        return "pyin"
    return "basic-pitch"


def _sha1(p: Path) -> str:
    import hashlib
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


GP_SONG = "bass.gp5"
GP_EXAMPLES = "bass.examples.gp5"


def plain_bars(payload: dict, shift: float = 0.0) -> list[dict]:
    """The XML's bars as the review lists them, without a review (the lead
    guitar): [{t, end, bar, p, level}] — p = 1 for a bar without notes, so the
    examples are taken where the guitar plays."""
    rx = _sibling("rsexport")
    bars = _sibling("review").bars_from_beat_map(rx.beat_map_for(payload))
    xd = [t for t, m in rx.beat_map_for(payload, shift=shift) if m > 0] if shift else []
    ts = np.array(sorted(n["t"] for n in payload.get("notes") or []), float)
    out = []
    for k, (a, b) in enumerate(bars):
        has = bool(len(ts)) and int(np.searchsorted(ts, b - 0.03)) > int(np.searchsorted(ts, a - 0.03))
        bar = 1 + int(np.argmin(np.abs(np.array(xd) - (a + shift)))) if xd else k + 1
        out.append({"t": round(a, 3), "end": round(b, 3), "bar": bar, "p": 0.0 if has else 1.0, "level": "ok"})
    return out


def write_gp_files(folder: Path, payload: dict, shift: float = 0.0, meta: dict | None = None) -> tuple[dict, list]:
    """bass.gp5 (the whole song on the XML's bars, a marker at each part) and
    bass.examples.gp5 (one example per part, for --sections-from) — for the
    Lead arrangement guitar.gp5 / guitar.examples.gp5. Returns
    ({"song": name, "examples": name}, warnings); never raises."""
    lead = payload.get("arrangement") == "Lead"
    gp_song, gp_examples = ("guitar.gp5", "guitar.examples.gp5") if lead else (GP_SONG, GP_EXAMPLES)
    try:
        import guitarpro  # noqa: F401
    except ImportError:
        return {}, ["Guitar Pro files not written: PyGuitarPro isn't installed (pip install pyguitarpro)."]
    rx = _sibling("rsexport")
    ge = _sibling("gpexport")
    st = _sibling("structure")
    folder = Path(folder)
    guess = name_meta(payload.get("source") or folder.name.removesuffix("_stems"), folder)
    m = {k: (meta or {}).get(k) or payload.get(k) or guess.get(k) or "" for k in ("artist", "title", "album")}
    files, warns = {}, []
    stamp_file = folder / ".gp_written.json"
    try:
        stamps = json.loads(stamp_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamps = {}

    def target(name: str) -> Path:
        """``name``, unless the file there was changed since this tool wrote it (your
        corrections in Guitar Pro): then "<name> (new).gp5" beside it."""
        p = folder / name
        if p.is_file() and stamps.get(name) != _sha1(p):
            k = 1
            while True:         # "(new)" changed by you too: "(new 2)", …
                q = folder / f"{p.stem} (new{'' if k == 1 else f' {k}'}).gp5"
                if not q.is_file() or stamps.get(q.name) == _sha1(q):
                    break
                k += 1
            warns.append(f"{name} was changed after it was written (your edits?) — kept; the new one is {q.name}.")
            return q
        return p

    def stamp(p: Path):         # also "… (new).gp5": the next run may write it again unless you change it
        stamps[p.name] = _sha1(p)
    try:
        bm = rx.beat_map_for(payload, shift=shift)
        checked = payload.get("review") or (plain_bars(payload, shift) if lead else [])
        segs = payload.get("parts_auto") or []

        def bar_no(i):
            return checked[i]["bar"] if 0 <= i < len(checked) and "bar" in checked[i] else None
        markers = {}
        if segs and checked:
            markers = {b: t for b, t in ge.part_markers(segs, bar_no).items() if b is not None}
        mine = None                 # your markers in song_tracks.gp5: the song's parts here too
        try:
            gt = _sibling("gptracks")
            if not lead and gt._edited(folder, gt.TRACKS):
                occ, ex = gt.parts_from_markers(folder / gt.TRACKS)
                if occ:
                    mine = ex
                    markers = {o["bars"][0]: f"{o['name']} {o['number']}" for o in occ if o["bars"]}
        except Exception as e:  # noqa: BLE001
            log.debug("markers of song_tracks.gp5: %s", e)
        dst = target(gp_song)
        info = ge.export(dst, payload, bm, shift=shift - rx.ADVANCE_S, markers=markers, meta=m)
        stamp(dst)
        files["song"] = dst.name
        if mine:
            bars, mk = [], {}
            for e in mine:
                mk[e["bars"][0]] = e["name"]
                bars += e["bars"]
            if bars:
                dst = target(gp_examples)
                ge.export(dst, payload, bm, shift=shift - rx.ADVANCE_S, markers=mk, bars=bars, meta=m)
                stamp(dst)
                files["examples"] = dst.name
        elif segs and checked:
            bars, mk = [], {}
            for e in st.example_bars(segs, checked):
                nums = [bar_no(i) for i in range(e["b0"], e["b1"]) if bar_no(i) is not None]
                if nums:
                    mk[nums[0]] = e["name"]
                    bars += nums
            if bars:
                dst = target(gp_examples)
                ge.export(dst, payload, bm, shift=shift - rx.ADVANCE_S, markers=mk, bars=bars, meta=m)
                stamp(dst)
                files["examples"] = dst.name
        stamp_file.write_text(json.dumps(stamps), encoding="utf-8")
        warns.append(f"Guitar Pro: {files['song']} ({info['bars']} bars as in the XML / EOF"
                     + ((", a marker at each part of song_tracks.gp5" if mine else ", a marker at each part")
                        if markers else "") + ")"
                     + (f" and {files['examples']} (one example per part)" if "examples" in files else "")
                     + (" — fix them in Guitar Pro and run on the folder with --lead-notes-from / "
                        "--lead-sections-from." if lead else
                        " — fix them in Guitar Pro and run on the folder with --notes-from / --sections-from."))
    except Exception as e:  # noqa: BLE001 — an extra
        warns.append(f"Guitar Pro files not written: {e}")
    return files, warns


def guitar_tuning_label(strings) -> str:
    """"E standard (guitar)", "E♭ standard (guitar)", "Drop D (guitar)"… or ""."""
    off = [a - b for a, b in zip(strings, GUITAR_STANDARD)]
    if len(off) != 6:
        return ""
    names = {0: "E", -1: "E♭", -2: "D", -3: "C#", -4: "C", -5: "B", 1: "F"}
    if len(set(off)) == 1 and off[0] in names:
        return f"{names[off[0]]} standard (guitar)"
    if len(set(off[1:])) == 1 and off[0] == off[1] - 2 and off[1] in names:
        drop = {0: "D", -1: "C#", -2: "C", -3: "B", -4: "A#", -5: "A"}.get(off[1])
        return f"Drop {drop} (guitar)" if drop else ""
    return ""


def _gp_tuning(gp: dict, tab_tuning, auto_tuning: bool, res: Result, guitar: bool = False):
    """Track note + the Guitar Pro file's tuning for the tab (its strings kept).
    Returns (tab_tuning, gp_strings, auto_tuning)."""
    gp_strings = None
    res.warnings.append(
        ("Lead: " if guitar else "") + f"Guitar Pro track {gp['track_no']} '{gp['track']}'"
        + (f" (of {len(gp['tracks'])}: {', '.join(gp['tracks'])}; "
           f"{'--lead-track' if guitar else '--track'} to choose)"
           if len(gp["tracks"]) > 1 else "")
        + (" — written an octave up (guitar tuning), moved down." if gp.get("octave") else ".")
        + (f" {gp['muted']} dead note(s) left out." if gp.get("muted") else "")
        + (" Its repeat signs are read once (Guitar Pro 6–8 files): if the song plays them, "
           "save the tab as .gp5 (Guitar Pro / TuxGuitar) and use that." if gp.get("repeats_once")
           else ""))
    if guitar:
        if gp.get("tuning"):
            st = tuple(int(v) for v in gp["tuning"])
            tab_tuning = _fretting().Tuning(st, guitar_tuning_label(st))
            gp_strings = st
            res.warnings.append(f"Lead tuning from the Guitar Pro file: {tab_tuning.label()}; "
                                f"strings and frets as in the tab.")
        else:
            res.warnings.append("Lead: the Guitar Pro track isn't a 6-string guitar tuning — its notes are "
                                "used, the strings and frets are chosen again (E standard).")
        return tab_tuning, gp_strings, False
    if gp.get("tuning") and (auto_tuning or (tab_tuning is not None
                                             and list(tab_tuning.strings) == gp["tuning"])):
        tab_tuning = _fretting().parse_tuning(gp["tuning"])
        named = [k for k, v in _fretting().PRESETS.items() if tuple(v) == tab_tuning.strings]
        if named:
            tab_tuning = _fretting().parse_tuning(named[0])
        gp_strings = tuple(gp["tuning"])
        auto_tuning = False
        res.warnings.append(f"Tuning from the Guitar Pro file: {tab_tuning.label()}; "
                            f"strings and frets as in the tab.")
    return tab_tuning, gp_strings, auto_tuning


def _add_hints(res: Result, hints: list[dict], out: Path, opts: Options, input_path: Path,
               payload: dict | None = None) -> None:
    sg = _sibling("suggest")
    res.suggestions = list(res.suggestions) + [h for h in hints if h not in res.suggestions]
    res.rerun = sg.command(res.suggestions, str(Path(out).resolve()),
                           f"--shift {opts.rs_shift:g}" if opts.rs_shift else "",
                           source=str(Path(input_path).resolve()))
    if payload is not None:
        payload["suggestions"] = res.suggestions
    for h in hints:
        res.warnings.append(f"Worth trying {sg._arg(h)}: {h['why']}.")
    new_sep = any(h.get("source") for h in res.suggestions)
    res.warnings = [w for w in res.warnings if not w.startswith(("Re-run on the result folder", "Run again:"))]
    res.warnings.append(("Run again: " if new_sep else "Re-run on the result folder (no new separation): ")
                        + res.rerun)


# ── DLC Builder project, song audio, cover / lyrics ──────────────────────

def song_audio_name(shift: float = 0.0) -> str:
    """song.ogg, or song_lead5s.ogg when the XML is moved for EOF's lead-in."""
    return "song.ogg" if not shift else f"song_lead{shift:g}s.ogg"


def write_song_audio(folder: Path, audio: np.ndarray, sr: int, shift: float = 0.0) -> str:
    """The song for DLC Builder, moved like the XML (silence added for a
    lead-in, cut for a negative shift). Ogg Vorbis (wav if that fails)."""
    import soundfile as sf
    a = np.atleast_2d(np.asarray(audio, np.float32))
    n = int(round(abs(shift) * sr))
    if shift > 0:
        a = np.concatenate([np.zeros((a.shape[0], n), np.float32), a], axis=1)
    elif shift < 0:
        a = a[:, n:]
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak > 0.999:
        a = a * (0.999 / peak)
    name = song_audio_name(shift)
    # in blocks: libsndfile's Vorbis encoder crashes the whole process (segfault)
    # when a long song is written in one call
    block = 32768
    tmp = folder / (".part_" + name)
    try:
        with sf.SoundFile(str(tmp), "w", sr, a.shape[0], format="OGG", subtype="VORBIS") as f:
            for i in range(0, a.shape[1], block):
                f.write(a[:, i:i + block].T)
        os.replace(tmp, folder / name)
    except Exception:  # noqa: BLE001 — libsndfile without Vorbis
        tmp.unlink(missing_ok=True)
        name = name[:-4] + ".wav"
        sf.write(str(folder / name), a.T, sr, subtype="PCM_16")
    return name


def _complete_audio(path: Path, folder: Path, shift: float) -> bool:
    """An earlier song*.ogg is whole: readable and as long as the stems (+ the
    lead-in) — a run that crashed while writing it (1.2.6–1.2.8) left it cut."""
    try:
        import soundfile as sf
        dur = float(sf.info(str(path)).duration)
        ref = next((float(sf.info(str(p)).duration) for p in sorted(folder.iterdir())
                    if p.suffix.lower() in (".wav", ".flac") and not p.stem.startswith("song")), None)
    except Exception:  # noqa: BLE001
        return False
    return dur > 1.0 and (ref is None or abs(dur - (ref + shift)) < 1.0)


def song_audio_for(folder: Path, shift: float = 0.0, source: str | Path | None = None) -> tuple[str, str]:
    """(audio file for the project, note). Reuses an earlier song*.ogg made
    for this shift; else rebuilds it from the song file (next to the folder)
    or from the stems (bass + backing)."""
    folder = Path(folder)
    name = song_audio_name(shift)
    for cand in (name, name[:-4] + ".wav"):
        if (folder / cand).is_file() and _complete_audio(folder / cand, folder, shift):
            return cand, ""
    src = None
    if source:
        for p in (Path(source), folder.parent / Path(source).name, folder / Path(source).name):
            if p.is_file() and p.suffix.lower() not in (".json",):
                src = p
                break
    try:
        if src is not None:
            if src.suffix.lower() in _sibling("dlcproject").AUDIO_EXTS and not shift and src.parent == folder:
                return src.name, ""
            return write_song_audio(folder, load_audio(src, 44100, channels=2), 44100, shift), ""
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".wav", ".flac"))
        backing = [p for p in files if p.stem.startswith("backing_no_")]
        if backing:
            removed = backing[0].stem[len("backing_no_"):].split("_")
            parts = [backing[0]] + [p for p in files if p.stem in removed]
            if len(parts) == 1 + len(removed):
                data = [load_audio(p, 44100, channels=2) for p in parts]
                n = max(d.shape[1] for d in data)
                mix = np.sum([np.pad(d, ((0, 0), (0, n - d.shape[1]))) for d in data], axis=0)
                return write_song_audio(folder, mix, 44100, shift), ""
    except Exception as e:  # noqa: BLE001
        return "", f"song audio not made ({e}) — set it in DLC Builder"
    return "", "no song audio found for the project — set it in DLC Builder (wav/ogg)"


RHYTHM_STATE = ".rhythm_source.json"   # the tab the Rhythm arrangement was last taken from
BONUS_STATE = ".rhythm_bonus_source.json"   # … and the Bonus Rhythm's


def bonus_step(folder: Path, tab, track, shift: float, meta: dict) -> tuple[Path | None, list[str]]:
    """The Bonus Rhythm (rhythm_bonus_RS2.xml) from ``tab``, else from the tab it was taken from before."""
    folder = Path(folder)
    state = folder / BONUS_STATE
    src, trk, again = (Path(tab), track, False) if tab else (None, None, False)
    if src is None:
        try:
            st = json.loads(state.read_text(encoding="utf-8"))
            p = Path(st.get("tab") or "")
            p = p if p.is_absolute() else folder / p
            if p.is_file():
                src, trk, again = p, st.get("track"), True
        except (OSError, ValueError):
            pass
    if src is None:
        return None, []
    rim = _sibling("rhythmimport")
    try:
        path, rep = rim.write_bonus(folder, src, trk, shift, meta)
    except Exception as e:  # noqa: BLE001
        return None, [f"Bonus Rhythm not written: {e}"]
    try:
        rel = src.name if src.parent.resolve() == folder.resolve() else str(src.resolve())
        state.write_text(json.dumps({"tab": rel, "track": trk}), encoding="utf-8")
    except OSError:
        pass
    line = rim.report_line(rep).replace("Rhythm — ", "Bonus Rhythm — ", 1)
    return path, [("(again from the tab it was taken from) " if again else "") + line
                  + f" → {path.name} (a Bonus arrangement)"]


def rhythm_step(folder: Path, tab, track, draft: bool, chords: str, strum: str, shift: float, meta: dict,
                shapes: str) -> tuple[Path | None, list[str], str | None]:
    """The Rhythm arrangement of a run: from ``tab`` (--rhythm-notes-from / --gp), else from the tab it
    was taken from before (re-runs on the folder keep your rhythm), else the draft (--rhythm). A draft
    doesn't replace a rhythm taken from a tab unless --chords or --strum ask for one. Returns
    (rhythm_RS2.xml or None, log lines, the tab used or None)."""
    folder = Path(folder)
    lines: list[str] = []
    state = folder / RHYTHM_STATE
    remembered = None
    try:
        st = json.loads(state.read_text(encoding="utf-8"))
        p = Path(st.get("tab") or "")
        p = p if p.is_absolute() else folder / p
        if p.is_file():
            remembered = (p, st.get("track"))
    except (OSError, ValueError):
        pass
    wants_new_draft = draft and (str(chords or "auto").lower() != "auto" or str(strum or "auto").lower() != "auto")
    src, trk, from_tab = (Path(tab), track, True) if tab else (None, None, False)
    if src is None and remembered and not wants_new_draft:
        src, trk, from_tab = remembered[0], remembered[1], True
        lines.append(f"Rhythm from {src.name} again (the tab it was taken from"
                     + ("; --rhythm with --chords / --strum makes a new draft" if draft else "") + ").")
    if src is None and draft:
        try:
            rd = _sibling("rhythm").run(folder, chords, strum, shift, together=False)
            src = Path(rd["file"])
            lines.append(_sibling("rhythm").summary(rd))
        except Exception as e:  # noqa: BLE001
            lines.append(f"Rhythm draft not made: {e}")
    if src is None:
        return None, lines, None
    try:
        rim = _sibling("rhythmimport")
        rpath, rrep = rim.write_folder(folder, src, trk, shift, meta, shapes=shapes)
        lines.append(rim.report_line(rrep))
    except Exception as e:  # noqa: BLE001 — never fail the job over the extra arrangement
        lines.append(f"Rhythm XML not written: {e}")
        return None, lines, None
    try:
        if from_tab:
            rel = src.name if src.parent.resolve() == folder.resolve() else str(src.resolve())
            state.write_text(json.dumps({"tab": rel, "track": trk}), encoding="utf-8")
        else:
            state.unlink(missing_ok=True)
    except OSError:
        pass
    return rpath, lines, (str(src) if from_tab else None)


def write_dlc_project(folder: str | Path, charter: str = "", meta: dict | None = None, shift: float = 0.0,
                      mix: np.ndarray | None = None, sr: int = 44100,
                      source: str | Path | None = None, tone: str = "",
                      rhythm_tone: str = "") -> tuple[str, list[str]]:
    """Song audio + ``Artist_Title.rs2dlc`` in ``folder``; (file name, warnings).
    ``tone``: a tone of DLC Builder's tone collection to use as the base tone; ``rhythm_tone``: the
    rhythm guitar's — from the collection or another project (``song.rs2dlc:AC``)."""
    folder = Path(folder)
    warns = []
    dp = _sibling("dlcproject")
    tone_entry = None
    if str(tone or "").strip():
        try:
            hit = dp.find_tone(tone)
            tone_entry = dp.tone_entry(hit)
            warns.append(f"Base tone from DLC Builder's {hit['db']} tone collection: {hit['label']} "
                         f"(key {tone_entry['Key']}).")
        except ValueError as e:
            warns.append(f"Base tone not set: {e}.")
    r_entry = None
    if str(rhythm_tone or "").strip() and (Path(folder) / "rhythm_RS2.xml").is_file():
        try:
            if dp.builtin_tone(rhythm_tone):
                r_entry = dp.builtin_tone(rhythm_tone)
                dp.write_tone_file(folder, r_entry)
                warns.append(f"DLC Builder project: rhythm tone {r_entry['Key']} (this tool's own; also in "
                             f"{r_entry['Key']}.tone.json).")
            elif ".rs2dlc" in rhythm_tone.lower():
                r_entry = dp.tone_from_project(rhythm_tone)
                warns.append(f"DLC Builder project: rhythm tone {r_entry.get('Key')} from {Path(rhythm_tone.split('.rs2dlc')[0]).name}.rs2dlc.")
            else:
                hit = dp.find_tone(rhythm_tone)
                r_entry = dp.tone_entry(hit)
                warns.append(f"DLC Builder project: rhythm tone from the {hit['db']} tone collection: {hit['label']}.")
        except ValueError as e:
            warns.append(f"Rhythm tone not set: {e}.")
    if mix is not None:
        audio, note = write_song_audio(folder, mix, sr, shift), ""
    else:
        audio, note = song_audio_for(folder, shift, source)
    if note:
        warns.append(note)
    path = dp.write(folder, charter=charter, meta=meta, audio=audio, tone=tone_entry, rhythm_tone=r_entry)
    who = f" (author {charter})" if charter else " (author: DLC Builder's charter name — set charter in stems2midi.ini)"
    warns.append(f"DLC Builder project: {path.name}{who} — open it in DLC Builder, "
                 + ("check the tones, build." if tone_entry else "add tones, build."))
    return path.name, warns


def write_feedpak(folder: str | Path, meta: dict | None = None, shift: float = 0.0, charter: str = "",
                  model: str | None = None, copy_to: str = "", mix: np.ndarray | None = None, sr: int = 44100,
                  source: str | Path | None = None, log=None) -> tuple[str, list[str]]:
    """``Artist - Title.feedpak`` in ``folder`` (and a copy in ``copy_to``):
    the arrangements, the stems (bass off), beats/sections, lyrics, cover —
    for FeedBack itself. (file name, warnings)."""
    folder = Path(folder)
    warns = []
    name = song_audio_name(shift)
    if not ((folder / name).is_file() and _complete_audio(folder / name, folder, shift)):
        if mix is not None:
            name = write_song_audio(folder, mix, sr, shift)
        else:
            name, note = song_audio_for(folder, shift, source)
            if note:
                warns.append(note)
    if model is None:
        try:
            model = json.loads((folder / "stems2midi.json").read_text(encoding="utf-8")).get("model")
        except (OSError, ValueError):
            model = None
    fp = _sibling("feedpak")
    path, w = fp.build(folder, meta, shift, charter=charter, song_audio=name, model=model, log=log)
    warns += [f"FeedBack package: {x}." for x in w]
    msg = f"FeedBack package: {path.name} — FeedBack plays it with a mixer per stem (bass off)"
    if str(copy_to or "").strip():
        try:
            import shutil
            dest = Path(str(copy_to).strip()).expanduser()
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / path.name)
            msg += f"; copied to {dest}"
        except OSError as e:
            warns.append(f"FeedBack package not copied to {copy_to}: {e}.")
    else:
        msg += "; copy it to FeedBack's songs folder (or set feedpak_dir in stems2midi.ini)"
    warns.append(msg + ".")
    return path.name, warns


def _audio_seconds(path: Path) -> float:
    try:
        import soundfile as sf
        with quiet_decoder(), mp3_without_tags(path) as plain:
            return float(sf.info(plain).duration)
    except Exception:  # noqa: BLE001
        return 0.0


def name_meta(name: str | Path | None, folder: str | Path | None = None) -> dict:
    """Artist/title/album/year from a song file's name ("Artist - Title.mp3"),
    completed from its tags (ID3…) when the file is found — as given, next to
    the result folder or in it."""
    guess = _sibling("rsexport").guess_meta(str(name or ""))
    if not name:
        return guess
    cands = [Path(str(name))]
    if folder is not None:
        cands += [Path(folder).parent / Path(str(name)).name, Path(folder) / Path(str(name)).name]
    for p in cands:
        try:
            if p.is_file() and p.suffix.lower() not in (".json", ".xml"):
                return _sibling("audiotags").tag_meta(p, guess)
        except OSError:
            continue
    return guess


def _meta_from_tags(input_path: Path, out: Path, opts: Options, res: Result) -> None:
    """Fill opts.meta from the song file's tags when its name has no artist,
    and save its embedded cover as cover.jpg."""
    at = _sibling("audiotags")
    try:
        got = name_meta(input_path)
        used = got.pop("from_tags", [])
        for k in used:
            if not opts.meta.get(k) and got.get(k):
                opts.meta[k] = got[k]
        if used:
            res.warnings.append("From the file's tags: " + ", ".join(f"{k} {got[k]!r}" for k in used) + ".")
        cover = at.save_cover(input_path, out)
        if cover:
            res.warnings.append(f"Cover from the file's tags: {cover}.")
    except Exception as e:  # noqa: BLE001 — tags are a bonus
        res.warnings.append(f"File tags not read: {e}.")


def _fetch_meta(folder: Path, input_path: Path, opts: Options, res: Result, log=None) -> None:
    """Cover + lyrics into ``folder``; fills missing album/year and, without
    --lyrics, uses the lyrics found."""
    mf = _sibling("metafetch")
    mf.set_version(__version__)
    guess = name_meta(input_path)
    artist = opts.meta.get("artist") or guess.get("artist") or ""
    title = opts.meta.get("title") or guess.get("title") or ""
    got = mf.fetch(folder, artist, title, opts.meta.get("album") or guess.get("album") or "",
                   _audio_seconds(input_path),
                   log=log or (lambda m: None))
    res.fetched = got
    for n in got["notes"]:
        res.warnings.append(f"Web lookup: {n}.")
    if got["album"] and not opts.meta.get("album"):
        opts.meta["album"] = got["album"]
    if got["year"] and not opts.meta.get("year"):
        opts.meta["year"] = got["year"]
    if got["lyrics"] and not opts.lyrics:
        text = (folder / got["lyrics"]).read_text(encoding="utf-8")
        if text.strip():
            opts.lyrics = text
            res.warnings.append(f"Lyrics from the web ({got['lyrics']}) lined up with the vocals — check them; "
                                f"edit the file and run on the folder with --lyrics to redo.")


def default_out_dir(input_path: str | Path) -> Path:
    """<song>_stems next to the audio file (the name cleaned as in the Rocksmith XML)."""
    input_path = Path(input_path)
    return input_path.with_name((_sibling("rsexport").clean_name(input_path.stem) or input_path.stem) + "_stems")


def run_pipeline(input_path: str | Path, out_dir: str | Path | None = None,
                 opts: Options | None = None, progress: ProgressCB = None,
                 _model=None) -> Result:
    opts = opts or Options()
    t0 = time.monotonic()
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    out = Path(out_dir) if out_dir else default_out_dir(input_path)
    out.mkdir(parents=True, exist_ok=True)
    res = Result(out_dir=str(out), model=None if opts.skip_separation else opts.model)

    # progress budget: separation dominates when it runs
    sep_w = 0.0 if opts.skip_separation else 0.75
    midi_w = 1.0 - sep_w - 0.05

    def report(frac, stage, msg):
        if progress:
            progress(max(0.0, min(1.0, frac)), stage, msg)

    opts.meta = dict(opts.meta or {})
    _meta_from_tags(input_path, out, opts, res)
    if opts.fetch_meta:
        report(0.005, "fetch", "Looking up album art and lyrics…")
        _fetch_meta(out, input_path, opts, res, log=lambda m: report(0.005, "fetch", m))

    stems_audio: dict[str, np.ndarray] = {}
    sr = 44100
    weak_hint = None
    low, bass_gap = "", None             # source quality / empty bass stem (problems at the end)
    if opts.skip_separation:
        report(0.01, "decode", "Decoding audio…")
        name = (opts.midi_stems or ("bass",))[0]
        stems_audio[name] = load_audio(input_path, sr, channels=2)
        res.device = "n/a"
    else:
        low = input_quality(input_path)
        stems_audio, sr, dev = separate(
            input_path, opts.model, opts.device, opts.shifts, opts.overlap,
            progress=lambda f, s, m: report(f * sep_w, s, m), repo=opts.repo, _model=_model,
        )
        res.device = dev
        try:
            bass_gap = empty_bass_gap(stems_audio, sr)
        except Exception:  # noqa: BLE001 — a check
            bass_gap = None
        if opts.model != DEFAULT_MODEL and _model is None and "bass" in opts.midi_stems:
            gap = bass_gap
            if gap is not None and gap >= EMPTY_STEM_DB:
                report(sep_w * 0.5, "separate", f"The {opts.model} bass stem came out empty — separating "
                                                f"again with {DEFAULT_MODEL}…")
                try:
                    st2, sr2, dev2 = separate(input_path, DEFAULT_MODEL, opts.device, opts.shifts, opts.overlap,
                                              progress=lambda f, s, m: report(sep_w * (0.5 + 0.5 * f), s, m),
                                              repo=opts.repo)
                    gap2 = empty_bass_gap(st2, sr2)
                    if gap2 is not None and gap2 < gap - 20:
                        stems_audio, sr, res.device, res.model = st2, sr2, dev2, DEFAULT_MODEL
                        bass_gap = gap2
                        res.warnings.append(
                            f"The {opts.model} separation left the bass stem empty ({gap:.0f} dB under the song's "
                            f"low end) — separated again with {DEFAULT_MODEL} ({gap2:.0f} dB).")
                    else:
                        res.warnings.append(f"The bass stem is empty with {opts.model} and {DEFAULT_MODEL} too: "
                                            "is there a bass in this song? (A better copy of the file may help.)")
                except Exception as e:  # noqa: BLE001
                    res.warnings.append(f"The {opts.model} bass stem is empty; {DEFAULT_MODEL} not tried: {e}")

        report(sep_w, "write", "Writing stems…")
        wanted = list(opts.stems)
        if opts.lyrics and "vocals" not in wanted and "all" not in wanted:
            wanted.append("vocals")             # the lyrics are lined up with it (and you'll want it)
        for name in _expand_stems(wanted, stems_audio):
            res.stems[name] = write_audio(out / name, stems_audio[name], sr, opts.audio_format).name
        if opts.backing:
            removed = [s for s in opts.backing_remove if s in stems_audio]
            if removed:
                keep = [s for s in stems_audio if s not in removed]
                backing = np.sum([stems_audio[s] for s in keep], axis=0)
                fname = "backing_no_" + "_".join(removed)
                res.stems[fname] = write_audio(out / fname, backing, sr, opts.audio_format).name
        missing = [s for s in opts.midi_stems if s not in stems_audio]
        if missing:
            res.warnings.append(f"Model '{opts.model}' has no stem(s) {missing}; skipped for MIDI.")
        if opts.suggest and "bass" in opts.midi_stems:
            try:
                weak_hint = _sibling("suggest").weak_stem(stems_audio, sr, opts.model)
            except Exception as e:  # noqa: BLE001 — hints are extras
                res.warnings.append(f"Bass stem check not done: {e}")

    # ── tempo from the full mix (sum of stems == mix) ────────────────────
    midi_targets = [s for s in opts.midi_stems if s in stems_audio]
    base = sep_w + 0.05
    if midi_targets:
        import librosa
        mix_mono = np.sum([a for a in stems_audio.values()], axis=0).mean(axis=0)
        downbeats, beat_src = None, ""
        if opts.bpm:
            # fixed tempo: constant grid, phase is fitted to the notes later
            bpm, beats = float(opts.bpm), np.array([])
        elif opts.beats:
            # the beats an earlier run found in the full mix (a result folder re-run)
            beats = np.asarray(opts.beats, float)
            downbeats = np.asarray(opts.downbeats, float) if opts.downbeats else None
            beat_src = ""
            bpm = float(60.0 / np.median(np.diff(beats))) if len(beats) > 1 else 120.0
        else:
            report(base, "tempo", "Estimating tempo…")
            downbeats = None
            if str(opts.beat_tracker or "auto").lower() in ("auto", "beat_this") and beat_this_available():
                try:
                    report(base, "tempo", "Finding the beats (Beat This!)…")
                    bpm, beats, downbeats = estimate_beats_beat_this(
                        mix_mono, sr, resolve_device(opts.device), opts.repo)
                    beat_src = "Beat This!"
                    res.warnings.append(f"Beats and bar lines from Beat This! ({bpm:g} BPM).")
                except Exception as e:  # noqa: BLE001 — librosa is always there
                    res.warnings.append(f"Beat This! not used ({e}); beats from librosa.")
                    downbeats = None
            elif str(opts.beat_tracker).lower() == "beat_this":
                res.warnings.append("Beat This! isn't installed (pip install beat-this, or ATUALIZAR.bat "
                                    "-BeatThis); beats from librosa.")
            if downbeats is None:
                bpm, beats = estimate_tempo(librosa.resample(mix_mono, orig_sr=sr, target_sr=22050), 22050)
                beat_src = "librosa"
            if opts.skip_separation:
                res.warnings.append("Tempo was detected from the stem alone and may be off; "
                                    "set the BPM for reliable quantization.")
        res.bpm = bpm

        has_bp = check_environment()["basic_pitch"] is not None if opts.engine != "pyin" else False
        share = midi_w / len(midi_targets)
        for i, stem in enumerate(midi_targets):
            engine = pick_engine(stem, opts.engine, has_bp)
            lead = stem == "guitar" and opts.lead
            if lead:
                engine = "pyin"                 # a solo line: one note at a time
            lo, hi = PITCH_RANGES.get(stem, ("C1", "C7"))
            tab_tuning = None
            gp_strings = None          # tuning of a Guitar Pro file whose strings are kept
            sections_info = None       # --sections-from: where each example was placed
            auto_sus = False           # switched to --sustained by itself (most notes cut in pieces)
            auto_tuning = stem == "bass" and str(opts.tuning or "").strip().lower() in _fretting().AUTO_TUNINGS
            auto_five = auto_tuning and str(opts.tuning).strip().lower() == "auto5"
            if lead:
                tab_tuning = _fretting().Tuning(GUITAR_STANDARD, "E standard (guitar)")
            if stem == "bass" and opts.tuning:
                tab_tuning = _fretting().parse_tuning("4" if auto_tuning else opts.tuning)
                # listen down to B0 (or the lowest open string, if lower) so notes
                # below a 4-string's E can be noticed and a 5-string suggested
                lo = _fretting().midi_to_note(min(tab_tuning.strings[0], _fretting().LOWEST_TRACKED) - 1)
            lo, hi = opts.fmin or lo, opts.fmax or hi
            start = base + i * share

            def sub(f, s, m, _st=start):
                report(_st + f * share, s, f"[{stem}] {m}")

            sub(0.0, "transcribe", f"Transcribing with {engine}…")

            def no_doubles(ns, _stem=stem):
                ns, k = merge_double_attacks(ns, beats, bpm, stems_audio[_stem], sr)
                if _stem == "bass":
                    ns, ks = split_soft_repeats(ns, stems_audio[_stem], sr, beats)
                    if ks:
                        res.warnings.append(f"[{_stem}] {ks} fast repeat(s) of a ringing note found by their "
                                            "pick / finger click (the low end hardly dips between them).")
                if k:
                    res.warnings.append(f"[{_stem}] {k} repeated note(s) without an attack of their own (noise "
                                        "just before the attack, or one sound cut in two) merged into the "
                                        "real one.")
                ns, flicks = drop_offbeat_flicks(ns, beats, bpm)
                if flicks:
                    res.warnings.append(
                        f"[{_stem}] {len(flicks)} very short note(s) off the beat grid, crowding the next or "
                        "previous note (faster than the song's 1/16s: strum / fret noise, a slide's passing "
                        "pitch) merged into their neighbour: " + ", ".join(_mmss(t) for t in flicks[:12])
                        + (" …" if len(flicks) > 12 else "") + ".")
                return ns
            # a Guitar Pro / MIDI / MusicXML file for this stem: bass (--sections-from /
            # --notes-from) or the lead guitar (--lead-sections-from / --lead-notes-from)
            if stem == "bass":
                sec_file, nf_file, nf_track, nf_use = (opts.sections_from, opts.notes_from, opts.notes_track,
                                                       opts.notes_use)
            elif lead:
                sec_file, nf_file, nf_track, nf_use = (opts.lead_sections_from, opts.lead_notes_from,
                                                       opts.lead_track, "all")
            else:
                sec_file = nf_file = nf_track = None
                nf_use = "all"
            kind = "guitar" if lead else "bass"
            prefer = "high" if lead else "low"
            what = "lead guitar" if lead else stem
            if sec_file:
                engine = "pyin+sections"
                y_m = stems_audio[stem].mean(axis=0)
                sub(0.05, "transcribe", f"Reading the examples in {Path(sec_file).name}…")
                raw, gp = _sibling("notesimport").read_gp(sec_file, nf_track, kind)
                tab_tuning, gp_strings, auto_tuning = _gp_tuning(gp, tab_tuning, auto_tuning, res, guitar=lead)
                auto = no_doubles(transcribe_pyin(y_m, sr, lo, hi, opts.min_note_ms,
                                                  progress=lambda f, st, m: sub(0.1 + 0.6 * f, st, m),
                                                  sustained=opts.sustained))
                sub(0.75, "transcribe", "Finding where each example is played…")
                gs_mod = _sibling("gpsections")
                placed = gs_mod.place(raw, gp, y_m, sr, beats, bpm, allowed=_sibling("chart_tools").RS_SECTIONS,
                                      onsets=stem_onsets(y_m, sr))
                ex_notes = [Note(start=n["t"], end=n["t"] + n["d"], pitch=n["m"], tech=n.get("tech"),
                                 legato=bool(n.get("lg")), string=n.get("s")) for n in placed["notes"]]
                notes = merge_notes(auto, ex_notes, placed["ranges"], prefer)
                sections_info = {"file": Path(sec_file).name, "occurrences": [
                    {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}
                    for o in placed["occurrences"]], "ratio": placed["ratio"]}
                if placed["parts"] and not opts.parts:
                    opts.parts = placed["parts"]        # the markers become the Rocksmith sections
                res.warnings.append(("Lead — " if lead else "") + f"{Path(sec_file).name}: "
                                    + placed["report"].replace("\n", "; ")
                                    + " — the rest is the built-in transcription.")
                if not placed["occurrences"]:
                    res.warnings.append(f"None of the examples matched the {stem} stem: same song / version? Same "
                                        "tuning? Each example must start on its first beat (marker on that bar).")
            elif nf_file:
                use = (nf_use or "all").strip()
                if use.lower() == "marks":       # the bars marked while playing in FeedBack (marks.py)
                    mb = _sibling("marks").marked_bars(out, stem)
                    if mb:
                        use = _sibling("marks").bar_ranges(mb)
                        res.warnings.append(f"Bars marked while playing ({stem}.marks.json): {use}.")
                    else:
                        res.warnings.append(f"--use marks: no {stem}.marks.json with bars in the folder (export "
                                            "the marks from the plugin screen first) — the file is used "
                                            "everywhere.")
                        use = "all"
                engine = "file" if use.lower() == "all" else "pyin+file"
                sub(0.05, "transcribe", f"Lining up the notes of {Path(nf_file).name}…")
                prev_bm = None          # a tab written on this folder's bars: placed beat for beat
                try:
                    _prev = out / ("guitar.notes.json" if lead else "bass.notes.json")
                    if not _prev.is_file():
                        _prev = out / "bass.notes.json"
                    if _prev.is_file():
                        _ppl = json.loads(_prev.read_text(encoding="utf-8"))
                        if _ppl.get("beats"):
                            prev_bm = _sibling("rsexport").beat_map_for(_ppl, shift=opts.rs_shift)
                except (OSError, ValueError):
                    prev_bm = None
                file_notes, imp = notes_from_file(nf_file, stems_audio[stem].mean(axis=0), sr, nf_track, kind,
                                                  beat_map=prev_bm, shift=opts.rs_shift)
                gp = imp.get("gp")
                if gp:
                    tab_tuning, gp_strings, auto_tuning = _gp_tuning(gp, tab_tuning, auto_tuning, res, guitar=lead)
                if imp.get("unmatched"):
                    res.warnings.append(
                        f"Where the file's notes mostly miss the {what} attacks (a part missing, repeated or "
                        "played differently in the file? check in EOF): "
                        + ", ".join(f"{_mmss(a)}-{_mmss(b)}" for a, b in imp["unmatched"]) + ".")
                notes = file_notes
                if engine == "pyin+file":
                    auto = no_doubles(transcribe_pyin(stems_audio[stem].mean(axis=0), sr, lo, hi, opts.min_note_ms,
                                                      progress=lambda f, st, m: sub(0.1 + 0.7 * f, st, m),
                                                      sustained=opts.sustained))
                    dur = mix_mono.shape[-1] / sr
                    bars = song_bars(auto, beats, bpm, dur, opts.rs_shift)
                    if use.lower() == "doubtful":
                        sub(0.85, "review", "Finding the doubtful bars…")
                        rv = _sibling("review")
                        checked = rv.review(stems_audio[stem], sr,
                                            [{"t": n.start, "d": n.duration, "m": n.pitch} for n in auto],
                                            [(a, b) for _k, a, b in bars])
                        chosen = [(k, a, b) for (k, a, b), c in zip(bars, checked) if c["level"] != "ok"]
                    else:
                        ranges = parse_bar_spec(use, bars, opts.rs_shift)
                        chosen = [(k, a, b) for k, a, b in bars
                                  if any(x - 0.05 <= a and b <= y + 0.05 for x, y in ranges)] or \
                                 [(0, x, y) for x, y in ranges]
                    notes = merge_notes(auto, file_notes, [(a, b) for _k, a, b in chosen], prefer)
                    nums = [k for k, _a, _b in chosen if k]
                    merge_msg = (
                        f"Bars from {Path(nf_file).name}: {len(chosen)} of {len(bars)}"
                        + (f" ({_compact_ranges(nums)})" if nums else "")
                        + "; the rest is the built-in transcription.")
                else:
                    merge_msg = ""
                res.warnings.append(
                    ("Lead — " if lead else "")
                    + f"Notes from {Path(nf_file).name}: {imp['notes']} lined up with the {stem} stem "
                    f"({imp['share_on_attack']:.0%} on an attack; offset {imp['offset']:+.2f} s; "
                    f"{imp.get('shortened', 0)} shortened to where the stem goes quiet"
                    + (f"; {imp['outside']} fall outside the audio, left out" if imp.get("outside") else "")
                    + ("; no single tempo ratio fitted — lined up note by note with a quick transcription "
                       "of the stem" if imp.get("method") == "notes" else "")
                    + (f"; {imp['tempo_note']}" if imp["tempo_note"] else "") + ").")
                if merge_msg:
                    res.warnings.append(merge_msg)
                if imp["share_on_attack"] < 0.4:
                    res.warnings.append("Few of those notes fall on an attack of the stem — is it the same "
                                        "song / version? Check the result in EOF.")
            elif engine == "pyin":
                notes = no_doubles(transcribe_pyin(stems_audio[stem].mean(axis=0), sr, lo, hi,
                                                   opts.min_note_ms, progress=sub, sustained=opts.sustained))
                if not opts.sustained and opts.auto_sustained and stem == "bass" and len(notes) >= 20:
                    try:
                        sg = _sibling("suggest")
                        flat, pairs = sg.chopped_notes(sg._mono(stems_audio[stem], sr),
                                                       [{"t": n.start, "d": n.duration, "m": n.pitch} for n in notes])
                    except Exception as e:  # noqa: BLE001
                        flat = pairs = 0
                        log.debug("chopped notes: %s", e)
                    if flat >= AUTO_SUSTAINED_SHARE * len(notes) and flat >= 0.5 * max(1, pairs):
                        sub(0.95, "transcribe", "Long held notes cut in pieces — transcribing again as --sustained…")
                        before = len(notes)
                        notes = no_doubles(transcribe_pyin(stems_audio[stem].mean(axis=0), sr, lo, hi,
                                                           opts.min_note_ms, sustained=True))
                        auto_sus = True
                        res.warnings.append(
                            f"{flat} of {before} notes started with no new attack right after a note of the same "
                            f"pitch (long held notes cut in pieces): transcribed again as --sustained → "
                            f"{len(notes)} notes. Run with --no-auto-sustained to keep the pieces.")
            else:
                src = out / res.stems[stem] if stem in res.stems else None
                tmp = None
                if src is None:  # stem wasn't saved: write a temp file for basic-pitch
                    tmp = write_audio(out / f".tmp_{stem}", stems_audio[stem], sr, "wav")
                    src = tmp
                try:
                    notes = transcribe_basic_pitch(src, lo, hi, opts.min_note_ms,
                                                   mono=stem in ("bass", "vocals"), progress=sub)
                finally:
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
            if stem == "bass" and not (nf_file or sec_file) and opts.chord_roots and notes:
                try:            # the chords of chords.txt (--rhythm): a fifth heard where the root is played
                    ctx = out / _sibling("rhythm").CHORDS_TXT
                    _pn = out / "bass.notes.json"
                    if ctx.is_file() and _pn.is_file():
                        _bm = _sibling("rsexport").beat_map_for(json.loads(_pn.read_text(encoding="utf-8")),
                                                                 shift=opts.rs_shift)
                        _ch = _sibling("rhythm").read_chords_file(ctx.read_text(encoding="utf-8", errors="ignore"),
                                                                   _bm, opts.rs_shift)
                        _mv = _sibling("rhythm").fifths_to_roots(notes, _ch or [], lo, hi)
                        if _mv:
                            res.warnings.append(
                                f"Bass: {len(_mv)} note(s) on the chord's fifth where the bass never plays the "
                                f"chord's root ({ctx.name}) — the stem's harmonic heard instead of the low note — "
                                "moved to the root: " + ", ".join(_mmss(t) for t in _mv[:12])
                                + (" …" if len(_mv) > 12 else "") + " (--no-chord-roots to keep them).")
                except (OSError, ValueError) as e:
                    log.debug("chord roots: %s", e)
            pre_only = [{"t": n.start, "d": n.duration, "m": n.pitch} for n in notes]
            if stem == "bass" and opts.only:
                try:
                    keep = parse_bar_spec(opts.only, song_bars(notes, beats, bpm, mix_mono.shape[-1] / sr,
                                                               opts.rs_shift))
                    before = len(notes)
                    notes = [n for n in notes if any(a - 0.05 <= n.start < b for a, b in keep)]
                    res.warnings.append(f"Bass only in {opts.only}: {before - len(notes)} note(s) elsewhere "
                                        f"dropped (other low instruments in the bass stem).")
                except ValueError as e:
                    res.warnings.append(f"--only ignored: {e}")
            if opts.quantize:
                notes = quantize_notes(notes, beats, bpm, opts.quantize)

            rec_cents = None
            if notes and stem in ("bass", "guitar"):
                sub(0.96, "tab", "Measuring the recording's tuning (A440)…")
                try:
                    rec_cents = notes_cents(stems_audio[stem], sr, [(n.start, n.duration, n.pitch) for n in notes])
                except Exception as e:  # noqa: BLE001 — an extra
                    log.debug("tuning (cents): %s", e)
                if rec_cents is not None and abs(rec_cents) >= opts.cents_min:
                    res.warnings.append(
                        ("Lead — " if lead else "") + f"The recording is {recording_cents_text(rec_cents)}: "
                        f"centOffset {rec_cents:+d} in the Rocksmith XML and the feedpak, so the tuner asks for "
                        f"the {'guitar' if lead else 'bass'} that much {'higher' if rec_cents > 0 else 'lower'} "
                        "(the tab itself is right).")
            midi_path = write_midi(notes, out / f"{stem}.mid", bpm=bpm,
                                   program=GM_PROGRAMS.get(stem, 0), track_name=stem.capitalize())
            res.midi[stem] = midi_path.name
            payload = {
                "version": 1, "stem": stem, "engine": engine, "bpm": bpm,
                "quantize": opts.quantize,
                "source": input_path.name,
                "phrase_bars": opts.phrase_bars,
                **({"keep_accents": True} if opts.keep_accents else {}),
                **({"only": opts.only} if opts.only else {}),
                **({"sustained": True} if opts.sustained or auto_sus else {}),
                **({"picked": True} if opts.picked and stem == "bass" else {}),
                **({"sustained_auto": True} if auto_sus and not opts.sustained else {}),
                **({"bpm_set": True} if opts.bpm else {}),
                **({"notes_from": Path(nf_file).name} if nf_file and not sec_file else {}),
                **({"sections_from": sections_info} if sections_info else {}),
                **({"notes_track": nf_track} if nf_track else {}),
                **({"five_string": opts.five_string} if opts.five_string != "auto" else {}),
                **({"parts": opts.parts} if opts.parts and opts.parts.strip().lower() != "auto" else {}),
                **{k: str(v) for k, v in (opts.meta or {}).items() if v and k in ("artist", "title", "album", "year")},
                "duration": round(float(mix_mono.shape[-1]) / sr, 3),
                **({"tuning_cents": rec_cents, "cents_min": opts.cents_min} if rec_cents is not None else {}),
                "beats": [round(float(b), 4) for b in beats],
                **({"downbeats": [round(float(b), 4) for b in downbeats]} if downbeats is not None
                   and len(downbeats) else {}),
                **({"beat_tracker": beat_src} if beat_src else {}),
                "notes": [{"t": n.start, "d": round(n.duration, 4), "m": n.pitch, "v": n.velocity}
                          for n in notes],
            }
            if tab_tuning is not None and notes:
                better, why = (_fretting().suggest_tuning([n.pitch for n in notes], tab_tuning)
                               if stem == "bass" and not auto_tuning else (None, ""))
                if auto_tuning:
                    preset, why = _fretting().choose_tuning([n.pitch for n in notes], five=auto_five)
                    tab_tuning = _fretting().parse_tuning(preset)
                    res.warnings.append(f"Tuning (auto{'5' if auto_five else ''}): {tab_tuning.label()}"
                                        + (f" — {why}." if why else "."))
                elif better:
                    res.warnings.append(f"{why[0].upper()}{why[1:]} Re-run with that tuning "
                                        f"(Bass tuning → 5-string · B E A D G, or --tuning 5); "
                                        f"for now they were moved up an octave.")
                sub(0.97, "tab", "Choosing strings and frets…")
                keep_strings = None
                if gp_strings and tuple(tab_tuning.strings) == gp_strings:
                    def keep_strings(src):          # the tab's own string for each of its notes
                        s_ = getattr(src, "string", None)
                        return {s_} if s_ is not None else None
                fw = _fretting().Weights(open_any=FEWER_OPEN_COST, shift=FEWER_OPEN_SHIFT) if opts.fewer_open \
                    else None
                fret = _fretting().assign_frets(notes, tab_tuning, max_fret=opts.max_fret,
                                                allowed=keep_strings, weights=fw)
                res.warnings.extend(fret.warnings)
                res.tuning = list(tab_tuning.strings)
                slap_counts = None
                slap_spec = opts.slap if stem == "bass" else None
                if slap_spec and slap_spec.strip().lower() == "auto":
                    sub(0.98, "tab", "Looking for slapped parts…")
                    sd = _sibling("slapdetect")
                    secs = sd.detect_sections(stems_audio[stem].mean(axis=0), sr, notes)
                    slap_spec = sd.format_sections(secs)
                    res.warnings.append(
                        "Slap sections guessed automatically (experimental): "
                        + (slap_spec or "none found") + ". Check them and re-run with the corrected list.")
                part_ranges = []
                if str(opts.parts or "").strip().lower() == "auto":
                    sub(0.98, "tab", "Finding the song parts in the audio…")
                    try:
                        segs = auto_parts(mix_mono, sr, _tab_payload(fret, tab_tuning, bpm, beats,
                                                                     mix_mono.shape[-1] / sr))
                        opts = replace(opts, parts=_sibling("structure").parts_spec(segs) or None)
                        payload["parts_auto"] = segs
                        if opts.parts:
                            payload["parts"] = opts.parts
                        res.warnings.append("Song parts guessed from the audio (same letter = same music; "
                                            "check the names): " + _sibling("structure").report(segs))
                    except Exception as e:  # noqa: BLE001
                        opts = replace(opts, parts=None)
                        res.warnings.append(f"Song parts not found: {e}")
                if opts.parts:
                    sub(0.98, "tab", "Finding the song parts…")
                    try:
                        part_ranges = _sibling("rsexport").find_parts(
                            _tab_payload(fret, tab_tuning, bpm, beats, mix_mono.shape[-1] / sr), opts.parts)
                    except Exception as e:  # noqa: BLE001
                        res.warnings.append(f"Song parts not found: {e}")
                slap_names = slap_part_names(slap_spec)
                if slap_names:
                    slap_spec = ", ".join(f"{a:.2f}-{b:.2f}" for n, a, b in part_ranges if n in slap_names)
                    if not slap_spec:
                        res.warnings.append(f"Slap: no occurrence of {', '.join(slap_names)} "
                                            "(give them in Song parts).")
                if slap_spec:
                    slap_counts = _fretting().apply_slap(fret, _fretting().parse_sections(slap_spec), weights=fw)
                payload["version"] = 2
                payload["tuning"] = {"strings": list(tab_tuning.strings), "label": tab_tuning.label(),
                                     "offsets": ([a - b for a, b in zip(tab_tuning.strings, GUITAR_STANDARD)]
                                                 if lead else tab_tuning.offsets())}
                if lead:
                    payload["arrangement"] = "Lead"
                payload["anchors"] = [{"t": round(a.time, 4), "f": a.fret, "w": a.width}
                                      for a in fret.anchors]
                payload["tab_stats"] = fret.stats()
                if slap_counts is not None:
                    payload["tab_stats"].update(slap_counts)
                    payload["slap_sections"] = slap_spec
                    if opts.slap.strip().lower() == "auto":
                        payload["slap_auto"] = True
                payload["notes"] = [
                    {"t": n.start, "d": round(n.end - n.start, 4), "m": n.pitch, "v": n.velocity,
                     "s": n.string, "f": n.fret, **({"m0": n.source_pitch} if n.source_pitch else {}),
                     **({"tech": n.tech} if n.tech else {}), **({"lg": 1} if n.legato else {})}
                    for n in fret.notes
                ]
                tab_path = out / f"{stem}.tab.txt"
                try:                # the XML's bars (numbered as in EOF / Guitar Pro), on the notes' clock
                    _rx = _sibling("rsexport")
                    _bm = [(t - opts.rs_shift + _rx.ADVANCE_S, m) for t, m in _rx.beat_map_for(payload, shift=opts.rs_shift)
                           if m > 0]
                    _tab = _fretting().to_ascii_tab(fret, bpm=bpm, bar_starts=[t for t, _m in _bm],
                                                    first_bar=_bm[0][1]) if len(_bm) > 1 else None
                except Exception as e:  # noqa: BLE001
                    log.debug("tab bars: %s", e)
                    _tab = None
                tab_path.write_text(_tab or _fretting().to_ascii_tab(fret, bpm=bpm), encoding="utf-8")
                res.tabs[stem] = tab_path.name
            if opts.review and stem == "bass" and tab_tuning is not None and payload["notes"]:
                sub(0.99, "review", "Checking the transcription against the stem…")
                try:
                    rv = _sibling("review")
                    bars = rv.bars_from_beat_map(_sibling("rsexport").beat_map_for(payload))
                    checked = rv.review(stems_audio[stem], sr, payload["notes"], bars,
                                        cents=payload.get("tuning_cents") or 0)
                    if opts.rs_shift:   # number the bars as the XML / EOF does (lead-in adds bars)
                        xd = [t for t, m in _sibling("rsexport").beat_map_for(payload, shift=opts.rs_shift)
                              if m > 0]
                        for b in checked:
                            b["bar"] = 1 + int(np.argmin(np.abs(np.array(xd) - (b["t"] + opts.rs_shift))))
                    payload["review"] = checked
                    rtext = rv.report(checked, opts.rs_shift)
                    try:            # the song's parts, to pick the examples for --sections-from
                        segs = payload.get("parts_auto")
                        if segs is None:
                            sub(0.995, "review", "Finding the song parts…")
                            segs = auto_parts(mix_mono, sr, payload)
                            payload["parts_auto"] = segs
                        rtext += _sibling("structure").review_text(segs, checked, opts.rs_shift)
                    except Exception as e:  # noqa: BLE001 — an extra
                        log.debug("song parts for the review: %s", e)
                    rpath = out / f"{stem}.review.txt"
                    rpath.write_text(rtext, encoding="utf-8")
                    res.review[stem] = rpath.name
                    nb = sum(b["level"] == "bad" for b in checked)
                    nc = sum(b["level"] == "check" for b in checked)
                    rel = any(b.get("relative") for b in checked)
                    res.warnings.append(f"Review: {nb} bar(s) likely wrong, {nc} worth a check "
                                        f"(of {len(checked)}) — see {rpath.name}."
                                        + (" The stem is hard to read (most bars look doubtful): these are "
                                           "the worst bars of this song." if rel else ""))
                except Exception as e:  # noqa: BLE001
                    res.warnings.append(f"Review not done: {e}")
            if opts.drums_check and stem == "bass" and payload["notes"]:
                drums_y, drums_sr = stems_audio.get("drums"), sr
                if drums_y is None and opts.skip_separation:        # a result folder: its drums stem, if kept
                    dpath = next((out / f"drums.{e}" for e in ("wav", "flac") if (out / f"drums.{e}").is_file()),
                                 None)
                    if dpath is not None:
                        drums_y, drums_sr = load_audio(dpath, 22050, channels=1)[0], 22050
                if drums_y is not None:
                    sub(0.995, "review", "Comparing the bass with the drums…")
                    try:
                        dc = _sibling("drumcheck")
                        kick, hits = dc.drum_onsets(drums_y, drums_sr)
                        adv = _sibling("rsexport").ADVANCE_S      # the notes as the XML places them
                        c = dc.check([n["t"] - adv for n in payload["notes"]], kick, hits, beats)
                        payload["drums_check"] = {k: v for k, v in c.items() if k != "away"} | \
                            {"away": len(c["away"])}
                        line, _warn = dc.verdict(c)
                        res.warnings.append(line)
                        if stem in res.review:
                            rp = out / res.review[stem]
                            rp.write_text(rp.read_text(encoding="utf-8") + dc.report(c, opts.rs_shift),
                                          encoding="utf-8")
                    except Exception as e:  # noqa: BLE001 — a check, never fail the job
                        res.warnings.append(f"Bass vs drums not compared: {e}")
            if opts.suggest and stem == "bass" and payload["notes"]:
                try:
                    sg = _sibling("suggest")
                    hints = ([weak_hint] if weak_hint else []) + sg.suggest(
                        stems_audio[stem], sr, pre_only or payload["notes"], bpm, payload.get("review"),
                        used={"sustained": opts.sustained or auto_sus, "only": opts.only,
                              "bpm": opts.bpm, "notes_from": opts.notes_from or opts.sections_from,
                              "model": None if opts.skip_separation else opts.model})
                    weak_hint = None
                    # a 5-string bass is already suggested by the tuning check
                    if hints:
                        _add_hints(res, hints, out, opts, input_path, payload)
                        if stem in res.review:
                            rp = out / res.review[stem]
                            rp.write_text(rp.read_text(encoding="utf-8") + sg.report(hints, res.rerun),
                                          encoding="utf-8")
                except Exception as e:  # noqa: BLE001 — hints are extras
                    res.warnings.append(f"Option hints not computed: {e}")
            if lead and opts.gp_export and tab_tuning is not None and payload["notes"] \
                    and "parts_auto" not in payload:
                sub(0.99, "tab", "Finding the song parts (Guitar Pro examples)…")
                try:            # the song's parts on the lead's bars: guitar.examples.gp5
                    payload["parts_auto"] = auto_parts(mix_mono, sr, payload)
                except Exception as e:  # noqa: BLE001 — an extra
                    log.debug("song parts for the lead: %s", e)
            notes_path = out / f"{stem}.notes.json"
            notes_path.write_text(json.dumps(payload), encoding="utf-8")
            res.notes[stem] = notes_path.name
            if opts.rs_xml and tab_tuning is not None and notes:
                try:
                    xml_path, xml_warns = _sibling("rsexport").write_xml(
                        notes_path, out / LEAD_XML if lead else None, shift=opts.rs_shift,
                        **({"arrangement": "Lead"} if lead else {}))
                    if (out / _sibling("rsexport").RHYTHM_XML).is_file():
                        res.rsxml["bass5_rhythm"] = _sibling("rsexport").RHYTHM_XML
                    if opts.rs_shift:
                        xml_warns.append(f"Rocksmith XML moved {opts.rs_shift:+.3f} s (EOF lead-in; "
                                         "lead_silence / --shift).")
                    res.rsxml[stem] = xml_path.name
                    res.warnings.extend(xml_warns)
                except Exception as e:  # noqa: BLE001 — never fail the job over the extra file
                    res.warnings.append(f"Rocksmith XML not written: {e}")
            if opts.gp_export and tab_tuning is not None and notes and (stem == "bass" or lead):
                files, gwarns = write_gp_files(out, payload, opts.rs_shift, opts.meta)
                res.gp.update({(f"lead_{k}" if lead else k): v for k, v in files.items()})
                res.warnings.extend(gwarns)
            if not notes:
                res.warnings.append(f"No notes detected in the {stem} stem.")

    if opts.lyrics:
        voc = stems_audio.get("vocals")
        if voc is None and opts.skip_separation:
            voc = next(iter(stems_audio.values()), None)
        if voc is None:
            res.warnings.append(f"Lyrics not lined up: model '{opts.model}' has no vocals stem.")
        else:
            report(0.97, "lyrics", "Lining up the lyrics with the vocals…")
            try:
                info = _sibling("lyrics").process(
                    voc, sr, opts.lyrics, out, meta={**opts.meta, "audio": input_path.name},
                    shift=opts.rs_shift, lang=opts.language, aligner=opts.lyrics_aligner,
                    device=res.device if res.device in ("cuda", "mps") else "cpu",
                    log=lambda m: report(0.97, "lyrics", m), keep_accents=opts.keep_accents)
                res.lyrics = info
                if info.get("aligner") == "simple":
                    res.warnings.append("Lyrics lined up without the MMS model (simple aligner): line "
                                        "starts are usually right, words inside lines rough — check "
                                        "them in UltraStar Creator.")
            except Exception as e:  # noqa: BLE001 — never fail the job over the lyrics
                res.warnings.append(f"Lyrics not lined up: {e}")

    if weak_hint:                      # no notes to look at: the stem check alone
        _add_hints(res, [weak_hint], out, opts, input_path)

    report(0.996, "rhythm", "Rhythm guitar…")
    rpath, rlines, rtab = rhythm_step(out, opts.rhythm_notes_from, opts.rhythm_track, opts.rhythm, opts.chords,
                                      opts.strum, opts.rs_shift, opts.meta, opts.rhythm_shapes)
    res.warnings.extend(rlines)
    if rpath is not None:
        res.rsxml["rhythm"] = rpath.name
        bpath, blines = bonus_step(out, opts.rhythm_bonus_from, opts.rhythm_bonus_track, opts.rs_shift, opts.meta)
        res.warnings.extend(blines)
        if bpath is not None:
            res.rsxml["rhythm_bonus"] = bpath.name

    if opts.gp_export and (out / "bass.gp5").is_file():   # all the parts + the lyrics in one Guitar Pro file
        report(0.9975, "tab", "Guitar Pro with all the parts and the lyrics…")
        res.warnings.extend(_sibling("gptracks").write_all(out, opts.rs_shift, rhythm_from=rtab))

    if opts.dlc_project and (res.rsxml or res.lyrics):
        report(0.998, "project", "Writing the DLC Builder project…")
        mix = np.sum(list(stems_audio.values()), axis=0) if not opts.skip_separation and stems_audio else None
        try:
            # with --skip-separation the input is a stem, not the song: use an earlier
            # song*.ogg or the folder's stems (bass + backing) instead
            res.project, warns = write_dlc_project(out, opts.charter, opts.meta, opts.rs_shift, mix=mix, sr=sr,
                                                   tone=opts.tone, rhythm_tone=opts.rhythm_tone,
                                                   source=None if opts.skip_separation else input_path)
            res.warnings.extend(warns)
        except Exception as e:  # noqa: BLE001 — never fail the job over the extra file
            res.warnings.append(f"DLC Builder project not written: {e}")

    if opts.feedpak and res.rsxml:
        report(0.999, "project", "Writing the FeedBack package…")
        try:
            mix = (np.sum(list(stems_audio.values()), axis=0)
                   if not opts.skip_separation and stems_audio and not res.project else None)
            res.feedpak, warns = write_feedpak(out, opts.meta, opts.rs_shift, opts.charter, res.model,
                                               opts.feedpak_dir, mix=mix, sr=sr,
                                               source=None if opts.skip_separation else input_path,
                                               log=lambda m: report(0.999, "project", m))
            res.warnings.extend(warns)
        except Exception as e:  # noqa: BLE001
            res.warnings.append(f"FeedBack package not written: {e}")

    try:                                    # the worst signs, first in the list and in _PROBLEMS.txt
        bpl = {}
        if (out / "bass.notes.json").is_file() and "bass" in opts.midi_stems:
            bpl = json.loads((out / "bass.notes.json").read_text(encoding="utf-8"))
        res.problems = find_problems(quality=low, bass_gap=bass_gap if "bass" in opts.midi_stems else None,
                                     review=bpl.get("review"), tab_stats=bpl.get("tab_stats"),
                                     notes=len(bpl.get("notes") or []))
        res.warnings = [f"PROBLEM: {x}" for x in res.problems] + res.warnings
        write_problems(out, res.problems, input_path.name)
    except Exception as e:  # noqa: BLE001 — a check
        log.debug("problems: %s", e)
    res.elapsed = round(time.monotonic() - t0, 2)
    (out / "stems2midi.json").write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
    report(1.0, "done", "Done")
    try:                                    # the plugin finds this folder again for marks made in FeedBack
        _sibling("marks").register_folder(out, name_meta(input_path.name, out) | {
            k: v for k, v in (opts.meta or {}).items() if v})
    except Exception:  # noqa: BLE001
        pass
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def _csv(v: str) -> tuple:
    return tuple(s.strip().lower() for s in v.split(",") if s.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stems2midi",
        description="Split a song into stems (Demucs) and transcribe the bass stem to MIDI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  stems2midi song.mp3\n"
            "  stems2midi song.mp3 --stems all --quantize 16\n"
            "  stems2midi song.mp3 --model htdemucs_ft --stems bass --midi bass\n"
            "  stems2midi bass_only.wav --skip-separation --bpm 98\n"
            "  stems2midi \"Band - Song.mp3\" --slap \"0:21-0:42, 1:26-1:38\"\n"
            "  stems2midi \"Band - Song.mp3\" --parts \"verse=0:21-0:42, chorus=0:42-1:05\" --slap verse,chorus\n"
            "  stems2midi \"Band - Song.mp3\" --parts auto      (find the parts; check the guessed names)\n"
            "  stems2midi \"Band - Song_stems\" --align-to \"EOF project\\guitar.ogg\"   (redo only the XML)\n"
            "  stems2midi \"Band - Song.mp3\" --lyrics letra.txt   (+ UltraStar .txt and vocals XML)\n"
            "  stems2midi \"Band - Song_stems\" --notes-from anthemscore.musicxml   (notes from AnthemScore)\n"
            "  stems2midi \"Band - Song_stems\" --lyrics letra.txt (lyrics only, on an earlier result)\n"
            "  stems2midi --check\n"
            "\n"
            "Every run with a tab also writes bass_RS2.xml (Rocksmith 2014). In EOF: select the\n"
            "PART REAL_BASS track first, then File > Import > Rocksmith; the notes land in\n"
            "difficulty 0 (first tab), not Expert. Sections / slap-pop in bulk: chart_tools.py --help.\n"
            "Defaults (e.g. lead_silence = 5): stems2midi.ini — see README.md (\"Defaults\").\n"
            "More: README.md (\"Workflow with EOF\")."
        ),
    )
    p.add_argument("input", nargs="?", help="audio file (mp3, wav, flac, ogg, m4a…), or a result folder "
                                            "to (re)write only its Rocksmith XML")
    p.add_argument("-o", "--out", help="output folder (default: <input>_stems next to the file)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="Demucs model: " + ", ".join(sorted(MODELS)) + " (default: %(default)s)")
    p.add_argument("--repo", help="local folder with Demucs model files (offline use)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--stems", default=",".join(DEFAULT_STEMS), type=_csv,
                   help="stems to save, comma list or 'all' (default: " + ",".join(DEFAULT_STEMS) + ")")
    p.add_argument("--no-backing", dest="backing", action="store_false",
                   help="don't write the backing track (mix without bass)")
    p.add_argument("--backing-remove", default="bass", type=_csv,
                   help="stems removed from the backing track (default: bass)")
    p.add_argument("--midi", default="bass", type=_csv,
                   help="stems to transcribe to MIDI (default: bass; 'none' to skip)")
    p.add_argument("--engine", default="auto", choices=["auto", "pyin", "basic-pitch"],
                   help="transcription engine (auto: pyin for bass/vocals, basic-pitch otherwise)")
    p.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8, 16, 32],
                   help="snap notes to a beat grid (16 = sixteenths; default off)")
    p.add_argument("--bpm", type=float, help="force the MIDI tempo instead of detecting it")
    p.add_argument("--tuning", default="auto",
                   help="bass tuning for the string/fret tab: auto, auto5, 4, 5, 5c, drop-d, eb, d-standard, "
                        "drop-c, note names 'D1 A1 D2 G2', MIDI '26,33,38,43' or offsets "
                        "'-2,0,0,0'; 'none' = no tab. auto (default) = a 4-string tuning from the lowest "
                        "note played often: E standard, E♭ standard (D#1) or Drop D (D1); lower notes are "
                        "taken as the sub-octave and moved up. auto5 = the same, but a 5-string B E A D G "
                        "when the song often goes below D1")
    p.add_argument("--max-fret", type=int, default=24, help="highest fret on the neck (default 24)")
    p.add_argument("--slap", help="slapped parts of the song: 'all', ranges like '0:32-1:05, 2:10-2:40', part "
                                  "names from --parts ('verse,chorus' = every verse and chorus), "
                                  "or 'auto' (experimental guess — check it); attacked notes there become "
                                  "slap (low strings) / pop (two highest strings)")
    p.add_argument("--artist", default="", help="artist for the Rocksmith XML (default: from 'Artist - Title.mp3')")
    p.add_argument("--title", default="", help="song title for the Rocksmith XML (default: from the file name)")
    p.add_argument("--album", default="", help="album for the Rocksmith XML")
    p.add_argument("--year", default="", help="year for the Rocksmith XML")
    p.add_argument("--shift", type=float, default=0.0,
                   help="Rocksmith XML: move everything this many seconds later (EOF lead-in silence; "
                        "default: lead_silence in stems2midi.ini, else 0)")
    p.add_argument("--parts", help="song parts, first occurrence of each: 'intro=0:00-0:21, verse=0:21-0:42, "
                                   "chorus=0:42-1:05' (Rocksmith section names; times in this audio file), "
                                   "or 'auto' (found in the audio, names guessed — check them). "
                                   "Repeats are found by their notes; the XML gets the sections. "
                                   "--slap then also takes part names: --slap verse,chorus")
    p.add_argument("--notes-from", metavar="FILE",
                   help="take the bass notes from another transcriber (AnthemScore, Guitar Pro, MuseScore…): "
                        "MusicXML (.musicxml/.xml/.mxl), MIDI or Guitar Pro (.gp3/.gp4/.gp5/.gpx/.gp — the "
                        "bass track as performed, with its strings/frets, tuning and slap/pop/legato). They are "
                        "lined up with the bass stem (tempo, half/double time and drift included) and go through "
                        "the rest of the tool (tab, slap, parts, XML)")
    p.add_argument("--use", dest="notes_use", default="all", metavar="WHERE",
                   help="with --notes-from: 'all' (default) — every note from the file; 'marks' — only in the "
                        "bars marked while playing in FeedBack (bass.marks.json, exported from the plugin); "
                        "'doubtful' — "
                        "the built-in transcription, with the bars the review flags taken from the file; "
                        "or bars / times: '12-30, 45-60' (bar numbers as in EOF) or '1:02-1:30'")
    p.add_argument("--only", metavar="WHERE",
                   help="the bass guitar plays only in these times / bars ('2:50-5:15', '40-90'); notes "
                        "elsewhere are dropped — for songs where orchestra, piano or synth bass fill the "
                        "bass stem before the bass comes in")
    p.add_argument("--sections-from", metavar="FILE.gp5",
                   help="Guitar Pro tab with ONE example of each part, each starting at a marker named like "
                        "the part (intro, verse, chorus…): every example is found in the song by the bass stem "
                        "and its notes (strings, frets, slap, hammer-ons) are used there; the markers become the "
                        "Rocksmith sections. Elsewhere the built-in transcription stays")
    p.add_argument("--track", dest="notes_track", metavar="N|NAME",
                   help="Guitar Pro file given to --notes-from: the track to use (number from 1, or part of its "
                        "name; default: the bass track)")
    p.add_argument("--no-suggest", action="store_true",
                   help="don't look for options worth a re-run (--sustained, --only, --bpm, --notes-from)")
    p.add_argument("--picked", dest="picked", action="store_const", const="yes", default=None,
                   help="the bass is played with a pick: Rocksmith's arrangement shows it (bassPick, DLC "
                        "Builder 'Bass picked'); kept for re-runs on the folder (ini: picked = yes)")
    p.add_argument("--fingered", dest="picked", action="store_const", const="no",
                   help="played with the fingers (the default): undoes an earlier --picked")
    p.add_argument("--sustained", action="store_true",
                   help="ballads / long held notes (over strings, pads): a repeated note counts only when "
                        "it is clearly plucked again — no more one long note cut into many")
    p.add_argument("--phrase-bars", type=int, default=None,
                   help="Rocksmith XML: a phrase (what Riff Repeater loops) every N bars inside each "
                        "section/part (default 4; 0 = one phrase per section). Same notes → same phrase name")
    p.add_argument("--align-to", metavar="AUDIO",
                   help="Rocksmith XML: the audio the chart will use (e.g. EOF's guitar.ogg); the shift "
                        "is measured automatically")
    p.add_argument("--lyrics", metavar="TEXT_FILE",
                   help="lyrics (one sung line per line, repeats written out): lined up with the vocals "
                        "stem → vocals.ultrastar.txt (UltraStar Creator / EOF) + vocals_RS2.xml (Rocksmith)")
    p.add_argument("--language", default=None, help="lyrics language: pt, en, es… (default: guessed)")
    p.add_argument("--lyrics-aligner", default="auto", choices=["auto", "mms", "simple"],
                   help="mms = speech model (~1.2 GB download, once), simple = vocal attacks only; "
                        "auto (default) = mms when it can be loaded")
    p.add_argument("--rs-5string", default=None, choices=["auto", "bass", "rhythm"],
                   help="5-string tab in the Rocksmith XML: always a 4-string bass arrangement (B E A D, "
                        "+7 ×4 / −1200 cents); 'rhythm' also writes bass5_rhythm_RS2.xml — a Rhythm "
                        "arrangement an octave down (A220) a 5-string bass plays string for string; "
                        "'auto' (default) does that when the top string has many notes; 'bass' never")
    p.add_argument("--keep-accents", action="store_true",
                   help="keep accented letters in the lyrics files and the XML's title/artist/album "
                        "(default: ã → a, ç → c — what EOF, Rocksmith and DLC Builder take)")
    p.add_argument("--lead", action="store_true",
                   help="also a Lead arrangement (lead_RS2.xml) from the guitar stem, one note at a time — for "
                        "solo lines, not chords (models with a guitar stem: htdemucs_6s, roformer)")
    p.add_argument("--lead-notes-from", metavar="FILE",
                   help="the lead guitar's notes from a Guitar Pro tab (or MIDI / MusicXML) of the whole song, "
                        "lined up with the guitar stem like --notes-from (implies --lead); on a result folder "
                        "only the guitar stem is transcribed again")
    p.add_argument("--lead-sections-from", metavar="FILE.gp5",
                   help="Guitar Pro tab with ONE example of each part of the lead guitar, each at a marker "
                        "(intro, verse, solo…) — found in the song by the guitar stem, like --sections-from "
                        "(implies --lead). guitar.examples.gp5 from an earlier run is a starting point")
    p.add_argument("--lead-track", metavar="N|NAME",
                   help="Guitar Pro track for --lead-notes-from / --lead-sections-from (number from 1, or part "
                        "of its name; default: a track named lead/solo, else the first guitar track)")
    p.add_argument("--no-chord-roots", dest="chord_roots", action="store_false",
                   help="keep the bass notes on a chord's fifth where chords.txt's chord has no root "
                        "(by default they are moved to the root: the stem's harmonic heard instead of the low note)")
    p.add_argument("--rhythm-notes-from", metavar="FILE.gp5",
                   help="a Rhythm arrangement (rhythm_RS2.xml: chords with their names, strum direction, muted "
                        "strums) from the rhythm guitar track of a Guitar Pro tab, lined up with the guitar stem; "
                        "works on a result folder too")
    p.add_argument("--rhythm-track", metavar="N|NAME",
                   help="Guitar Pro track for --rhythm-notes-from (number from 1, or part of its name; default: "
                        "a track named rhythm / acoustic / chords, else the guitar track that is mostly chords)")
    p.add_argument("--rhythm-shapes", choices=("both", "up3", "full", "top3"), default="both",
                   help="Rhythm arrangement shapes: both = rhythm_RS2.xml with the tab's shapes (as most charters "
                        "chart acoustic strumming) + rhythm2_RS2.xml, an alternate where up strums and muted "
                        "strums are on the top 3 strings (as Dell's alternate rhythm) — default; up3 / top3 / "
                        "full = one arrangement (ini: rhythm_shapes)")
    p.add_argument("--rhythm", action="store_true",
                   help="also a Rhythm arrangement (rhythm_RS2.xml) drafted from the guitar stem: its chords (per "
                        "beat, following the bass) and a strumming pattern → guitar_rhythm.gp5 + song_tracks.gp5 "
                        "(fix them in Guitar Pro, then --rhythm-notes-from). Works on a result folder too")
    p.add_argument("--chords", default="auto", metavar="LIST|FILE",
                   help="--rhythm: the song's chords — \"G Cadd9 A C D\" or a chord sheet (cifra.txt; only its "
                        "chord lines count); default auto: the major / minor chords heard in the guitar stem")
    p.add_argument("--strum", default="auto", metavar="PATTERN",
                   help="--rhythm: one bar of strumming, 16 slots D/U/x/P/. (8 = 1/8 grid) or words "
                        "\"baixo cima cima baixo cima cima baixo passagem\"; default auto (from the stem)")
    p.add_argument("--rhythm-tone", metavar="acoustic|NAME|PROJECT.rs2dlc:KEY",
                   help="base tone of the Rhythm arrangement in the DLC Builder project: acoustic (this tool's "
                        "acoustic-guitar tone), a tone of DLC Builder's tone collection, or one of another "
                        "project, e.g. \"…\\Bitch.rs2dlc:AC\" (ini: rhythm_tone)")
    p.add_argument("--gp-examples-bonus", metavar="EXAMPLES.gp5",
                   help="on a result folder: another examples file (same parts) → song_tracks.full.bonus.gp5; its "
                        "rhythm guitar becomes a Bonus Rhythm arrangement (rhythm_bonus_RS2.xml) — e.g. a harder "
                        "version while the main Rhythm stays simple")
    p.add_argument("--rhythm-bonus-from", metavar="FILE.gp5",
                   help="a Guitar Pro tab of the whole song whose rhythm guitar becomes the Bonus Rhythm")
    p.add_argument("--rhythm-bonus-track", default=None, help="its track (number or name)")
    p.add_argument("--gp-examples", metavar="EXAMPLES.gp5",
                   help="on a result folder: the whole song from ONE example of each part (song_tracks.examples."
                        "gp5, all tracks, a marker at each part) → song_tracks.full.gp5, then taken in like --gp")
    p.add_argument("--gp", metavar="FILE.gp5",
                   help="ONE Guitar Pro tab for everything it has: the bass track (= --notes-from), the lead "
                        "guitar (= --lead-notes-from) and the rhythm guitar (= --rhythm-notes-from); tracks by "
                        "name or content, or --track / --lead-track / --rhythm-track")
    p.add_argument("--cents-min", type=float, default=TUNING_MIN_CENTS, metavar="CENTS",
                   help="write the recording's distance from A440 as the arrangement's centOffset from this many "
                        "cents (default 15: A444 / A436 and beyond; 0 = always, 51 = never; ini: cents_min)")
    p.add_argument("--fewer-open-strings", dest="fewer_open", action="store_true",
                   help="fretting: fretted notes rather than open strings, as most charters do (A on the "
                        "E string's 5th fret, not the open A; ini: fewer_open = yes)")
    p.add_argument("--no-auto-sustained", dest="auto_sustained", action="store_false",
                   help="don't switch to --sustained by itself when most notes are one held note cut in pieces")
    p.add_argument("--recheck", action="store_true",
                   help="on a result folder: run this version's checks again (A440 offset, review, bass vs "
                        "drums) and rewrite the XML / feedpak, keeping the notes")
    p.add_argument("--skip-done", action="store_true",
                   help="skip an audio file whose result folder is already complete (batch runs)")
    p.add_argument("--no-pause", action="store_true",
                   help="for stems2midi.bat: don't wait for a key at the end (batch files); ignored here")
    p.add_argument("--retranscribe", action="store_true",
                   help="on a result folder: transcribe bass.wav again with this version (no new separation), "
                        "keeping the earlier run's beats, parts and slap sections")
    p.add_argument("--no-drums-check", dest="drums_check", action="store_false",
                   help="don't compare the bass attacks with the drums stem (bass.review.txt)")
    p.add_argument("--charter", default="",
                   help="your charter name for the DLC Builder project (author, DLC key), e.g. ALSRC "
                        "(stems2midi.ini: charter = ALSRC)")
    p.add_argument("--no-gp", dest="gp_export", action="store_false",
                   help="don't write bass.gp5 / bass.examples.gp5 (the transcription for Guitar Pro)")
    p.add_argument("--tone", default="",
                   help="base tone of the DLC Builder project, from DLC Builder's tone collection (User tab "
                        "first): its name or as listed there, e.g. \"bass_base\" or \"Phil Collins - Do you "
                        "Remember - Queen 2\" (stems2midi.ini: tone = …)")
    p.add_argument("--list-tones", nargs="?", const="", metavar="FILTER",
                   help="list the tones of DLC Builder's tone collection (words to filter by) and exit")
    p.add_argument("--no-dlc-project", dest="dlc_project", action="store_false",
                   help="don't write the DLC Builder project (Artist_Title.rs2dlc) and song.ogg")
    p.add_argument("--beats", default="auto", choices=("auto", "beat_this", "librosa"),
                   help="beat tracker: auto (Beat This! when installed — tempo level and the bar's first "
                        "beat, much better on fast songs — else librosa), beat_this, librosa")
    p.add_argument("--no-feedpak", dest="feedpak", action="store_false",
                   help="don't write the FeedBack package (Artist - Title.feedpak: arrangements, stems, "
                        "beats, lyrics, cover)")
    p.add_argument("--feedpak-dir", default="",
                   help="also copy the .feedpak to this folder, e.g. FeedBack's songs folder "
                        "(stems2midi.ini: feedpak_dir = …)")
    p.add_argument("--fetch-meta", action="store_true",
                   help="look up the album art (iTunes / Cover Art Archive → cover.jpg) and the lyrics "
                        "(LRCLIB → lyrics.txt, lined up when --lyrics isn't given); also fills album/year")
    p.add_argument("--no-review", dest="review", action="store_false",
                   help="don't check the transcription against the stem (bass.review.txt)")
    p.add_argument("--no-rs-xml", dest="rs_xml", action="store_false",
                   help="don't write bass_RS2.xml (Rocksmith 2014 bass arrangement)")
    p.add_argument("--fmin", help="lowest note to detect, e.g. B0, E1 (default per stem)")
    p.add_argument("--fmax", help="highest note to detect, e.g. G4")
    p.add_argument("--min-note-ms", type=float, default=60.0)
    p.add_argument("--shifts", type=int, default=1,
                   help="Demucs random shifts (better quality, N× slower; default 1)")
    p.add_argument("--format", dest="audio_format", default="wav", choices=["wav", "flac"])
    p.add_argument("--skip-separation", action="store_true",
                   help="input is already an isolated stem: only transcribe it")
    p.add_argument("--json-progress", action="store_true",
                   help="emit one JSON object per line on stdout (used by the FeedBack plugin)")
    p.add_argument("--check", action="store_true", help="print the dependency/GPU report and exit")
    p.add_argument("--version", action="version", version=f"stems2midi {__version__}")
    return p



def _cli_argv(argv):
    """Command-line arguments; paths with spaces / a trailing backslash from
    the installer's .bat files are rebuilt by s2m_config.cli_argv."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "plugin_stems2midi_config", Path(__file__).resolve().with_name("s2m_config.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.cli_argv(argv)
    except Exception:  # noqa: BLE001
        return argv

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        parser.set_defaults(**_sibling("s2m_config").cli_defaults())   # stems2midi.ini
    except Exception as e:  # noqa: BLE001 — a broken ini must not stop the tool
        log.warning("stems2midi.ini ignored: %s", e)
    args = parser.parse_args(_cli_argv(argv))
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)

    def emit(obj: dict):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    if args.list_tones is not None:
        dp = _sibling("dlcproject")
        hits = dp.list_tones(args.list_tones)
        if not hits:
            print("No tones found in " + ", ".join(str(d) for d in dp.tone_dbs()))
        for h in hits:
            print(f"  [{h['db']}] {h['label']}")
        return 0

    if args.check:
        info = check_environment()
        if args.json_progress:
            emit({"event": "check", **info})
        else:
            for k, v in info.items():
                print(f"{k:>15}: {v}")
        return 0

    if not args.input:
        build_parser().error("input file is required")
    if args.skip_done and Path(args.input).is_file() and not args.input.endswith(".json"):
        done = Path(args.out) if args.out else default_out_dir(args.input)
        if (done / "stems2midi.json").is_file():     # written only when a run finishes
            print(f"Already done, skipped: {done}  (run without --skip-done to do it again)")
            if args.json_progress:
                emit({"event": "skipped", "out_dir": str(done)})
            return 0

    meta = {"artist": args.artist, "title": args.title, "album": args.album, "year": args.year}
    lyrics_text = None
    if args.lyrics:
        try:
            lyrics_text = Path(args.lyrics).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            lyrics_text = Path(args.lyrics).read_text(encoding="cp1252")
        except OSError as e:
            build_parser().error(f"--lyrics: {e}")
        if not lyrics_text.strip():
            build_parser().error("--lyrics: the file is empty")
    src = Path(args.input)
    use = str(args.notes_use or "all").strip()
    if use.lower() not in ("all", "doubtful", "marks") and not re.fullmatch(r"[\d:.,\s-]+", use):
        build_parser().error("--use: all, doubtful, marks, bar numbers '12-30, 45' or times '1:02-1:30'")
    if args.only and not re.fullmatch(r"[\d:.,\s-]+", args.only):
        build_parser().error("--only: times '2:50-5:15' or bar numbers '40-90'")
    reuse_beats = None
    reuse_downs = None
    if args.gp_examples:               # the song from one example of each part (song_tracks.examples.gp5)
        if not src.is_dir():
            build_parser().error("--gp-examples: run it on the song's result folder (<song>_stems)")
        if not Path(args.gp_examples).is_file():
            build_parser().error(f"--gp-examples: no file {args.gp_examples}")
        try:
            full, note = _sibling("gptracks").expand(src, args.gp_examples)
        except ValueError as e:
            build_parser().error(f"--gp-examples: {e}")
        print(f"{full.name}: {note} — taken in like --gp")
        args.gp = str(full)
    if args.gp_examples_bonus:         # a second examples file: the Bonus Rhythm
        if not src.is_dir():
            build_parser().error("--gp-examples-bonus: run it on the song's result folder (<song>_stems)")
        if not Path(args.gp_examples_bonus).is_file():
            build_parser().error(f"--gp-examples-bonus: no file {args.gp_examples_bonus}")
        try:
            bfull, note = _sibling("gptracks").expand(src, args.gp_examples_bonus, "song_tracks.full.bonus.gp5")
            brh, _bld = _sibling("rhythmimport").split_guitars(str(bfull), args.rhythm_bonus_track, None)
        except ValueError as e:
            build_parser().error(f"--gp-examples-bonus: {e}")
        if brh is None:
            build_parser().error(f"--gp-examples-bonus: no rhythm guitar track in {args.gp_examples_bonus}")
        print(f"{bfull.name}: {note} — its rhythm guitar (track {brh['index'] + 1}) → Bonus Rhythm")
        args.rhythm_bonus_from, args.rhythm_bonus_track = str(bfull), str(brh["index"] + 1)
    if args.gp:                        # one tab for bass, lead and rhythm
        if not Path(args.gp).is_file():
            build_parser().error(f"--gp: no file {args.gp}")
        ni_mod = _sibling("notesimport")
        if Path(args.gp).suffix.lower() not in ni_mod.GP_EXTS:
            build_parser().error("--gp: a Guitar Pro file (.gp3/.gp4/.gp5/.gpx/.gp)")
        try:
            gtracks = ni_mod.gp_tracks(args.gp)
            rh, ld = _sibling("rhythmimport").split_guitars(args.gp, args.rhythm_track, args.lead_track)
        except ValueError as e:
            build_parser().error(f"--gp: {e}")
        said = []
        if any(t["is_bass"] and t["notes"] for t in gtracks) and not (args.notes_from or args.sections_from):
            args.notes_from = args.gp
            try:
                bt = ni_mod.pick_track(gtracks, args.notes_track)
                said.append(f"bass = track {bt['index'] + 1} {bt['name']!r}")
            except ValueError:
                pass
        if rh is not None and not args.rhythm_notes_from:
            args.rhythm_notes_from, args.rhythm_track = args.gp, str(rh["index"] + 1)
            said.append(f"rhythm = track {rh['index'] + 1} {rh['name']!r}")
        if ld is not None and not (args.lead_notes_from or args.lead_sections_from):
            if src.is_dir() and args.notes_from:
                print(f"--gp: lead guitar (track {ld['index'] + 1} {ld['name']!r}) not done on a result folder "
                      f"together with the bass — run again with --lead-notes-from \"{args.gp}\" "
                      f"--lead-track {ld['index'] + 1}")
            else:
                args.lead_notes_from, args.lead_track = args.gp, str(ld["index"] + 1)
                said.append(f"lead = track {ld['index'] + 1} {ld['name']!r}")
        print(f"{Path(args.gp).name}: " + ("; ".join(said) if said else "no bass, lead or rhythm track found")
              + " (tracks: " + ", ".join(f"{t['index'] + 1} {t['name']}" for t in gtracks) + ")")
    if args.rhythm_notes_from:
        if not Path(args.rhythm_notes_from).is_file():
            build_parser().error(f"--rhythm-notes-from: no file {args.rhythm_notes_from}")
        if Path(args.rhythm_notes_from).suffix.lower() not in _sibling("notesimport").GP_EXTS:
            build_parser().error("--rhythm-notes-from: a Guitar Pro file (.gp3/.gp4/.gp5/.gpx/.gp)")
    if args.sections_from:
        if args.notes_from:
            build_parser().error("--sections-from and --notes-from: use one of them")
        if not Path(args.sections_from).is_file():
            build_parser().error(f"--sections-from: no file {args.sections_from}")
        if Path(args.sections_from).suffix.lower() not in _sibling("notesimport").GP_EXTS:
            build_parser().error("--sections-from: a Guitar Pro file (.gp3/.gp4/.gp5/.gpx/.gp)")
    for opt, val in (("--lead-sections-from", args.lead_sections_from), ("--lead-notes-from", args.lead_notes_from)):
        if not val:
            continue
        if args.lead_sections_from and args.lead_notes_from:
            build_parser().error("--lead-sections-from and --lead-notes-from: use one of them")
        if not Path(val).is_file():
            build_parser().error(f"{opt}: no file {val}")
        ni_mod = _sibling("notesimport")
        if Path(val).suffix.lower() not in (ni_mod.GP_EXTS if opt == "--lead-sections-from" else ni_mod.EXTS):
            build_parser().error(f"{opt}: " + ("a Guitar Pro file (.gp3/.gp4/.gp5/.gpx/.gp)"
                                               if opt == "--lead-sections-from" else
                                               "use Guitar Pro (.gp3/.gp4/.gp5/.gpx/.gp), MIDI or MusicXML"))
        args.lead = True
    lead_file = args.lead_sections_from or args.lead_notes_from
    if lead_file and src.is_dir():
        # a result folder + the lead guitar's tab: transcribe its guitar stem again
        # (no new separation), on the beats and parts the bass got
        if args.notes_from or args.sections_from:
            build_parser().error("on a result folder, give the bass file and the lead file in two runs")
        stem = next((src / f"guitar.{e}" for e in ("wav", "flac") if (src / f"guitar.{e}").is_file()), None)
        if stem is None:
            build_parser().error(f"{'--lead-sections-from' if args.lead_sections_from else '--lead-notes-from'}: "
                                 f"no guitar.wav / guitar.flac in {src} (run the song with --lead first)")
        old = {}
        for nj_name in ("bass.notes.json", "guitar.notes.json"):
            try:
                old = json.loads((src / nj_name).read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                continue
        guess = name_meta(old.get("source") or src.name.removesuffix("_stems"), src)
        for k in ("artist", "title", "album", "year"):
            if not meta.get(k):
                meta[k] = str(old.get(k) or guess.get(k) or "")
        if not args.parts and old.get("parts"):
            args.parts = str(old["parts"])
            print(f"Song parts from the earlier result: {args.parts}")
        if not args.bpm and old.get("bpm_set") and old.get("bpm"):
            args.bpm = float(old["bpm"])
            print(f"Tempo as in the earlier result: {args.bpm:g} BPM")
        if not args.bpm and len(old.get("beats") or []) > 1:
            reuse_beats = list(old["beats"])
            reuse_downs = list(old.get("downbeats") or []) or None
            print(f"Beats from the earlier result ({len(reuse_beats)}; --bpm to set the tempo instead)")
        args.out = args.out or str(src)
        args.skip_separation = True
        args.input = str(stem)
        src = stem
    if args.notes_from:
        if not Path(args.notes_from).is_file():
            build_parser().error(f"--notes-from: no file {args.notes_from}")
        if Path(args.notes_from).suffix.lower() not in _sibling("notesimport").EXTS:
            build_parser().error("--notes-from: use MusicXML (.musicxml/.xml/.mxl), MIDI (.mid) "
                                 "or Guitar Pro (.gp3/.gp4/.gp5/.gpx/.gp)")
    # a result folder + an option that changes the notes: transcribe its bass stem again
    # (no new separation), keeping what the earlier run found (beats, slap, parts…)
    retranscribe = [o for o, v in (("--retranscribe", args.retranscribe),
                                   ("--notes-from", args.notes_from), ("--sections-from", args.sections_from),
                                   ("--sustained", _truthy(args.sustained)),
                                   ("--bpm", args.bpm)) if v]
    if retranscribe and src.is_dir():
        stem = next((src / f"bass.{e}" for e in ("wav", "flac") if (src / f"bass.{e}").is_file()), None)
        if stem is None:
            build_parser().error(f"{retranscribe[0]}: no bass.wav / bass.flac in {src}")
        try:
            old = json.loads((src / "bass.notes.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        guess = name_meta(old.get("source") or src.name.removesuffix("_stems"), src)
        for k in ("artist", "title", "album", "year"):
            if not meta.get(k):
                meta[k] = str(old.get(k) or guess.get(k) or "")
        # keep what the earlier run was given (slap sections, song parts)
        if not args.slap and old.get("slap_sections"):
            args.slap = str(old["slap_sections"])
            print(f"Slap sections from the earlier result: {args.slap}")
        if not args.parts and old.get("parts") and not args.sections_from:
            args.parts = str(old["parts"])
            print(f"Song parts from the earlier result: {args.parts}")
        if not args.only and old.get("only"):
            args.only = str(old["only"])
            print(f"Bass only in (from the earlier result): {args.only}")
        if not _truthy(args.sustained) and old.get("sustained") and not old.get("sustained_auto"):
            args.sustained = True
        if args.picked is None and old.get("picked"):
            args.picked = "yes"
            print("Long held notes (--sustained) as in the earlier result")
        if not args.bpm and old.get("bpm_set") and old.get("bpm"):
            args.bpm = float(old["bpm"])
            print(f"Tempo as in the earlier result: {args.bpm:g} BPM")
        if not args.bpm and len(old.get("beats") or []) > 1:
            reuse_beats = list(old["beats"])
            reuse_downs = list(old.get("downbeats") or []) or None
            print(f"Beats from the earlier result ({len(reuse_beats)}; --bpm to set the tempo instead)")
        args.out = args.out or str(src)
        args.skip_separation = True
        args.input = str(stem)
        src = stem
    if src.is_dir() or src.name.endswith(".notes.json"):
        # an earlier result: only (re)write the Rocksmith XML
        folder = src if src.is_dir() else src.parent
        shift = args.shift
        if args.align_to:
            try:
                shift = align_shift(folder, args.align_to)
            except (ValueError, OSError) as e:
                build_parser().error(f"--align-to: {e}")
        lyr_mod = _sibling("lyrics")
        voc_path = lyr_mod.find_vocals(folder)
        audio_name = ""
        try:
            audio_name = Path(json.loads((folder / "bass.notes.json").read_text(encoding="utf-8"))
                              .get("source") or "").name
        except (OSError, ValueError):
            pass
        if _truthy(args.fetch_meta):
            mf = _sibling("metafetch")
            mf.set_version(__version__)
            guess = name_meta(audio_name or folder.name.removesuffix("_stems"), folder)
            got = mf.fetch(folder, meta.get("artist") or guess.get("artist") or "",
                           meta.get("title") or guess.get("title") or "", meta.get("album") or "", log=print)
            for n in got["notes"]:
                print(f"Web lookup: {n}")
            for k in ("album", "year"):
                if got[k] and not meta.get(k):
                    meta[k] = got[k]
            if got["lyrics"] and not lyrics_text and voc_path is not None \
                    and not (folder / lyr_mod.JSON_NAME).is_file():
                lyrics_text = (folder / got["lyrics"]).read_text(encoding="utf-8")
                print(f"Lyrics from the web ({got['lyrics']}) will be lined up — check them.")

        def project():
            if _truthy(args.dlc_project):
                try:
                    name, warns = write_dlc_project(folder, args.charter, meta, shift, source=audio_name,
                                                    tone=args.tone, rhythm_tone=str(args.rhythm_tone or ""))
                    for w in warns:
                        print(("" if w.startswith("DLC Builder project") else "warning: ") + w)
                except Exception as e:  # noqa: BLE001
                    print(f"warning: DLC Builder project not written: {e}")
            package()

        def package():
            _sibling("marks").register_folder(folder, {**name_meta(audio_name or folder.name.removesuffix("_stems"),
                                                                   folder), **{k: v for k, v in meta.items() if v}})
            if not _truthy(args.feedpak) or not any((folder / x).is_file() for x in ("bass_RS2.xml", LEAD_XML)):
                return
            for cand in ((folder.parent / Path(audio_name).name, folder / Path(audio_name).name) if audio_name else ()):
                try:
                    if cand.is_file() and _sibling("audiotags").save_cover(cand, folder):
                        print(f"Cover from the file's tags: {cand.name} → cover")
                        break
                except Exception:  # noqa: BLE001
                    pass
            try:
                _name, warns = write_feedpak(folder, meta, shift, args.charter, copy_to=args.feedpak_dir,
                                             source=audio_name, log=print)
                for w in warns:
                    print(("" if w.startswith("FeedBack package:") else "warning: ") + w)
            except Exception as e:  # noqa: BLE001
                print(f"warning: FeedBack package not written: {e}")
        if lyrics_text:
            if voc_path is None:
                build_parser().error("--lyrics: no vocals stem in this folder (run the song again with --lyrics)")
            y, vsr = load_audio(voc_path, 44100, channels=1)[0], 44100
            dev = resolve_device(args.device)
            try:
                info = lyr_mod.process(y, vsr, lyrics_text, folder, meta={**meta, "audio": audio_name},
                                       shift=shift, lang=args.language, aligner=args.lyrics_aligner,
                                       device=dev if dev in ("cuda", "mps") else "cpu",
                                       keep_accents=_truthy(args.keep_accents))
            except (ValueError, RuntimeError) as e:
                build_parser().error(f"lyrics: {e}")
            print(f"Lyrics: {info['syllables']} syllables, {info['lines']} lines ({info['aligner']} aligner)"
                  f" → {info['ultrastar']}, {info['xml']}")
        elif (folder / lyr_mod.JSON_NAME).is_file():
            info = lyr_mod.write_outputs(folder, {**meta, "audio": audio_name}, shift,
                                         keep_accents=_truthy(args.keep_accents))
            print(f"Lyrics written again → {info['ultrastar']}, {info['xml']}")
        if not (src.is_file() or (folder / "bass.notes.json").is_file()):
            if lyrics_text or (folder / lyr_mod.JSON_NAME).is_file():
                project()
                return 0
        parts = args.parts
        if str(parts or "").strip().lower() == "auto":
            y = result_audio(folder, 22050)
            if y is None:
                build_parser().error("--parts auto needs the stems (.wav/.flac) in the result folder")
            nj = src if src.is_file() else folder / "bass.notes.json"
            segs = auto_parts(y, 22050, json.loads(nj.read_text(encoding="utf-8")))
            parts = _sibling("structure").parts_spec(segs)
            print("Song parts guessed from the audio (same letter = same music; check the names):")
            print("  " + _sibling("structure").report(segs))
            print("To correct them, edit the names and run again with:")
            print(f'  --parts "{parts}"')
        nj = src if src.is_file() else folder / "bass.notes.json"
        if args.only and nj.is_file():                         # drop notes where the bass doesn't play
            pl = json.loads(nj.read_text(encoding="utf-8"))
            full = nj.with_name("bass.notes.full.json")
            if not full.is_file():
                full.write_text(json.dumps(pl), encoding="utf-8")    # the first transcription, kept
            else:
                pl["notes"] = json.loads(full.read_text(encoding="utf-8"))["notes"]
            ns = [Note(start=n["t"], end=n["t"] + n["d"], pitch=n["m"]) for n in pl["notes"]]
            try:
                keep = parse_bar_spec(args.only, song_bars(ns, pl.get("beats") or [], float(pl.get("bpm") or 120),
                                                           float(pl.get("duration") or 0), args.shift or 0.0))
            except ValueError as e:
                build_parser().error(f"--only: {e}")
            before = len(pl["notes"])
            pl["notes"] = [n for n in pl["notes"] if any(a - 0.05 <= n["t"] < b for a, b in keep)]
            pl["only"] = args.only
            nj.write_text(json.dumps(pl), encoding="utf-8")
            print(f"Bass only in {args.only}: {before - len(pl['notes'])} of {before} notes dropped "
                  f"(all kept in {full.name}).")
        if args.picked is not None and nj.is_file():           # pick / fingers, kept for re-exports
            pl = json.loads(nj.read_text(encoding="utf-8"))
            pl["picked"] = _truthy(args.picked)
            nj.write_text(json.dumps(pl, indent=1), encoding="utf-8")
        if args.phrase_bars is not None and nj.is_file():     # remember it for later re-exports
            pl = json.loads(nj.read_text(encoding="utf-8"))
            pl["phrase_bars"] = max(0, args.phrase_bars)
            nj.write_text(json.dumps(pl, indent=1), encoding="utf-8")
        if args.recheck:
            print("Checking the transcription again (no new separation / transcription)…")
            try:
                for line in recheck_folder(folder, shift or 0.0, float(args.cents_min)):
                    print(line)
            except Exception as e:  # noqa: BLE001
                print(f"warning: recheck not finished: {e}")
        for nj_name in ("bass.notes.json", "guitar.notes.json"):
            if (folder / nj_name).is_file():
                try:                            # this run's --cents-min / stems2midi.ini for the XML
                    _pl = json.loads((folder / nj_name).read_text(encoding="utf-8"))
                    if _pl.get("cents_min") != float(args.cents_min):
                        _pl["cents_min"] = float(args.cents_min)
                        (folder / nj_name).write_text(json.dumps(_pl, indent=1), encoding="utf-8")
                except (OSError, ValueError):
                    pass
                try:
                    c = ensure_tuning_cents(folder / nj_name)
                except Exception as e:  # noqa: BLE001 — an extra
                    c = None
                    log.debug("tuning (cents): %s", e)
                if c is not None and abs(c) >= float(args.cents_min) and not (args.recheck and nj_name.startswith("bass")):
                    print(f"{nj_name.split('.')[0].capitalize()}: the recording is {recording_cents_text(c)} — "
                          f"centOffset {c:+d} in the XML / feedpak (tuner asks for that).")
        try:
            xml_path, warns = _sibling("rsexport").write_xml(
                src, shift=shift, parts=parts, slap_parts=",".join(slap_part_names(args.slap)),
                phrase_bars=args.phrase_bars, keep_accents=True if _truthy(args.keep_accents) else None,
                **({"five_string": args.rs_5string} if args.rs_5string else {}), **meta)
        except (ValueError, RuntimeError, OSError) as e:
            build_parser().error(f"Rocksmith XML: {e}")
        for w in warns:
            print(("" if w.startswith(("Song parts", "Slap/pop in")) else "warning: ") + w)
        print(f"Rocksmith XML: {xml_path}")
        if (folder / "guitar.notes.json").is_file():
            try:
                gpl = json.loads((folder / "guitar.notes.json").read_text(encoding="utf-8"))
                if gpl.get("arrangement") == "Lead":
                    lx, _lw = _sibling("rsexport").write_xml(folder / "guitar.notes.json", folder / LEAD_XML,
                                                            shift=shift, **meta)
                    print(f"Rocksmith XML (lead): {lx}")
            except (OSError, ValueError, RuntimeError) as e:
                print(f"warning: lead XML not written: {e}")
        for nj_name in ("bass.notes.json", "guitar.notes.json"):
            if not (_truthy(args.gp_export) and (folder / nj_name).is_file()):
                continue
            try:
                pl = json.loads((folder / nj_name).read_text(encoding="utf-8"))
                if pl.get("tuning") and (nj_name.startswith("bass") or pl.get("arrangement") == "Lead"):
                    _files, gw = write_gp_files(folder, pl, shift, meta)
                    for w in gw:
                        print(w)
            except (OSError, ValueError) as e:
                print(f"warning: Guitar Pro files not written: {e}")
        rpath, rlines, rtab = rhythm_step(folder, args.rhythm_notes_from, args.rhythm_track, _truthy(args.rhythm),
                                          args.chords, args.strum, shift or 0.0, meta, args.rhythm_shapes)
        for line in rlines:
            print(line)
        if rpath is not None:
            print(f"Rocksmith XML (rhythm): {rpath}")
            bpath, blines = bonus_step(folder, args.rhythm_bonus_from, args.rhythm_bonus_track, shift or 0.0, meta)
            for line in blines:
                print(line)
        if _truthy(args.gp_export) and (folder / "bass.gp5").is_file():
            for line in _sibling("gptracks").write_all(folder, shift or 0.0, rhythm_from=rtab):
                print(line)
        project()
        return 0

    if args.model not in MODELS and not args.repo:
        build_parser().error(f"unknown model {args.model!r} (choose from {', '.join(sorted(MODELS))})")
    if str(args.tuning).lower() not in ("none", "auto", "auto5"):
        try:
            _fretting().parse_tuning(args.tuning)
        except ValueError as e:
            build_parser().error(f"--tuning: {e}")
    auto = str(args.parts or "").strip().lower() == "auto"
    if args.parts and not auto:
        try:
            _sibling("chart_tools").parse_parts(args.parts)
        except ValueError as e:
            build_parser().error(f"--parts: {e}")
    if args.slap and slap_part_names(args.slap) and auto:
        pass                                   # names are checked once the parts are found
    elif args.slap and slap_part_names(args.slap):
        bad = [n for n in slap_part_names(args.slap)
               if n not in [x[0] for x in _sibling("chart_tools").parse_parts(args.parts or "riff=0-1")]]
        if bad and not args.parts:
            build_parser().error("--slap with part names (e.g. verse,chorus) needs --parts")
        if bad:
            build_parser().error(f"--slap: {', '.join(bad)} not in --parts")
    elif args.slap and args.slap.strip().lower() != "auto":
        try:
            _fretting().parse_sections(args.slap)
        except ValueError as e:
            build_parser().error(f"--slap: {e}")
    midi = tuple(s for s in args.midi if s != "none")
    stems_out = tuple(args.stems)
    if _truthy(args.rhythm) and not args.skip_separation:   # the rhythm draft needs the guitar stem kept
        if "guitar" not in stems_out and "all" not in stems_out:
            stems_out = stems_out + ("guitar",)
        if args.model in ("htdemucs", "htdemucs_ft"):
            build_parser().error(f"--rhythm needs a model with a guitar stem (htdemucs_6s or roformer), not {args.model}")
    if _truthy(args.lead):
        if args.skip_separation:
            midi = ("guitar",)                      # the input is the guitar stem
        elif "guitar" not in midi:
            midi = midi + ("guitar",)
        if "guitar" not in stems_out and "all" not in stems_out:
            stems_out = stems_out + ("guitar",)
        if args.model in ("htdemucs", "htdemucs_ft") and not args.skip_separation:
            build_parser().error(f"--lead needs a model with a guitar stem (htdemucs_6s or roformer), not {args.model}")
    opts = Options(
        model=args.model, device=args.device, stems=stems_out, backing=args.backing,
        backing_remove=args.backing_remove, midi_stems=midi, engine=args.engine,
        quantize=args.quantize, bpm=args.bpm, fmin=args.fmin, fmax=args.fmax,
        min_note_ms=args.min_note_ms, shifts=max(0, args.shifts),
        audio_format=args.audio_format, skip_separation=args.skip_separation, repo=args.repo,
        tuning=None if str(args.tuning).lower() == "none" else args.tuning, max_fret=args.max_fret,
        slap=args.slap, rs_xml=args.rs_xml, meta=meta, rs_shift=args.shift, parts=args.parts or None,
        beats=reuse_beats, downbeats=reuse_downs, beat_tracker=str(args.beats or "auto"), suggest=not args.no_suggest, notes_track=args.notes_track,
        review=args.review, lyrics=lyrics_text, language=args.language,
        phrase_bars=4 if args.phrase_bars is None else max(0, args.phrase_bars),
        notes_from=args.notes_from, notes_use=args.notes_use, sections_from=args.sections_from, five_string=args.rs_5string or "auto",
        only=args.only, sustained=_truthy(args.sustained),
        lyrics_aligner=args.lyrics_aligner, keep_accents=_truthy(args.keep_accents),
        charter=str(args.charter or "").strip(), dlc_project=_truthy(args.dlc_project),
        feedpak=_truthy(args.feedpak), feedpak_dir=str(args.feedpak_dir or "").strip(),
        tone=str(args.tone or "").strip(),
        fetch_meta=_truthy(args.fetch_meta), gp_export=_truthy(args.gp_export), lead=_truthy(args.lead),
        lead_notes_from=args.lead_notes_from, lead_sections_from=args.lead_sections_from,
        lead_track=args.lead_track, drums_check=args.drums_check, auto_sustained=args.auto_sustained,
        rhythm_notes_from=args.rhythm_notes_from, rhythm_track=args.rhythm_track,
        rhythm_bonus_from=args.rhythm_bonus_from, rhythm_bonus_track=args.rhythm_bonus_track,
        chord_roots=args.chord_roots,
        rhythm_shapes=str(args.rhythm_shapes or "both"), rhythm_tone=str(args.rhythm_tone or "").strip(),
        rhythm=_truthy(args.rhythm), chords=str(args.chords or "auto"), strum=str(args.strum or "auto"),
        cents_min=float(args.cents_min), picked=_truthy(args.picked) if args.picked is not None else False,
        fewer_open=_truthy(args.fewer_open),
    )

    last = {"pct": -1}

    def progress(frac: float, stage: str, msg: str):
        if args.json_progress:
            emit({"event": "progress", "pct": round(frac, 4), "stage": stage, "msg": msg})
            return
        pct = int(frac * 100)
        if pct != last["pct"] or stage in ("model", "write", "done"):
            last["pct"] = pct
            sys.stderr.write(f"\r[{pct:3d}%] {msg[:90]:<90}")
            sys.stderr.flush()
            if stage == "done":
                sys.stderr.write("\n")

    try:
        res = run_pipeline(args.input, args.out, opts, progress)
    except Exception as e:  # report cleanly to the plugin / user
        log.debug("pipeline failed", exc_info=True)
        if args.json_progress:
            emit({"event": "error", "error": f"{type(e).__name__}: {e}"})
        else:
            sys.stderr.write(f"\nerror: {type(e).__name__}: {e}\n")
        return 1

    if args.align_to and res.notes.get("bass") and res.rsxml.get("bass"):
        try:
            ref = load_audio(args.input, 11025, channels=1)[0]
            tgt = load_audio(args.align_to, 11025, channels=1)[0]
            shift, conf = find_offset(ref, tgt, 11025)
            res.warnings = [w for w in res.warnings if not w.startswith("Rocksmith XML moved")]
            res.warnings.append(f"Rocksmith XML aligned to {Path(args.align_to).name}: "
                                f"{shift:+.3f} s (confidence {conf:g})")
            _sibling("rsexport").write_xml(Path(res.out_dir) / res.notes["bass"], shift=shift, **meta)
            if res.lyrics:
                res.lyrics = _sibling("lyrics").write_outputs(
                    Path(res.out_dir), {**meta, "audio": Path(args.input).name}, shift,
                    keep_accents=opts.keep_accents)
            if res.project:     # the song audio moves with the XML
                res.project, _w = write_dlc_project(res.out_dir, opts.charter, opts.meta, shift, tone=opts.tone,
                                                    rhythm_tone=opts.rhythm_tone, source=None if opts.skip_separation else args.input)
            if res.feedpak:
                res.feedpak, _w = write_feedpak(res.out_dir, opts.meta, shift, opts.charter, res.model,
                                                opts.feedpak_dir,
                                                source=None if opts.skip_separation else args.input)
        except Exception as e:  # noqa: BLE001
            res.warnings.append(f"Rocksmith XML alignment failed: {e}")

    if args.json_progress:
        emit({"event": "done", **asdict(res)})
    else:
        print(f"\nOutput: {res.out_dir}")
        for k, v in res.stems.items():
            print(f"  stem  {k:<18} {v}")
        for k, v in res.midi.items():
            print(f"  midi  {k:<18} {v}")
        for k, v in res.tabs.items():
            print(f"  tab   {k:<18} {v}")
        for k, v in res.rsxml.items():
            print(f"  RS    {k:<18} {v}  (Rocksmith 2014 XML: import in EOF or DLC Builder)")
        for k, v in res.review.items():
            print(f"  check {k:<18} {v}  (bars most likely to need fixing)")
        if res.lyrics:
            print(f"  lyrics {res.lyrics['ultrastar']} (UltraStar Creator / EOF), {res.lyrics['xml']} "
                  f"(Rocksmith vocals) — {res.lyrics['syllables']} syllables, {res.lyrics['aligner']} aligner")
        for k, v in res.gp.items():
            print(f"  GP    {k:<18} {v}  (Guitar Pro 5: bars as in the XML)")
        if res.project:
            print(f"  DLC   {'project':<18} {res.project}  (DLC Builder: open, add tones, build)")
        for k in ("cover", "lyrics", "lrc"):
            if res.fetched.get(k):
                print(f"  web   {k:<18} {res.fetched[k]}")
        if res.bpm:
            print(f"  tempo {res.bpm} BPM")
        for w in res.warnings:
            print(f"  {'' if w.startswith('PROBLEM:') else 'warning: '}{w}")
        print(f"  ({res.elapsed:.1f}s on {res.device})")
        if res.problems:
            print()
            print(f"  !!! {len(res.problems)} PROBLEM(S) — this result likely needs a lot of work; "
                  f"listed in {Path(res.out_dir).name}{os.sep}{PROBLEMS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
