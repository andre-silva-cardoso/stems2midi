#!/usr/bin/env python3
"""rhythm — a first draft of a strummed rhythm-guitar part as Guitar Pro.

From a result folder (its guitar stem and beats), the song's chords and a
strumming pattern, write ``guitar_rhythm.gp5``: every bar of the song (bars as
in the XML / EOF), each strum a full chord in a standard shape with its
direction (down / up arrows) and the chord's name above it. Fix it in Guitar
Pro, then use it as any tab (``--lead-notes-from`` / ``--notes-from``).

* chords: the chord names the song uses (a chord sheet: ``--chords cifra.txt``
  — only the chord lines are read — or a list ``--chords "G Cadd9 A C D"``).
  When each chord is played is found in the guitar stem (each half bar is
  compared with the chords' notes; a change needs to hold to count).
* strumming: one bar on a 1/16 grid, ``D`` down, ``U`` up, ``x`` a muted
  strum, ``.`` nothing — ``--strum "D..U..D..U..D.U."`` (16 characters; 8
  characters = 1/8 grid; ``P`` passagem, a quick muted stroke on the way back up; or words,
  ``--strum "baixo cima cima baixo cima cima baixo passagem"``). ``--strum auto`` reads it from the stem: the
  1/16 positions where the guitar strums most often (down on the even 1/16s,
  up on the odd ones, as the hand moves).

    rhythm.py "<song>_stems" --chords cifra.txt --strum auto
    rhythm.py "<song>_stems" --chords "G Cadd9 A C D" --strum "D..U..D..U..D.U."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
QUALITY = {                     # suffix → intervals
    "": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
    "add9": (0, 2, 4, 7), "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7), "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9), "dim": (0, 3, 6), "aug": (0, 4, 8), "9": (0, 2, 4, 7, 10),
}
CHORD_RE = re.compile(r"^([A-G])([#b]?)(m(?!aj)|)?(maj7|m7|7|add9|sus2|sus4|5|6|9|dim|aug)?(?:/([A-G][#b]?))?$")
# standard shapes, low E → high E ("x" = not played)
SHAPES = {
    "C": "x32010", "Cadd9": "x32033", "C7": "x32310", "Cmaj7": "x32000", "D": "xx0232", "Dm": "xx0231",
    "D7": "xx0212", "Dsus4": "xx0233", "Dsus2": "xx0230", "E": "022100", "Em": "022000", "E7": "020100",
    "Em7": "022030", "F": "133211", "Fmaj7": "xx3210", "G": "320003", "G7": "320001", "A": "x02220",
    "Am": "x02210", "A7": "x02020", "Am7": "x02010", "Asus4": "x02230", "Asus2": "x02200", "B7": "x21202",
    "Bm": "x24432", "Em9": "022002", "G5": "355xxx", "D5": "x577xx", "A5": "x022xx", "E5": "022xxx",
}
STD = [40, 45, 50, 55, 59, 64]


def parse_chord(name: str) -> tuple[int, str] | None:
    """'Cadd9' → (0, 'add9'); None if not a chord."""
    name = name.strip()
    m = CHORD_RE.match(name)
    if not m:
        return None
    root = m.group(1) + (m.group(2) or "")
    root = FLATS.get(root, root)
    q = (m.group(3) or "") + (m.group(4) or "")
    if q not in QUALITY:
        q = "m" if q.startswith("m") else ""
    return NAMES.index(root), q


def chord_name(root: int, q: str) -> str:
    return NAMES[root] + q


def chords_from_sheet(text: str) -> list[str]:
    """The chord names of a chord sheet, in order of appearance (lines made only of chords;
    a lyric line is skipped). '|' and dots between chords are allowed."""
    out = []
    for line in text.splitlines():
        toks = [t for t in re.split(r"[\s|.\-]+", line.strip().strip("*")) if t]
        toks = [re.sub(r"[()\[\]*]", "", t) for t in toks]
        toks = [t for t in toks if t]
        if toks and all(parse_chord(t) for t in toks):
            out += toks
    return out


def vocabulary(chords) -> list[str]:
    seen = []
    for c in chords:
        p = parse_chord(c)
        if p and chord_name(*p) not in seen:
            seen.append(chord_name(*p))
    return seen


def shape(name: str) -> list[int | None]:
    """Frets low E → high E (None = not played), a standard shape or a barre chord."""
    p = parse_chord(name)
    if p is None:
        return [None] * 6
    nm = chord_name(*p)
    if nm in SHAPES:
        return [None if c == "x" else int(c) for c in SHAPES[nm]]
    root, q = p
    ivs = set(QUALITY[q])
    # E-shape barre (root on the low E) or A-shape (root on the A string), whichever is lower
    best = None
    for base_string, base_open in ((0, 40), (1, 45)):
        fret = (root - base_open % 12) % 12
        frets = []
        for s in range(6):
            if s < base_string:
                frets.append(None)
                continue
            # the lowest fret ≥ barre on this string that is a chord tone
            f = next((fret + k for k in range(5) if (STD[s] + fret + k - (base_open + fret)) % 12 in ivs), None)
            frets.append(f)
        if best is None or fret < best[0]:
            best = (fret, frets)
    return best[1]


def templates(names: list[str]) -> np.ndarray:
    T = np.zeros((len(names), 12))
    for i, n in enumerate(names):
        root, q = parse_chord(n)
        for iv in QUALITY[q]:
            T[i, (root + iv) % 12] = 1.0
        T[i, root] += 0.5                                   # the root a bit more
        T[i] /= np.linalg.norm(T[i])
    return T


AUTO_CHORDS = [n + q for n in NAMES for q in ("", "m")]     # no --chords: the 24 major / minor chords …
AUTO_MIN_SHARE = 0.03   # … and then only those heard at least this share of the song
BASS_WEIGHT = 0.6       # how much the bass note under a step counts next to the guitar's notes


def bass_evidence(bass_notes, steps, names: list[str]) -> np.ndarray:
    """Per step and chord: the share of the bass's sounding time on the chord's root (1) or on another
    of its notes (0.3) — a bassist mostly plays the root when the chord changes."""
    E = np.zeros((len(steps), len(names)))
    if not bass_notes:
        return E
    parsed = [parse_chord(n) for n in names]
    t = np.array([n[0] for n in bass_notes], float)
    e = t + np.array([n[1] for n in bass_notes], float)
    pc = np.array([int(n[2]) % 12 for n in bass_notes])
    for k, (a, z) in enumerate(steps):
        ov = np.clip(np.minimum(e, z) - np.maximum(t, a), 0, None)
        tot = ov.sum()
        if tot <= 0:
            continue
        for i, (root, q) in enumerate(parsed):
            tones = {(root + iv) % 12 for iv in QUALITY[q]}
            E[k, i] = (ov[pc == root].sum() + 0.3 * ov[np.isin(pc, list(tones - {root}))].sum()) / tot
    return E


def detect_chords(y: np.ndarray, sr: int, beats, names: list[str], beats_per_step: int = 2,
                  switch: float = 0.08, bass_notes=None) -> list[tuple[float, str]]:
    """[(time, chord)] at every change: the chord whose notes best match each step (``beats_per_step``
    beats) in the guitar stem — and, given ``bass_notes`` [(t, dur, midi)], whose root the bass plays —
    smoothed (Viterbi: a change costs ``switch``)."""
    import librosa
    y = np.asarray(y, np.float32)
    y = y.mean(axis=0) if y.ndim > 1 else y
    hop = 512
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36)
    fs = hop / sr
    b = np.asarray(beats, float)
    steps = [(b[i], b[min(i + beats_per_step, len(b) - 1)]) for i in range(0, len(b) - 1, beats_per_step)]
    T = templates(names)
    S = np.zeros((len(steps), len(names)))
    for k, (a, z) in enumerate(steps):
        v = C[:, int(a / fs):max(int(a / fs) + 1, int(z / fs))].mean(axis=1)
        v = v / (np.linalg.norm(v) + 1e-9)
        S[k] = T @ v
    if bass_notes:
        S = S + BASS_WEIGHT * bass_evidence(bass_notes, steps, names)
    n = len(names)
    back = np.zeros((len(steps), n), int)
    score = S[0].copy()
    for k in range(1, len(steps)):
        stay = score
        move = score.max() - switch
        best_prev = int(np.argmax(score))
        new = np.where(stay >= move, stay, move) + S[k]
        back[k] = np.where(stay >= move, np.arange(n), best_prev)
        score = new
    path = [int(np.argmax(score))]
    for k in range(len(steps) - 1, 0, -1):
        path.append(back[k][path[-1]])
    path.reverse()
    out = []
    for (a, _z), c in zip(steps, path):
        if not out or out[-1][1] != names[c]:
            out.append((round(float(a), 3), names[c]))
    return out


WORDS = {"d": "D", "b": "D", "baixo": "D", "down": "D", "u": "U", "c": "U", "cima": "U", "up": "U",
         "x": "x", "abafado": "x", "mute": "x", "muted": "x", "p": "P", "passagem": "P", "pass": "P",
         ".": ".", "-": ".", "pausa": ".", "rest": "."}


def parse_strum(s: str) -> list[str]:
    """16 slots of 'D' down / 'U' up / 'x' muted strum / 'P' passagem (a quick muted up-stroke on
    the way back) / '.' nothing. 8 slots = the 1/8 grid. Letters (``D..U..D..U..D.U.``,
    B = baixo, C = cima) or words separated by spaces / commas (``baixo, cima, cima, ..., passagem``)."""
    toks = [t for t in re.split(r"[\s,;|]+", s.strip().lower()) if t]
    if len(toks) > 1 and all(t in WORDS for t in toks):
        out = [WORDS[t] for t in toks]
    else:
        out = [WORDS.get(c, "?") for c in re.sub(r"[\s,;|]", "", s.lower())]
    if len(out) == 8:
        out = [x for c in out for x in (c, ".")]
    if len(out) != 16 or "?" in out:
        raise ValueError("strumming: one bar of 16 slots (1/16 grid) or 8 (1/8 grid) — D/B down, U/C up, "
                         "x muted, P passagem, . nothing — e.g. D..U..D..U..D.U. or "
                         "\"baixo cima cima baixo cima cima baixo passagem\"")
    return out


def suggest_strum(y: np.ndarray, sr: int, beats, downbeats, share: float = 0.5) -> str:
    """The bar's strumming from the stem: 1/16 slots whose median onset strength is ≥ ``share`` of
    the strongest; down on even slots, up on odd ones."""
    import librosa
    y = np.asarray(y, np.float32)
    y = y.mean(axis=0) if y.ndim > 1 else y
    hop = 128
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    fs = hop / sr
    b, d = np.asarray(beats, float), np.asarray(downbeats, float)

    def at(t):
        i = int(round(t / fs))
        return float(env[max(0, i - 2):i + 3].max()) if i < len(env) else 0.0
    rows = []
    for i in range(len(d) - 1):
        bb = b[(b >= d[i] - 1e-3) & (b < d[i + 1] - 1e-3)]
        if len(bb) != 4:
            continue
        bb = np.append(bb, d[i + 1])
        rows.append([at(bb[k] + q / 4 * (bb[k + 1] - bb[k])) for k in range(4) for q in range(4)])
    if not rows:
        return "D.U.D.U.D.U.D.U."
    m = np.median(np.array(rows), axis=0)
    m = m / (m.max() + 1e-9)
    return "".join(("D" if k % 2 == 0 else "U") if m[k] >= share else "." for k in range(16))


def build(beat_map, chords: list[tuple[float, str]], strum: list[str], meta: dict | None = None,
          tuning=None, meter: int = 4, quiet=None):
    """A PyGuitarPro Song: one rhythm-guitar track on the XML bars. ``quiet(t)``: True where the
    guitar doesn't play (a rest there instead of a strum)."""
    import guitarpro as gp
    import gpexport as gx
    tuning = tuning or STD
    beat_t, downs = gx.bar_grid(beat_map, meter)
    tempos = gx.bar_tempos(beat_t, downs, meter)
    song = gp.Song()
    meta = meta or {}
    song.title, song.artist = meta.get("title", "") or "", meta.get("artist", "") or ""
    track = song.tracks[0]
    track.name = "Rhythm guitar"
    track.strings = [gp.GuitarString(number=i + 1, value=int(p)) for i, p in enumerate(sorted(tuning, reverse=True))]
    track.channel.instrument = 25                       # acoustic guitar (steel)
    song.measureHeaders, track.measures = [], []
    bars = sorted(downs.items(), key=lambda x: x[1])
    song.tempo = int(tempos.get(bars[0][1], 120)) if bars else 120
    times = [t for t, _c in chords]
    last_tempo, last_chord = song.tempo, None
    hits = [k for k, c in enumerate(strum) if c != "."]
    for k, (i0, bar) in enumerate(bars):
        start = gx.TICKS + k * meter * gx.TICKS
        header = gp.MeasureHeader(number=k + 1, start=start)
        header.timeSignature.numerator = meter
        header.timeSignature.denominator.value = 4
        song.measureHeaders.append(header)
        measure = gp.Measure(track, header)
        track.measures.append(measure)
        voice = measure.voices[0]
        tempo = max(30, min(300, int(tempos.get(bar, last_tempo))))
        events = []
        pos = 0
        for j, h in enumerate(hits):
            if h > pos:
                events.append((pos, h - pos, None))
            nxt = hits[j + 1] if j + 1 < len(hits) else meter * 4
            events.append((h, nxt - h, strum[h]))
            pos = nxt
        if pos < meter * 4:
            events.append((pos, meter * 4 - pos, None))
        first = True
        for s16, l16, kind in events:
            t = float(np.interp(i0 + s16 / 4, np.arange(len(beat_t)), beat_t))
            ci = int(np.searchsorted(times, t + 1e-3)) - 1
            name = chords[ci][1] if ci >= 0 else None
            for v_i, v in enumerate(gx._split(l16)):
                value, dotted = gx.SIXTEENTHS[v]
                beat = gp.Beat(voice, duration=gp.Duration(value=value, isDotted=dotted),
                               start=start + (s16 + sum(gx._split(l16)[:v_i])) * gx.TICKS // 4)
                if kind is None or name is None or v_i > 0 or (quiet is not None and quiet(t)):
                    beat.status = gp.BeatStatus.rest
                else:
                    beat.status = gp.BeatStatus.normal
                    frets = shape(name)
                    for s, f in enumerate(frets):
                        if f is None:
                            continue
                        note = gp.Note(beat, value=int(f), string=6 - s,
                                       type=gp.NoteType.dead if kind in "xP" else gp.NoteType.normal)
                        beat.notes.append(note)
                    up = kind in "UP" or (kind == "x" and s16 % 2 == 1)      # a muted strum: the hand's way
                    beat.effect.stroke = gp.BeatStroke(
                        direction=gp.BeatStrokeDirection.up if up else gp.BeatStrokeDirection.down,
                        value=64 if kind == "P" else 32)                        # passagem: quicker
                    if name != last_chord:
                        ch = gp.Chord(length=6, name=name)
                        ch.strings = [-1 if f is None else int(f) for f in reversed(frets)]
                        ch.firstFret = max(1, min([f for f in frets if f] or [1]))
                        ch.show = True
                        beat.effect.chord = ch
                        last_chord = name
                if first and tempo != last_tempo:
                    beat.effect.mixTableChange = gp.MixTableChange(tempo=gp.MixTableItem(value=tempo, duration=0))
                    last_tempo = tempo
                first = False
                voice.beats.append(beat)
    return song


def run(folder: Path, chords_arg: str, strum_arg: str = "auto", shift: float | None = None,
        out: Path | None = None, together: bool = True) -> dict:
    import guitarpro as gp
    import soundfile as sf
    import stems2midi as s2m
    folder = Path(folder)
    nj = folder / "bass.notes.json"
    if not nj.is_file():
        nj = folder / "guitar.notes.json"
    pl = json.loads(nj.read_text(encoding="utf-8"))
    beats, downs = pl.get("beats") or [], pl.get("downbeats") or []
    stem = next((folder / f"guitar.{e}" for e in ("wav", "flac") if (folder / f"guitar.{e}").is_file()), None)
    if stem is None:
        raise ValueError("no guitar stem (guitar.wav / guitar.flac) in the folder")
    y, sr = sf.read(str(stem), dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    if shift is None:
        shift = s2m._sibling("marks").folder_shift(folder, 0.0)
    beat_map = s2m._sibling("rsexport").beat_map_for(pl, shift=shift)
    chords_arg = str(chords_arg or "").strip()
    auto = chords_arg.lower() in ("", "auto")
    timed = None
    if not auto and Path(chords_arg).is_file():
        timed = read_chords_file(Path(chords_arg).read_text(encoding="utf-8", errors="ignore"), beat_map, shift)
    if timed:                   # chords.txt (written here, then edited): these changes, as they are
        names = vocabulary([c for _t, c in timed])
    elif auto:
        names = AUTO_CHORDS
    else:
        p = Path(chords_arg)
        names = vocabulary(chords_from_sheet(p.read_text(encoding="utf-8", errors="ignore")) if p.is_file()
                           else re.split(r"[\s,]+", chords_arg))
    if not names:
        raise ValueError("no chord names found in --chords")
    bass_notes = None
    bj = folder / "bass.notes.json"
    if bj.is_file():
        try:
            bass_notes = [(float(n["t"]), float(n["d"]), int(n["m"]))
                          for n in json.loads(bj.read_text(encoding="utf-8")).get("notes") or []]
        except (OSError, ValueError, KeyError):
            bass_notes = None
    def detect(vocab):
        if bass_notes:      # each beat, and where the bass changes root: the chord changes with it
            return detect_chords(y, sr, beats, vocab, beats_per_step=1, switch=0.15, bass_notes=bass_notes)
        return detect_chords(y, sr, beats, vocab)
    timeline = timed or detect(names)
    if auto and not timed:                # the song's own chords: the ones heard long enough, then once more with only those
        end = float(beats[-1]) if len(beats) else len(y) / sr
        held: dict[str, float] = {}
        for k, (t, c) in enumerate(timeline):
            nxt = timeline[k + 1][0] if k + 1 < len(timeline) else end
            held[c] = held.get(c, 0.0) + max(0.0, nxt - t)
        total = sum(held.values()) or 1.0
        names = [c for c, d in sorted(held.items(), key=lambda kv: -kv[1]) if d / total >= AUTO_MIN_SHARE] or \
            [max(held, key=held.get)]
        timeline = detect(names)
    pattern = suggest_strum(y, sr, beats, downs) if strum_arg.strip().lower() == "auto" else strum_arg
    strum = parse_strum(pattern)
    chords_txt = write_chords_file(folder / CHORDS_TXT, timeline, beat_map, shift, pl.get("title") or "",
                                   edited=bool(timed))
    import librosa
    hop = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms + 1e-10, ref=float(rms.max()) + 1e-10)
    fs = hop / sr

    def quiet(t_xml):                   # XML time → stem time; silent over the next 1/4 s, or past the end
        t = t_xml - shift
        a, z = int(max(0.0, t - 0.03) / fs), int((t + 0.25) / fs) + 1
        return t < 0 or a >= len(db) or float(db[a:z].max()) < -40.0
    song = build(beat_map, [(t + shift, c) for t, c in timeline], strum,
                 {"title": pl.get("title", ""), "artist": pl.get("artist", "")}, quiet=quiet)
    out = out or folder / "guitar_rhythm.gp5"
    gp.write(song, str(out))
    lines = []
    if together:                # bass + rhythm (+ lead) + vocals with the lyrics, and one example of each part
        import gptracks
        lines = gptracks.write_all(folder, shift, song)
    return {"file": str(out), "chords": names, "changes": len(timeline), "strum": "".join(strum),
            "chords_txt": str(chords_txt), "from_file": bool(timed), "shift": shift,
            "timeline": timeline, "bass_roots": bool(bass_notes), "tracks_lines": lines}


CHORDS_TXT = "chords.txt"
TIMED_RE = re.compile(r"^\s*(\d+)(?:\.(\d))?\s+(?:\d+:\d+(?:\.\d+)?\s+)?(\S+)\s*$")


def _bars(beat_map, meter: int = 4):
    import gpexport as gx
    beat_t, downs = gx.bar_grid(beat_map, meter)
    return np.asarray(beat_t, float), sorted(downs.items())          # [(beat index, bar number)]


def bar_beat(t_xml: float, beat_map, meter: int = 4) -> tuple[int, int]:
    beat_t, downs = _bars(beat_map, meter)
    i = max(0, int(np.searchsorted(beat_t, t_xml + 0.02)) - 1)
    i0, bar = downs[0]
    for j0, b in downs:
        if j0 <= i:
            i0, bar = j0, b
    return bar, i - i0 + 1


def write_chords_file(path: Path, timeline, beat_map, shift: float, title: str = "", edited: bool = False,
                      meter: int = 4) -> Path:
    """chords.txt: every chord change as bar.beat (the XML / EOF / Guitar Pro bars), time and chord,
    then the bars four to a line. Edit it and run again with --chords chords.txt: those changes are
    used as they are."""
    lines = [f"# Chords{' of ' + title if title else ''} — stems2midi rhythm.py"
             + (" (from this file)" if edited else ""),
             "# Edit and run again with --chords chords.txt (a line: bar.beat  [time]  chord).",
             "# bar.beat   time     chord"]
    per_bar: dict[int, list[str]] = {}
    for t, c in timeline:
        bar, beat = bar_beat(t + shift, beat_map, meter)
        lines.append(f"{bar:>5}.{beat}    {int((t + shift) // 60)}:{(t + shift) % 60:04.1f}   {c}")
        per_bar.setdefault(bar, []).append(c)
    if per_bar:
        lines += ["", "# The bars, four to a line (a chord carries on until the next one):"]
        bars = list(range(min(per_bar), max(_bars(beat_map, meter)[1], key=lambda d: d[1])[1] + 1))
        cur = timeline[0][1]
        row = []
        for b in bars:
            cs = per_bar.get(b)
            cell = " ".join(cs) if cs else "%"
            if cs:
                cur = cs[-1]
            row.append(cell)
            if len(row) == 4:
                lines.append(f"# {b - 3:>4} | " + " | ".join(f"{x:<6}" for x in row) + " |")
                row = []
        if row:
            lines.append(f"# {bars[-1] - len(row) + 1:>4} | " + " | ".join(f"{x:<6}" for x in row) + " |")
        del cur
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_chords_file(text: str, beat_map, shift: float, meter: int = 4) -> list[tuple[float, str]] | None:
    """The changes of a chords.txt ([(time in the stem, chord)]), or None when it has no bar.beat lines
    (a chord sheet: its chords are only the vocabulary)."""
    beat_t, downs = _bars(beat_map, meter)
    first = {b: j0 for j0, b in downs}
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = TIMED_RE.match(line)
        if not m or parse_chord(m.group(3)) is None:
            continue
        bar, beat = int(m.group(1)), int(m.group(2) or 1)
        if bar not in first:
            continue
        i = first[bar] + beat - 1
        if 0 <= i < len(beat_t):
            out.append((round(float(beat_t[i]) - shift, 3), m.group(3)))
    out.sort()
    merged = [x for k, x in enumerate(out) if k == 0 or x[1] != out[k - 1][1]]
    return merged or None


def fifths_to_roots(notes, changes, lo: int, hi: int):
    """Bass notes on the chord's fifth where the bass never plays the chord's root while it lasts
    (a stem with almost no fundamental: its 3rd harmonic, the fifth, is what is heard) → the root.

    ``notes``: objects with .start / .pitch (changed in place); ``changes``: [(time, chord)] as
    read_chords_file gives them (same clock as the notes). Slash chords are left alone. Returns the
    times of the notes moved."""
    moved = []
    if not notes or not changes:
        return moved
    ends = [t for t, _c in changes[1:]] + [float("inf")]
    allp = sorted(n.pitch for n in notes)
    for (t0, name), t1 in zip(changes, ends):
        m = CHORD_RE.match(name.strip())
        pc = parse_chord(name)
        if pc is None or (m and m.group(5)):
            continue
        root = pc[0]
        inside = [n for n in notes if t0 - 0.05 <= n.start < t1 - 0.05]
        if not inside or any(n.pitch % 12 == root for n in inside):
            continue
        fifths = [n for n in inside if n.pitch % 12 == (root + 7) % 12]
        if not fifths:
            continue
        near = [n.pitch for n in notes if t0 - 4 <= n.start < t1 + 4 and n not in inside]
        ref = float(np.median(near)) if near else float(np.median(allp))
        for n in fifths:
            cands = [q for q in (n.pitch - 19, n.pitch - 7) if lo <= q <= hi] or \
                [q for q in (n.pitch + 5,) if q <= hi]          # a harmonic is above its note: the root below
            if cands:
                n.pitch = min(cands, key=lambda q: (abs(q - ref), -q))
                moved.append(round(float(n.start), 2))
    return moved


def summary(r: dict) -> str:
    """One line for the run's warnings."""
    s = (f"Rhythm draft: chords {' '.join(r['chords'])} ({r['changes']} changes"
         + (f", from {Path(r['chords_txt']).name}" if r.get("from_file") else
            ", following the bass" if r.get("bass_roots") else "")
         + f"; list in {Path(r.get('chords_txt') or CHORDS_TXT).name}), strumming {r['strum']} → "
         + Path(r["file"]).name)
    return s + "."


TOGETHER = "song_tracks.gp5"


def merge_tracks(base, extras: list) -> list[str]:
    """Add the first track of each song in ``extras`` to ``base`` (same bars: the XML's); returns the
    names of the ones that didn't fit (another number of bars)."""
    skipped = []
    for ex in extras:
        tr = ex.tracks[0]
        if len(tr.measures) != len(base.measureHeaders):
            skipped.append(f"{tr.name} ({len(tr.measures)} bars, not {len(base.measureHeaders)})")
            continue
        k = len(base.tracks)
        tr.song = base
        tr.number = k + 1
        ch = 2 * k if 2 * k < 9 else 2 * k + 2          # MIDI channel 10 (index 9) is the drums
        tr.channel.channel, tr.channel.effectChannel = ch, ch + 1
        for m, h in zip(tr.measures, base.measureHeaders):
            m.header = h
            m.track = tr
        base.tracks.append(tr)
    return skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a result folder (<song>_stems) with guitar.wav / guitar.flac")
    ap.add_argument("--chords", default="auto", help="chord sheet file (cifra.txt) or chord list \"G Cadd9 A C D\" "
                    "(default auto: the major / minor chords heard in the guitar stem)")
    ap.add_argument("--strum", default="auto", help="one bar, 16 slots D/U/x/P/. (or 8 on the 1/8 grid), or words baixo/cima/abafado/passagem; auto = from the stem")
    ap.add_argument("--shift", type=float, default=None, help="EOF lead-in (default: from song_lead<N>s.ogg)")
    ap.add_argument("-o", "--out", help="output .gp5 (default <folder>/guitar_rhythm.gp5)")
    if argv is None:
        try:
            import s2m_config
            argv = s2m_config.cli_argv()
        except Exception:  # noqa: BLE001
            argv = None
    a = ap.parse_args(argv)
    r = run(Path(a.folder), a.chords, a.strum, a.shift, Path(a.out) if a.out else None)
    print(f"Strumming: {r['strum']}  (D down, U up, x muted, P passagem, . none; one bar of 1/16s)")
    print(f"Chords: {' '.join(r['chords'])} — {r['changes']} change(s):")
    print("  " + "  ".join(f"{int((t + r['shift']) // 60)}:{(t + r['shift']) % 60:04.1f} {c}" for t, c in r["timeline"]))
    print(f"(times as in the XML / EOF; the list with bar numbers: {r['chords_txt']})")
    print(f"Guitar Pro: {r['file']}")
    for line in r.get("tracks_lines") or []:
        print(line)
    if r.get("bass_roots"):
        print("Chord changes: every beat, following the bass's root notes (bass.notes.json).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
