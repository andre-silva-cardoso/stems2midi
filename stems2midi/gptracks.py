#!/usr/bin/env python3
"""gptracks — the song's parts together in Guitar Pro, with the lyrics.

* ``song_tracks.gp5`` — bass (bass.gp5, with its part markers), rhythm guitar
  (guitar_rhythm.gp5), lead (guitar.gp5) and the vocals with the **lyrics**
  lined up (vocals.lyrics.json): one note per syllable, at the 1/16 nearest to
  where it is sung, at the sung pitch, the syllable under it. All on the XML /
  EOF bars.
* ``song_tracks.examples.gp5`` — one example of each part (riff, verse,
  chorus…, a marker at each) with all the tracks: write / fix the parts once.
* ``--gp-examples song_tracks.examples.gp5`` (stems2midi, on a result folder)
  — the whole song again from the examples: each part's bars copied wherever
  the part is played (a longer occurrence repeats the example), the vocals and
  lyrics kept from the song, the tempo of each bar kept → ``song_tracks.full.gp5``,
  then taken in like ``--gp`` (bass and rhythm; the lead in its own run).

    gptracks.py "<song>_stems"                              song_tracks(.examples).gp5
    gptracks.py "<song>_stems" --expand song_tracks.examples.gp5
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

TRACKS = "song_tracks.gp5"
EXAMPLES = "song_tracks.examples.gp5"
FULL = "song_tracks.full.gp5"
VOCALS = "Vocals (lyrics)"
VOCAL_WORDS = ("vocal", "voz", "voice", "lyric", "letra", "canto", "singer")
GUITAR_STD = [64, 59, 55, 50, 45, 40]          # GP string 1 (high E) … 6


def is_vocal_name(name: str) -> bool:
    low = str(name or "").lower()
    return any(w in low for w in VOCAL_WORDS)


def _payload(folder: Path) -> dict:
    for nj in ("bass.notes.json", "guitar.notes.json"):
        try:
            return json.loads((folder / nj).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return {}


def _shift(folder: Path, shift: float | None) -> float:
    if shift is not None:
        return float(shift)
    try:
        import stems2midi as s2m
        return float(s2m._sibling("marks").folder_shift(folder, 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


# ── files you may have edited ─────────────────────────────────────────────────
STAMPS = ".gp_written.json"            # {file name: sha1 when this tool wrote it} (shared with bass.gp5)


def _sha1(p: Path) -> str:
    import hashlib
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def _target(folder: Path, name: str, notes: list[str]) -> Path:
    """``name``, unless the file there changed since this tool wrote it (your edits in Guitar Pro /
    TuxGuitar): then "<name> (new).gp5" beside it, and yours stays."""
    p = folder / name
    try:
        stamps = json.loads((folder / STAMPS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamps = {}
    if p.is_file() and stamps.get(name) != _sha1(p):
        k = 1
        while True:             # "(new)" changed by you too (copied in, edited): "(new 2)", …
            q = folder / f"{p.stem} (new{'' if k == 1 else f' {k}'}).gp5"
            if not q.is_file() or stamps.get(q.name) == _sha1(q):
                break
            k += 1
        notes.append(f"{name} was changed after it was written (your edits?) — kept; the new one is {q.name}")
        return q
    return p


def _edited(folder: Path, name: str) -> bool:
    """``name`` exists and was changed after this tool wrote it."""
    p = Path(folder) / name
    if not p.is_file():
        return False
    try:
        stamps = json.loads((Path(folder) / STAMPS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamps = {}
    return stamps.get(name) != _sha1(p)


def _stamp(folder: Path, p: Path) -> None:
    f = folder / STAMPS
    try:
        stamps = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamps = {}
    stamps[p.name] = _sha1(p)
    f.write_text(json.dumps(stamps), encoding="utf-8")


# ── vocals + lyrics ────────────────────────────────────────────────────────────

def _string_fret(m: int) -> tuple[int, int]:
    while m < GUITAR_STD[-1]:
        m += 12
    while m > GUITAR_STD[0] + 20:
        m -= 12
    for k, o in enumerate(GUITAR_STD):           # the highest string that has it within 12 frets
        if 0 <= m - o <= 12:
            return k + 1, m - o
    return 1, max(0, m - GUITAR_STD[0])


def line_texts(song, sylls: list[dict], beat_map, shift: float, meter: int = 4) -> int:
    """Each sung line as a text over the first beat of the bar it starts in, on the rhythm guitar (or the
    bass) — the words in view while writing the guitar (TuxGuitar shows a track's lyrics only with
    that track). Returns the lines placed."""
    import gpexport as gx
    target = next((t for t in song.tracks if "rhythm" in t.name.lower()), None) or song.tracks[0]
    beat_t, downs = gx.bar_grid(beat_map, meter)
    bars = sorted((float(beat_t[i]), b) for i, b in downs.items())
    lines: dict[int, list[dict]] = {}
    for sy in sylls:
        lines.setdefault(int(sy.get("line", 0)), []).append(sy)
    placed = 0
    for _k, ss in sorted(lines.items()):
        ss.sort(key=lambda x: x["t"])
        t = ss[0]["t"] + shift
        bar = max((b for bt, b in bars if bt <= t + 0.05), default=None)
        if bar is None or not 1 <= bar <= len(target.measures):
            continue
        words = ""
        for sy in ss:
            words += ("" if not words else (" " if sy.get("first", True) else "")) + str(sy.get("text", ""))
        beats = target.measures[bar - 1].voices[0].beats
        if beats:
            b0 = beats[0]
            if words not in (b0.text or ""):
                b0.text = (b0.text + " / " if b0.text else "") + words
            placed += 1
    return placed


def lyric_text(sylls: list[dict]) -> str:
    """GP lyrics: words split by spaces, a word's syllables by '-' (one syllable per note)."""
    out = ""
    for k, s in enumerate(sylls):
        txt = re.sub(r"[\s\-]+", "", str(s.get("text", ""))) or "_"
        if k and not s.get("first", True):
            out += "-" + txt
        else:
            out += (" " if out else "") + txt
    return out


def vocal_track(base, sylls: list[dict], beat_map, shift: float, meter: int = 4):
    """A track on ``base``'s bars with one note per syllable (song time ``t`` → XML time + ``shift``),
    and the lyrics bound to it. Returns (track, syllables placed)."""
    import guitarpro as gp
    import gpexport as gx
    beat_t, downs = gx.bar_grid(beat_map, meter)
    bar_beat = {b: i for i, b in downs.items()}
    n_bars = len(base.measureHeaders)
    idx = np.arange(len(beat_t), dtype=float)
    step = float(beat_t[-1] - beat_t[-2]) if len(beat_t) > 1 else 0.5

    def pos16(t):              # XML time → absolute 1/16 counted from the first bar's first beat
        p = float(np.interp(t, beat_t, idx)) if t <= beat_t[-1] else len(beat_t) - 1 + (t - beat_t[-1]) / step
        return int(round((p - bar_beat.get(1, 0)) * 4))
    events = []
    last = -1
    for s in sorted(sylls, key=lambda x: x["t"]):
        a = max(pos16(s["t"] + shift), last + 1)
        if a < 0 or a // (meter * 4) >= n_bars:
            continue
        e = max(a + 1, pos16(float(s.get("end", s["t"] + 0.2)) + shift))
        events.append([a, e, s])
        last = a
    for k in range(len(events) - 1):
        events[k][1] = min(events[k][1], events[k + 1][0])
    track = gp.Track(base, number=len(base.tracks) + 1, name=VOCALS)
    track.strings = [gp.GuitarString(number=i + 1, value=v) for i, v in enumerate(GUITAR_STD)]
    track.channel.instrument = 53                       # voice oohs
    ch = 2 * len(base.tracks)
    ch = ch if ch < 9 else ch + 2
    track.channel.channel, track.channel.effectChannel = ch, ch + 1
    track.measures = []
    bar16 = meter * 4
    by_bar: dict[int, list] = {}
    for a, e, s in events:
        by_bar.setdefault(a // bar16, []).append((a % bar16, min(e - a, bar16 - a % bar16), s))
    placed = []
    for k, header in enumerate(base.measureHeaders):
        m = gp.Measure(track, header)
        track.measures.append(m)
        voice = m.voices[0]
        pos = 0
        for s16, l16, s in by_bar.get(k, []):
            if s16 > pos:
                _rests(voice, header, pos, s16 - pos)
            ln = max(v for v in gx.SIXTEENTHS if v <= max(1, l16))
            value, dotted = gx.SIXTEENTHS[ln]
            beat = gp.Beat(voice, duration=gp.Duration(value=value, isDotted=dotted),
                           start=header.start + s16 * gx.TICKS // 4, status=gp.BeatStatus.normal)
            string, fret = _string_fret(int(s.get("pitch") or 60))
            beat.notes.append(gp.Note(beat, value=fret, string=string, type=gp.NoteType.normal))
            voice.beats.append(beat)
            placed.append(s)
            pos = s16 + ln
        if pos < bar16:
            _rests(voice, header, pos, bar16 - pos)
    base.tracks.append(track)
    base.lyrics = gp.Lyrics(trackChoice=track.number,
                            lines=[gp.LyricLine(startingMeasure=1, lyrics=lyric_text(placed))]
                            + [gp.LyricLine() for _ in range(gp.Lyrics.maxLineCount - 1)])
    return track, len(placed)


def _rests(voice, header, s16: int, l16: int) -> None:
    import guitarpro as gp
    import gpexport as gx
    pos = s16
    for v in gx._split(l16):
        value, dotted = gx.SIXTEENTHS[v]
        voice.beats.append(gp.Beat(voice, duration=gp.Duration(value=value, isDotted=dotted),
                                   start=header.start + pos * gx.TICKS // 4, status=gp.BeatStatus.rest))
        pos += v


# ── all the tracks in one file ─────────────────────────────────────────────────

def song_tracks(folder: str | Path, shift: float | None = None, rhythm_song=None,
                rhythm_from: str | Path | None = None, notes: list[str] | None = None) -> tuple[Path | None, str]:
    """song_tracks.gp5 in ``folder``: bass.gp5 + rhythm + lead + vocals with lyrics (what there is).
    ``rhythm_from``: a tab whose rhythm track is the one to use (the one just taken in). Returns
    (path or None, a note)."""
    import guitarpro as gp
    import rhythm as rh
    import rsexport as rx
    folder = Path(folder)
    bass = folder / "bass.gp5"
    if not bass.is_file():
        return None, ""
    shift = _shift(folder, shift)
    base = gp.parse(str(bass))
    base.tracks = base.tracks[:1]
    extras = []
    if rhythm_from is not None and Path(rhythm_from).is_file() and Path(rhythm_from).suffix.lower() == ".gp5":
        import rhythmimport as ri
        rt, _ld = ri.split_guitars(rhythm_from)
        if rt is not None:
            rs = gp.parse(str(rhythm_from))
            rs.tracks = [rs.tracks[rt["index"]]]
            extras.append(rs)
    elif rhythm_song is not None:
        tmp = folder / ".rhythm_tmp.gp5"
        gp.write(rhythm_song, str(tmp))
        extras.append(gp.parse(str(tmp)))
        tmp.unlink(missing_ok=True)
    elif (folder / "guitar_rhythm.gp5").is_file():
        extras.append(gp.parse(str(folder / "guitar_rhythm.gp5")))
    if (folder / "guitar.gp5").is_file():
        extras.append(gp.parse(str(folder / "guitar.gp5")))
    skipped = rh.merge_tracks(base, extras)
    lyr = folder / "vocals.lyrics.json"
    n_syl = n_lines = 0
    if lyr.is_file():
        try:
            sylls = json.loads(lyr.read_text(encoding="utf-8")).get("syllables") or []
            pl = _payload(folder)
            if sylls and pl.get("beats"):
                _t, n_syl = vocal_track(base, sylls, rx.beat_map_for(pl, shift=shift), shift)
        except (OSError, ValueError) as e:
            skipped.append(f"lyrics ({e})")
    if len(base.tracks) < 2:
        return None, ""
    if lyr.is_file():
        try:
            n_lines = line_texts(base, json.loads(lyr.read_text(encoding="utf-8")).get("syllables") or [],
                                 rx.beat_map_for(_payload(folder), shift=shift), shift)
        except (OSError, ValueError, IndexError):
            n_lines = 0
    out = _target(folder, TRACKS, notes if notes is not None else [])
    gp.write(base, str(out))
    _stamp(folder, out)
    note = " (tracks: " + ", ".join(t.name for t in base.tracks) + ")"
    if n_syl:
        note += f", {n_syl} syllables of the lyrics under the vocals"
    if lyr.is_file() and n_lines:
        note += f", each sung line ({n_lines}) as a text over the {base.tracks[1].name if len(base.tracks) > 2 else 'bass'}"
    if skipped:
        note += "; left out: " + ", ".join(skipped)
    return out, note


# ── one example of each part, all the tracks ──────────────────────────────────

def _bar_no(checked):
    def f(i):
        return checked[i]["bar"] if 0 <= i < len(checked) and "bar" in checked[i] else None
    return f


def structure(folder: Path) -> tuple[list[dict], list[dict]]:
    """(the song's part occurrences, one example per part) as bar numbers (XML / EOF / GP):
    [{name, number, letter, bars}], [{name, letter, bars}]."""
    import structure as st
    pl = _payload(folder)
    segs, checked = pl.get("parts_auto") or [], pl.get("review") or []
    if not segs or not checked:
        return [], []
    no = _bar_no(checked)
    occ = [{"name": s["name"], "number": s.get("number", 1), "letter": s["letter"],
            "bars": [no(i) for i in range(s["b0"], s["b1"]) if no(i) is not None]} for s in segs]
    ex = [{"name": e["name"], "letter": e["letter"],
           "bars": [no(i) for i in range(e["b0"], e["b1"]) if no(i) is not None]}
          for e in st.example_bars(segs, checked)]
    return [o for o in occ if o["bars"]], [e for e in ex if e["bars"]]


def _copy_voices(src_m, dst_m, src_track, dst_track, src_song, dst_song):
    memo = {id(src_m): dst_m, id(src_m.header): dst_m.header, id(src_track): dst_track, id(src_song): dst_song}
    voices = copy.deepcopy(src_m.voices, memo)
    delta = dst_m.header.start - src_m.header.start
    for v in voices:
        v.measure = dst_m
        for b in v.beats:
            b.start = (b.start or 0) + delta
    dst_m.voices = voices


def _tempo_of_bars(song) -> list[int]:
    out, cur = [], int(song.tempo or 120)
    for k in range(len(song.measureHeaders)):
        for t in song.tracks:
            for b in t.measures[k].voices[0].beats[:1]:
                mt = b.effect.mixTableChange
                if mt is not None and mt.tempo is not None and mt.tempo.value and mt.tempo.value > 0:
                    cur = int(mt.tempo.value)
        out.append(cur)
    return out


def _set_tempos(song, tempos: list[int]) -> None:
    import guitarpro as gp
    for t in song.tracks:
        for m in t.measures:
            for v in m.voices:
                for b in v.beats:
                    mt = b.effect.mixTableChange
                    if mt is not None and mt.tempo is not None:
                        mt.tempo = None
    song.tempo = tempos[0] if tempos else song.tempo
    last = song.tempo
    for k, tp in enumerate(tempos):
        if k and tp != last:
            beats = song.tracks[0].measures[k].voices[0].beats
            if beats:
                beats[0].effect.mixTableChange = gp.MixTableChange(tempo=gp.MixTableItem(value=tp, duration=0))
        last = tp


def _tokens(text: str) -> list[tuple[str, bool]]:
    """GP lyrics → [(syllable, starts a word)], one per note."""
    out = []
    for word in text.split():
        for k, syl in enumerate(word.split("-")):
            if syl:
                out.append((syl, k == 0))
    return out


def examples_lyrics(song, bars: list[int]):
    """The song's lyrics cut to ``bars`` (in that order): the syllables of the vocal notes there."""
    import guitarpro as gp
    lyr = song.lyrics
    k = int(getattr(lyr, "trackChoice", 0) or 0)
    if not (1 <= k <= len(song.tracks)) or not lyr.lines or not (lyr.lines[0].lyrics or "").strip():
        return gp.Lyrics()
    toks = _tokens(lyr.lines[0].lyrics)
    track = song.tracks[k - 1]
    idx, where = 0, {}
    for b, m in enumerate(track.measures, start=1):         # which syllables each bar sings
        for beat in m.voices[0].beats:
            if beat.notes and beat.status != gp.BeatStatus.rest:
                if idx < len(toks):
                    where.setdefault(b, []).append(idx)
                idx += 1
    text, prev = "", None
    for b in bars:
        for i in where.get(b, []):
            syl, start = toks[i]
            text += ("-" if prev == i - 1 and not start else (" " if text else "")) + syl
            prev = i
        prev = None if not where.get(b) else prev
    return gp.Lyrics(trackChoice=k, lines=[gp.LyricLine(startingMeasure=1, lyrics=text)]
                     + [gp.LyricLine() for _ in range(gp.Lyrics.maxLineCount - 1)])


PARTS_TAG = "stems2midi parts: "


def parts_notice(d: dict, width: int = 200) -> list[str]:
    """``d`` as Guitar Pro notice lines (a line holds 255 bytes at most): "stems2midi parts 1/3: …"."""
    text = json.dumps(d, separators=(",", ":"))             # ASCII (json escapes the rest)
    chunks = [text[i:i + width] for i in range(0, len(text), width)] or [""]
    return [f"{PARTS_TAG.rstrip(': ')} {k + 1}/{len(chunks)}: {c}" for k, c in enumerate(chunks)]


def parts_in(song) -> tuple[list[dict], list[dict]]:
    """The parts stored in an examples file's notes (see :func:`examples`), or ([], [])."""
    pieces = {}
    for line in list(getattr(song, "notice", None) or []):
        m = re.match(r"^stems2midi parts (\d+)/(\d+): (.*)$", str(line or ""), re.S)
        if m:
            pieces[int(m.group(1))] = (int(m.group(2)), m.group(3))
    if not pieces:
        return [], []
    n = next(iter(pieces.values()))[0]
    if sorted(pieces) != list(range(1, n + 1)):
        return [], []
    try:
        d = json.loads("".join(pieces[k][1] for k in range(1, n + 1)))
    except ValueError:
        return [], []
    return list(d.get("occ") or []), list(d.get("ex") or [])


def _part_name(title: str) -> str:
    """"verse 2 (A)" → "verse"."""
    return re.sub(r"\s+\d+$", "", re.sub(r"\s*\([A-Z]\)$", "", str(title or "").strip())).strip().lower()


def parts_from_markers(song_gp: Path) -> tuple[list[dict], list[dict]]:
    """The song's parts from the markers of a whole-song file: a marker starts a part, which runs to the
    next one; the same name (numbers and letters aside) is the same music. ([], []) without markers."""
    import guitarpro as gp
    if not Path(song_gp).is_file():
        return [], []
    s = gp.parse(str(song_gp))
    marks = [(k + 1, _part_name(h.marker.title)) for k, h in enumerate(s.measureHeaders)
             if h.marker and _part_name(h.marker.title)]
    if not marks:
        return [], []
    letters: dict[str, str] = {}
    occ = []
    for j, (b, name) in enumerate(marks):
        end = marks[j + 1][0] if j + 1 < len(marks) else len(s.measureHeaders) + 1
        letter = letters.setdefault(name, chr(ord("A") + len(letters)))
        occ.append({"name": name, "number": sum(1 for o in occ if o["name"] == name) + 1, "letter": letter,
                    "bars": list(range(b, end))})
    ex = [{"name": n, "letter": L, "bars": next(o["bars"] for o in occ if o["letter"] == L)} for n, L in letters.items()]
    return occ, ex


def examples(folder: str | Path, full: Path | None = None,
             notes: list[str] | None = None) -> tuple[Path | None, str]:
    """song_tracks.examples.gp5: the bars of one example of each part, from song_tracks.gp5 (or
    ``full``), each starting at a marker with the part's name."""
    import guitarpro as gp
    folder = Path(folder)
    full = Path(full) if full else folder / TRACKS
    occ_all, ex = [], []
    if _edited(folder, TRACKS):                  # your song_tracks.gp5: its markers are the song's parts
        occ_all, ex = parts_from_markers(folder / TRACKS)
    if not occ_all:
        occ_all, ex = structure(folder)
    if not full.is_file() or not ex:
        return None, ""
    src = gp.parse(str(full))
    dst = gp.parse(str(full))                  # same tracks / channels; bars replaced below
    tempos_src = _tempo_of_bars(src)
    picks = [(e["name"], b) for e in ex for b in e["bars"] if 1 <= b <= len(src.measureHeaders)]
    headers = []
    start = src.measureHeaders[0].start
    for k, (name, b) in enumerate(picks):
        h0 = src.measureHeaders[b - 1]
        h = copy.copy(h0)
        h.number, h.start = k + 1, start
        h.marker = gp.Marker(title=name) if k == 0 or picks[k - 1][0] != name else None
        start += h0.length
        headers.append(h)
    dst.measureHeaders = headers
    for ts, td in zip(src.tracks, dst.tracks):
        td.measures = []
        for (name, b), h in zip(picks, headers):
            m = gp.Measure(td, h)
            _copy_voices(ts.measures[b - 1], m, ts, td, src, dst)
            td.measures.append(m)
    _set_tempos(dst, [tempos_src[b - 1] for _n, b in picks])
    dst.lyrics = examples_lyrics(src, [b for _n, b in picks])   # the words sung in these bars
    # the song's parts as they were when these examples were cut, inside the file (its notes / comments):
    # --gp-examples places the examples by them, even if a later run finds the parts differently
    dst.notice = parts_notice({"occ": occ_all, "ex": ex})
    out = _target(folder, EXAMPLES, notes if notes is not None else [])
    gp.write(dst, str(out))
    _stamp(folder, out)
    return out, " (" + ", ".join(f"{e['name']} {len(e['bars'])} bars" for e in ex) + ")"


def expand(folder: str | Path, examples_gp: str | Path, out_name: str = FULL) -> tuple[Path, str]:
    """song_tracks.full.gp5: the song from the examples — each part's example bars wherever the part
    is played (repeated to fill a longer occurrence), the rest of the song (lead-in, bars between
    parts), the vocals / lyrics and each bar's tempo kept from song_tracks.gp5 (or bass.gp5)."""
    import guitarpro as gp
    folder = Path(folder)
    exs = gp.parse(str(examples_gp))
    occ, ex = parts_in(exs)
    source = "as when the examples were made" if occ else ""
    if not occ:                                  # your markers in song_tracks.gp5 (same name = same music)
        occ, ex = parts_from_markers(folder / TRACKS)
        source = "from the markers in song_tracks.gp5" if occ else ""
    if not occ:
        occ, ex = structure(folder)
        source = "the parts found in this transcription" if occ else ""
    if not occ:
        raise ValueError("no song parts in this folder's transcription (bass.notes.json: parts_auto) — "
                         "run the song again with the review on")
    base_path = folder / TRACKS if (folder / TRACKS).is_file() else folder / "bass.gp5"
    if not base_path.is_file():
        raise ValueError("no song_tracks.gp5 / bass.gp5 in the folder")
    base = gp.parse(str(base_path))
    tempos = _tempo_of_bars(base)
    # the examples file's parts: a marker starts one; its bars run to the next marker
    marks = [(k, (h.marker.title or "").strip()) for k, h in enumerate(exs.measureHeaders) if h.marker]
    parts: dict[str, list[int]] = {}
    for j, (k, name) in enumerate(marks):
        end = marks[j + 1][0] if j + 1 < len(marks) else len(exs.measureHeaders)
        parts[re.sub(r"\s+\d+$", "", re.sub(r"\s*\([A-Z]\)$", "", name)).lower()] = list(range(k, end))
    by_letter = {e["letter"]: parts.get(e["name"].lower()) for e in ex}
    names_by_letter = {}
    for o in occ:                              # a part renamed in the examples: matched by any of its names
        names_by_letter.setdefault(o["letter"], set()).add(o["name"].lower())
    for letter, nms in names_by_letter.items():
        if not by_letter.get(letter):
            by_letter[letter] = next((parts[n] for n in nms if n in parts), None)
    missing = sorted({o["name"] for o in occ if not by_letter.get(o["letter"])})
    used = {n for L, nms in names_by_letter.items() if by_letter.get(L) for n in nms} | \
        {e["name"].lower() for e in ex if by_letter.get(e["letter"])}
    unused = sorted(n for n in parts if n not in used)
    names = {t.name: t for t in base.tracks}
    for te in exs.tracks:
        if is_vocal_name(te.name):
            continue                           # the vocals / lyrics stay the song's own
        tb = names.get(te.name)
        if tb is None:                         # a track added in the examples: an empty one in the song
            tb = gp.Track(base, number=len(base.tracks) + 1, name=te.name)
            tb.strings = [gp.GuitarString(number=s.number, value=s.value) for s in te.strings]
            tb.channel.instrument = te.channel.instrument
            ch = 2 * len(base.tracks)
            tb.channel.channel, tb.channel.effectChannel = (ch if ch < 9 else ch + 2), (ch if ch < 9 else ch + 2) + 1
            tb.measures = [gp.Measure(tb, h) for h in base.measureHeaders]
            for m in tb.measures:
                _rests(m.voices[0], m.header, 0, 16)
            base.tracks.append(tb)
            names[te.name] = tb
        for o in occ:
            src_bars = by_letter.get(o["letter"])
            if not src_bars:
                continue
            for j, b in enumerate(o["bars"]):
                if 1 <= b <= len(base.measureHeaders):
                    k = src_bars[j % len(src_bars)]
                    _copy_voices(te.measures[k], tb.measures[b - 1], te, tb, exs, base)
    _set_tempos(base, tempos)
    out = folder / out_name
    gp.write(base, str(out))
    note = (f"{len(occ)} part(s) filled from {Path(examples_gp).name}"
            + f" (the song's parts {source})")
    if missing:
        note += "; no example for " + ", ".join(missing) + " (left as they were)"
    if unused:
        note += "; examples not in the song's parts: " + ", ".join(unused) + " (not placed)"
    return out, note


def write_all(folder: str | Path, shift: float | None = None, rhythm_song=None,
              rhythm_from: str | Path | None = None) -> list[str]:
    """song_tracks.gp5 + song_tracks.examples.gp5 (files you changed are kept: the new ones are
    "… (new).gp5"); lines for the log. Never raises."""
    lines: list[str] = []
    kept: list[str] = []
    try:
        p, note = song_tracks(folder, shift, rhythm_song, rhythm_from, kept)
        if p is not None:
            lines.append(f"All parts together: {p.name}{note}")
            q, n2 = examples(folder, p, kept)
            if q is not None:
                lines.append(f"One example of each part, all tracks: {q.name}{n2} — fix them, then "
                             f'stems2midi.bat <folder> --gp-examples "{q.name}"')
    except Exception as e:  # noqa: BLE001 — an extra
        lines.append(f"song_tracks.gp5 not written: {e}")
    return lines + kept


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a result folder (<song>_stems) with bass.gp5")
    ap.add_argument("--expand", metavar="EXAMPLES.gp5", help="the whole song from an examples file → song_tracks.full.gp5")
    ap.add_argument("--shift", type=float, default=None, help="EOF lead-in (default: from song_lead<N>s.ogg)")
    a = ap.parse_args(argv)
    if a.expand:
        out, note = expand(a.folder, a.expand)
        print(f"{out}: {note}")
        return 0
    for line in write_all(a.folder, a.shift):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
