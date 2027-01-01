#!/usr/bin/env python3
"""rhythmimport — a Rocksmith Rhythm arrangement (chords) from a Guitar Pro tab.

The Lead arrangement keeps one note at a time; a rhythm guitar is chords. This
takes the tab's rhythm track as FeedBack's own Guitar Pro → Rocksmith writer
(``gp2rs``) turns it into XML — chord shapes with their names (chord
templates), chords and single notes, strum direction, muted strums, hand
shapes, anchors — and moves every time in it onto the song: the tab's
strums are lined up with the attacks of the guitar stem the same way
``--notes-from`` lines up a bass tab (one tempo ratio + offset, or note by note
when the band's tempo drifts), and the whole XML follows that time map.

    stems2midi.bat song.mp3 --gp song.gp5                    bass + lead + rhythm from one tab
    stems2midi.bat "<song>_stems" --rhythm-notes-from song.gp5 [--rhythm-track 2]

Writes ``rhythm_RS2.xml`` (arrangement "Rhythm"); the DLC Builder project and the
FeedBack package pick it up.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RHYTHM_XML = "rhythm_RS2.xml"
RHYTHM2_XML = "rhythm2_RS2.xml"      # --rhythm-shapes both: the alternate Rhythm (smaller up strums)
RHYTHM_BONUS_XML = "rhythm_bonus_RS2.xml"   # a second tab (--gp-examples-bonus): a Bonus Rhythm arrangement
RHYTHM_WORDS = ("rhythm", "ritmo", "ritmica", "rítmica", "acoustic", "acustic", "acústic", "chord", "acorde",
                "strum", "base", "violão", "violao", "nylon")
CHORDY = 0.3            # a guitar track with this share of chords (≥ 3 notes) is a rhythm part
TIME_ATTRS = ("time", "startTime", "endTime")


def _ni():
    import notesimport
    return notesimport


def track_xml(path: str | Path, index: int, arrangement: str = "Rhythm") -> str:
    """The track as FeedBack's Guitar Pro → Rocksmith writer gives it (file time, repeats expanded)."""
    import tempfile
    ni = _ni()
    path = Path(path)
    if path.suffix.lower() in (".gpx", ".gp"):
        gx = ni._gp2rs_gpx()
        with tempfile.TemporaryDirectory() as tmp:
            files = gx.convert_file(str(path), tmp, [index], 0.0, {index: arrangement})
            if not files:
                raise ValueError(f"{path.name}: track {index + 1} gave no notes")
            return Path(files[0]).read_text(encoding="utf-8")
    gp2rs, _ = ni._gp2rs()
    import guitarpro
    strokes: dict[str, str] = {}
    orig = gp2rs.RsChord

    def chord(*a, **k):             # gp2rs writes every strum "down": keep the tab's stroke arrows
        c = orig(*a, **k)
        beat = sys._getframe(1).f_locals.get("beat")
        st = getattr(getattr(beat, "effect", None), "stroke", None)
        d = getattr(st, "direction", None)
        if d == guitarpro.BeatStrokeDirection.up:
            strokes[f"{c.time:.3f}"] = "up"
        return c
    gp2rs.RsChord = chord
    try:
        text = gp2rs.convert_track(ni._parse_gp(path), index, 0.0, arrangement)
    finally:
        gp2rs.RsChord = orig
    if strokes:
        root = ET.fromstring(text.encode("utf-8"))
        for c in root.iter("chord"):
            if strokes.get(c.get("time")) == "up":
                c.set("strum", "up")
        text = ET.tostring(root, encoding="unicode")
    return text


def _level(root: ET.Element) -> ET.Element:
    levels = list(root.iter("level"))
    if not levels:
        raise ValueError("no notes")
    return max(levels, key=lambda l: len(l.findall("notes/note")) + len(l.findall("chords/chord")))


def chord_share(xml_text: str) -> float:
    """Share of the strums / notes that are chords of 3+ strings."""
    lv = _level(ET.fromstring(xml_text.encode("utf-8")))
    ch = [c for c in lv.findall("chords/chord") if len(c.findall("chordNote")) >= 3]
    n = len(lv.findall("notes/note")) + len(lv.findall("chords/chord"))
    return len(ch) / max(1, n)


def guitar_tracks(path: str | Path) -> list[dict]:
    ni = _ni()
    import gptracks
    return [t for t in ni.gp_tracks(path) if t["notes"] and not t["is_bass"] and not t.get("drums")
            and 6 <= int(t.get("strings") or 0) <= 8 and not ni._is_bass_name(t["name"])
            and not gptracks.is_vocal_name(t["name"])]


def split_guitars(path: str | Path, rhythm_track=None, lead_track=None) -> tuple[dict | None, dict | None]:
    """(rhythm track, lead track) of a tab with several instruments. Asked-for tracks win; else a name
    with rhythm / acoustic / chord … is the rhythm and lead / solo the lead; else the guitar
    track with the most chords is the rhythm (when ≥ 30 % of its strums are chords) and another
    one the lead."""
    ni = _ni()
    tracks = ni.gp_tracks(path)
    gtr = guitar_tracks(path)
    rh = ni.pick_track(tracks, rhythm_track) if rhythm_track not in (None, "") else None
    ld = ni.pick_track(tracks, lead_track) if lead_track not in (None, "") else None
    if rh is None:
        named = [t for t in gtr if any(w in t["name"].lower() for w in RHYTHM_WORDS) and t is not ld]
        if named:
            rh = named[0]
        else:
            share = {}
            for t in gtr:
                if ld is not None and t["index"] == ld["index"]:
                    continue
                if any(w in t["name"].lower() for w in ni._LEAD_WORDS) and len(gtr) > 1:
                    continue
                try:
                    share[t["index"]] = chord_share(track_xml(path, t["index"]))
                except Exception:  # noqa: BLE001
                    share[t["index"]] = 0.0
            if share:
                best = max(share, key=share.get)
                if share[best] >= CHORDY:
                    rh = next(t for t in gtr if t["index"] == best)
    if ld is None:
        rest = [t for t in gtr if rh is None or t["index"] != rh["index"]]
        if rest:
            ld = ni.pick_guitar_track(rest)
    return rh, ld


def _events(root: ET.Element, opens: list[int], capo: int) -> list[tuple[float, float, int, ET.Element]]:
    """(time, sustain, pitch for the lining up, element) of every strum / note; muted ones pitch 0."""
    lv = _level(root)
    out = []
    for n in lv.findall("notes/note"):
        s, f = int(n.get("string", 0)), int(n.get("fret", 0))
        p = 0 if n.get("mute") == "1" or not 0 <= s < len(opens) else opens[s] + capo + f
        out.append((float(n.get("time")), float(n.get("sustain") or 0), p, n))
    for c in lv.findall("chords/chord"):
        cn = [x for x in c.findall("chordNote") if x.get("mute") != "1"]
        if cn:
            low = min(cn, key=lambda x: int(x.get("string", 0)))      # the chord's lowest string
            s = int(low.get("string", 0))
            p = opens[s] + capo + int(low.get("fret", 0)) if 0 <= s < len(opens) else 0
            sus = max(float(x.get("sustain") or 0) for x in cn)
        else:
            p, sus = 0, 0.0
        out.append((float(c.get("time")), sus, p, c))
    out.sort(key=lambda e: e[0])
    return out


def time_map(src_t, dst_t):
    """A monotonic piecewise-linear map file time → song time through the matched pairs, carried on
    beyond them at the tempo of the first / last few seconds."""
    a = np.asarray(src_t, float)
    b = np.asarray(dst_t, float)
    o = np.argsort(a)
    a, b = a[o], b[o]
    keep = np.concatenate([[True], np.diff(a) > 1e-4])
    a, b = a[keep], np.maximum.accumulate(b[keep])
    if len(a) < 2:
        off = float(b[0] - a[0]) if len(a) else 0.0
        return lambda t: np.asarray(t, float) + off

    def slope(xa, xb):
        if len(xa) < 2 or xa[-1] - xa[0] < 1e-3:
            return 1.0
        k = float(np.polyfit(xa, xb, 1)[0])
        return k if 0.25 < k < 4 else 1.0
    n = min(8, len(a))
    k0, k1 = slope(a[:n], b[:n]), slope(a[-n:], b[-n:])

    def f(t):
        t = np.asarray(t, float)
        y = np.interp(t, a, b)
        y = np.where(t < a[0], b[0] + (t - a[0]) * k0, y)
        return np.where(t > a[-1], b[-1] + (t - a[-1]) * k1, y)
    return f


def retime(root: ET.Element, f, move: float = 0.0) -> None:
    """Every time in the XML through ``f`` (+ ``move``); sustains follow their note's end."""
    for el in root.iter():
        t0 = el.get("time")
        if el.get("sustain") is not None and t0 is not None:
            s = float(el.get("sustain") or 0)
            if s > 0:
                el.set("sustain", f"{max(0.0, float(f(float(t0) + s)) - float(f(float(t0)))):.3f}")
        for k in TIME_ATTRS:
            v = el.get(k)
            if v is not None:
                try:
                    el.set(k, f"{max(0.0, float(f(float(v))) + move):.3f}")
                except ValueError:
                    pass


def chord_props(root: ET.Element) -> dict:
    """arrangementProperties for a rhythm guitar (what the chart actually has)."""
    tpl = root.findall("chordTemplates/chordTemplate")
    frets = [[int(t.get(f"fret{i}", -1)) for i in range(6)] for t in tpl]
    lv_notes = list(root.iter("chordNote")) + list(root.iter("note"))

    def has(attr, val="1"):
        return "1" if any(n.get(attr) == val for n in lv_notes) else "0"
    opn = any(0 in [x for x in fr if x >= 0] for fr in frets)
    barre = any(sum(1 for x in fr if x > 0 and x == min(y for y in fr if y > 0)) >= 3 for fr in frets
                if any(x > 0 for x in fr))
    power = any(len([x for x in fr if x >= 0]) == 2 or
                (len([x for x in fr if x >= 0]) == 3 and fr.count(-1) == 3) for fr in frets)
    tun = root.find("tuning")
    std = tun is None or not any(int(tun.get(f"string{i}", 0)) for i in range(6))
    return {
        "represent": "1", "bonusArr": "0", "standardTuning": "1" if std else "0", "nonStandardChords": "0",
        "barreChords": "1" if barre else "0", "powerChords": "1" if power else "0", "dropDPower": "0",
        "openChords": "1" if opn else "0", "fingerPicking": "0", "pickDirection": "0",
        "doubleStops": "0", "palmMutes": has("palmMute"), "harmonics": has("harmonic"),
        "pinchHarmonics": has("harmonicPinch"), "hopo": "1" if has("hammerOn") == "1" or has("pullOff") == "1" else "0",
        "tremolo": has("tremolo"), "slides": "1" if any(int(n.get("slideTo", -1) or -1) >= 0 for n in lv_notes) else "0",
        "unpitchedSlides": "1" if any(int(n.get("slideUnpitchTo", -1) or -1) >= 0 for n in lv_notes) else "0",
        "bends": "1" if any(float(n.get("bend", 0) or 0) > 0 for n in lv_notes) else "0", "tapping": has("tap"),
        "vibrato": "1" if any(n.get("vibrato") not in (None, "0") for n in lv_notes) else "0",
        "fretHandMutes": has("mute"), "slapPop": "0", "twoFingerPicking": "0", "fifthsAndOctaves": "0",
        "syncopation": "0", "bassPick": "0",
        "sustain": "1" if any(float(n.get("sustain", 0) or 0) > 0 for n in lv_notes) else "0",
        "pathLead": "0", "pathRhythm": "1", "pathBass": "0",
    }


def _playable(lv: ET.Element) -> list[ET.Element]:
    return list(lv.findall("chords/chord")) + list(lv.findall("notes/note"))


def _drop(lv: ET.Element, el: ET.Element) -> None:
    for parent in (lv.find("chords"), lv.find("notes")):
        if parent is not None and el in list(parent):
            parent.remove(el)
            parent.set("count", str(len(parent)))
            return


def drop_silent(root: ET.Element, y: np.ndarray, sr: int, move: float, gate_db: float = -40.0) -> int:
    """Strums / notes where the guitar stem is silent (the tab goes on past the recording, or a bar
    the guitar rests in) or after the end of the audio. ``move``: XML time − stem time."""
    import librosa
    hop = 512
    rms = librosa.feature.rms(y=np.asarray(y, np.float32), frame_length=2048, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms + 1e-10, ref=float(rms.max()) + 1e-10)
    fs = hop / sr
    dur = len(y) / sr
    lv = _level(root)
    gone = 0
    for el in _playable(lv):
        t = float(el.get("time")) - move
        a, z = max(0, int((t - 0.03) / fs)), int((t + 0.25) / fs) + 1
        if t >= dur - 0.05 or t < 0 or z <= a or a >= len(db) or float(db[a:z].max()) < gate_db:
            _drop(lv, el)
            gone += 1
    return gone


def fit_timeline(root: ET.Element) -> dict:
    """See :func:`_fit_top`; then every other difficulty level the tab has (Guitar Pro → Rocksmith can
    write several) is cut to the same span, so no level has notes in COUNT or after the ending."""
    out = _fit_top(root)
    top = _level(root)
    pis = root.findall("phraseIterations/phraseIteration")
    t1 = float(pis[1].get("time")) if len(pis) >= 2 else None
    ng = [float(x.get("startTime")) for x in root.findall("sections/section")
          if (x.get("name") or "").lower() == "noguitar"]
    tn = ng[-1] if ng else None
    for lv in root.iter("level"):
        if lv is top:
            continue
        for e in _playable(lv):
            t = float(e.get("time"))
            if (t1 is not None and t < t1 - 0.001) or (tn is not None and t >= tn - 0.001):
                _drop(lv, e)
                out["dropped"] += 1
        hs = lv.find("handShapes")
        if hs is not None and t1 is not None:
            for h in list(hs):
                if float(h.get("startTime")) < t1 - 0.001:
                    hs.remove(h)
            hs.set("count", str(len(hs)))
    return out


def fix_barres(root: ET.Element) -> int:
    """DLC Builder: "barre over open strings" — a finger laid over several strings with an open string
    between them (a chord diagram's fingering that doesn't fit the shape played). Such fingerings are
    cleared (Rocksmith then shows the shape without finger numbers). Returns how many."""
    fixed = 0
    for t in root.findall("chordTemplates/chordTemplate"):
        fr = _frets(t)
        fi = [int(t.get(f"finger{i}", -1)) for i in range(6)]
        bad = False
        for f in {x for x in fi if x > 0}:
            on = [i for i, x in enumerate(fi) if x == f]
            if len(on) >= 2 and any(fr[i] == 0 for i in range(min(on), max(on) + 1)):
                bad = True
        if bad:
            for i in range(6):
                t.set(f"finger{i}", "-1")
            fixed += 1
    return fixed


def _fit_top(root: ET.Element) -> dict:
    """The phrases / sections borrowed from the bass around this arrangement's notes: the first phrase
    (COUNT) must be empty — the next one starts at the bar of the first strum — and the closing
    "noguitar" section / END phrase come after the last one (else what is left after them goes).
    Notes after the song's end go."""
    lv = _level(root)
    out = {"moved_start": None, "moved_end": None, "dropped": 0}
    ev = sorted(_playable(lv), key=lambda e: float(e.get("time")))
    if not ev:
        return out
    try:
        song_end = float(root.findtext("songLength") or 0) or None
    except ValueError:
        song_end = None
    downs = [float(e.get("time")) for e in root.iter("ebeat") if int(e.get("measure", -1)) >= 0]
    beats = [float(e.get("time")) for e in root.iter("ebeat")]
    pis = root.findall("phraseIterations/phraseIteration")
    secs = root.findall("sections/section")

    def move(old: float, new: float):
        for el, k in [(x, "time") for x in pis] + [(x, "startTime") for x in secs]:
            if abs(float(el.get(k)) - old) < 0.002:
                el.set(k, f"{new:.3f}")
    if len(pis) >= 2:
        t0, t1 = float(pis[0].get("time")), float(pis[1].get("time"))
        first = float(ev[0].get("time"))
        if first < t1 - 1e-6:
            # the part starts on the bar of the first strum; strums before the first bar after COUNT's
            # start (the count-in itself) go
            starts = [d for d in downs if t0 + 0.05 < d <= t1 + 0.001] or \
                [b for b in beats if t0 + 0.05 < b <= t1 + 0.001] or [t1]
            on = [d for d in starts if d <= first + 0.001]
            new = on[-1] if on else starts[0]
            if new < t1 - 0.001:
                move(t1, new)
                out["moved_start"] = round(new, 3)
            for e in ev:                                  # what still sits in COUNT goes …
                t = float(e.get("time"))
                if new - 0.05 <= t < new:                 # … but a strum a hair before the bar line is on it
                    for el in [e] + e.findall("chordNote"):
                        el.set("time", f"{new:.3f}")
                elif t < new - 0.001:
                    _drop(lv, e)
                    out["dropped"] += 1
    ev = sorted(_playable(lv), key=lambda e: float(e.get("time")))
    if song_end:
        for e in ev:
            if float(e.get("time")) >= song_end - 0.05:
                _drop(lv, e)
                out["dropped"] += 1
        ev = sorted(_playable(lv), key=lambda e: float(e.get("time")))
    ng = [x for x in secs if (x.get("name") or "").lower() == "noguitar"]
    if ng and ev:
        tn = float(ng[-1].get("startTime"))
        last = ev[-1]
        sus = max([float(x.get("sustain") or 0) for x in last.findall("chordNote")]
                  + [float(last.get("sustain") or 0)])
        te = float(last.get("time")) + max(sus, 0.1)
        if te > tn - 0.001:
            later = [d for d in beats if d >= te + 0.05 and (song_end is None or d < song_end - 0.3)]
            if later:
                move(tn, later[0])
                out["moved_end"] = round(later[0], 3)
            else:
                for e in ev:
                    if float(e.get("time")) >= tn - 0.001:
                        _drop(lv, e)
                        out["dropped"] += 1
    return out


def strum_sustains(root: ET.Element, ring: float = 0.6) -> None:
    """Strummed chords: no sustain tail when the next strum comes within ``ring`` s (the hand shape
    shows the chord), the same chord again → highDensity (Rocksmith draws it smaller)."""
    lv = _level(root)
    chords = sorted(lv.findall("chords/chord"), key=lambda c: float(c.get("time")))
    for k, c in enumerate(chords):
        t = float(c.get("time"))
        nxt = float(chords[k + 1].get("time")) if k + 1 < len(chords) else None
        if nxt is not None and nxt - t < ring:
            for x in c.findall("chordNote"):
                x.set("sustain", "0.000")
        prev = chords[k - 1] if k else None
        c.set("highDensity", "1" if prev is not None and prev.get("chordId") == c.get("chordId")
              and t - float(prev.get("time")) < 1.0 else "0")


SHAPES = ("both", "up3", "full", "top3")
TOP_STRINGS = 3


def _muted(c: ET.Element) -> bool:
    cn = c.findall("chordNote")
    return c.get("fretHandMute") == "1" or (bool(cn) and all(x.get("mute") == "1" for x in cn))


def shape_strums(root: ET.Element, mode: str = "up3", top: int = TOP_STRINGS) -> int:
    """Smaller shapes where the hand doesn't hit every string: ``up3`` — up strums and muted strums on
    the top three strings of the shape (an up strum sounds the high strings; Rocksmith listens for
    every string of the chord), ``top3`` — every strum, as DjPavs charts fast electric strumming
    (Meredith Brooks "Bitch": 302 of 357 strums of the 1/16 part on three strings), ``full`` — the
    tab's shapes. The chord keeps its name. Returns how many strums changed."""
    if mode not in SHAPES or mode == "full":
        return 0
    tpls = root.find("chordTemplates")
    if tpls is None:
        return 0
    lst = list(tpls)

    def frets_of(t):
        return [int(t.get(f"fret{i}", -1)) for i in range(6)]
    index = {(tuple(frets_of(t)), t.get("chordName") or ""): i for i, t in enumerate(lst)}
    changed = 0
    for c in _level(root).findall("chords/chord"):
        muted = _muted(c)
        if mode == "up3" and not (c.get("strum") == "up" or muted):
            continue
        cid = int(c.get("chordId", 0))
        if not 0 <= cid < len(lst):
            continue
        fr = frets_of(lst[cid])
        played = [i for i, f in enumerate(fr) if f >= 0]
        if len(played) <= top:
            continue
        keep = set(played[-top:])
        new = [f if i in keep else -1 for i, f in enumerate(fr)]
        key = (tuple(new), lst[cid].get("chordName") or "")
        if key not in index:
            t = ET.fromstring(ET.tostring(lst[cid]))
            for i in range(6):
                if i not in keep:
                    t.set(f"fret{i}", "-1")
                    t.set(f"finger{i}", "-1")
            tpls.append(t)
            lst.append(t)
            index[key] = len(lst) - 1
        c.set("chordId", str(index[key]))
        for x in c.findall("chordNote"):
            if int(x.get("string", -1)) not in keep:
                c.remove(x)
        changed += 1
    tpls.set("count", str(len(lst)))
    return changed


def repeat_chords(root: ET.Element) -> int:
    """As charters write strumming: the chord's notes on the first strum of each hand shape (and on a
    strum that rings or is palm-muted, or that changes to another shape); the strums after it are bare chords (Rocksmith draws them as
    the shape's frame). A muted strum is a ``fretHandMute`` chord. Returns the bare ones."""
    lv = _level(root)
    shapes = [(float(h.get("startTime")), float(h.get("endTime"))) for h in lv.findall("handShapes/handShape")]
    starts = {round(a, 3) for a, _z in shapes}
    bare = 0
    prev = None
    frets = {str(i): _frets(t) for i, t in enumerate(root.findall("chordTemplates/chordTemplate"))}
    for c in lv.findall("chords/chord"):
        cn = c.findall("chordNote")
        if _muted(c):
            c.set("fretHandMute", "1")
        first = round(float(c.get("time")), 3) in starts
        cur = frets.get(c.get("chordId"))
        # another shape on the strings both play (e string 2 ↔ 3): its notes shown, or it looks the same
        changed = prev is not None and cur is not None and not _muted(c) and \
            any(x >= 0 and y >= 0 and x != y for x, y in zip(cur, prev))
        if cur is not None and not _muted(c):
            prev = cur
        keep = first or changed or any(float(x.get("sustain") or 0) > 0 or x.get("palmMute") == "1" or x.get("accent") == "1"
                            or int(x.get("slideTo", -1) or -1) >= 0 for x in cn)
        if cn and not keep:
            for x in cn:
                c.remove(x)
            bare += 1
    return bare


STD6 = [40, 45, 50, 55, 59, 64]


def _frets(t: ET.Element) -> list[int]:
    return [int(t.get(f"fret{i}", -1)) for i in range(6)]


def chord_name_of(frets: list[int], opens: list[int]) -> str | None:
    """"G", "Gmaj7", "C/G"… for a played shape (the bass note first as the root), or None."""
    import rhythm as rh
    notes = [opens[i] + f for i, f in enumerate(frets) if f >= 0 and i < len(opens)]
    if len(notes) < 2:
        return None
    pcs = {n % 12 for n in notes}
    bass = min(notes) % 12
    order = [bass] + sorted(pcs - {bass})
    prefer = ("", "m", "7", "m7", "maj7", "5", "sus2", "sus4", "add9", "6", "m6", "9", "dim", "aug")
    for r in order:
        for q in prefer:
            if {(r + iv) % 12 for iv in rh.QUALITY[q]} == pcs:
                name = rh.NAMES[r] + q
                return name if r == bass else f"{name}/{rh.NAMES[bass]}"
    return None


def drop_partial_mutes(root: ET.Element) -> int:
    """A chord with some strings muted (a dead note in the tab: "32003x") and the others played:
    DLC Builder — "muted string on non-muted chord". Those strings are left out (not played), the
    chord gets the shape without them. Returns how many chords."""
    tpls = root.find("chordTemplates")
    if tpls is None:
        return 0
    lst = list(tpls)
    index = {(tuple(_frets(t)), t.get("chordName") or ""): i for i, t in enumerate(lst)}
    done = 0
    for lv in root.iter("level"):
        for c in lv.findall("chords/chord"):
            cn = c.findall("chordNote")
            dead = [x for x in cn if x.get("mute") == "1"]
            if not dead or len(dead) == len(cn):
                continue
            gone = {int(x.get("string", -1)) for x in dead}
            for x in dead:
                c.remove(x)
            cid = int(c.get("chordId", 0))
            if 0 <= cid < len(lst):
                fr = [(-1 if i in gone else f) for i, f in enumerate(_frets(lst[cid]))]
                key = (tuple(fr), "")
                if key not in index:
                    t = ET.fromstring(ET.tostring(lst[cid]))
                    for i in gone:
                        t.set(f"fret{i}", "-1")
                        t.set(f"finger{i}", "-1")
                    t.set("chordName", "")
                    t.set("displayName", "")
                    tpls.append(t)
                    lst.append(t)
                    index[key] = len(lst) - 1
                c.set("chordId", str(index[key]))
            done += 1
    tpls.set("count", str(len(lst)))
    return done


def name_shapes(root: ET.Element) -> int:
    """Names for the shapes the tab left unnamed (a played variant: the top string on another fret…):
    the chord its notes make, else the name of a named shape it differs from on one string."""
    tun = root.find("tuning")
    opens = [STD6[i] + (int(tun.get(f"string{i}", 0)) if tun is not None else 0) for i in range(6)]
    try:
        capo = int(root.findtext("capo") or 0)
    except ValueError:
        capo = 0
    opens = [o + capo for o in opens]
    tpls = root.findall("chordTemplates/chordTemplate")
    named = [(_frets(t), t.get("chordName")) for t in tpls if (t.get("chordName") or "").strip()]
    done = 0
    # the fullest shapes first: a part of one then takes the name it got (320032 → Gmaj7, then xxx032)
    order = sorted(tpls, key=lambda x: -sum(1 for f in _frets(x) if f >= 0))
    for near_pass in (False, True):     # chords by their notes first, then the variants by a named neighbour
        for t in order:
            if (t.get("chordName") or "").strip():
                continue
            fr = _frets(t)
            played = [i for i, f in enumerate(fr) if f >= 0]
            # part of a named shape (the strings struck on an up strum, the bass notes on the beat): its name
            sub = [n for f2, n in named if played and all(f2[i] == fr[i] for i in played)]
            nm = sub[0] if sub else (None if near_pass else chord_name_of(fr, opens))
            if nm is None and near_pass:
                near = [n for f2, n in named if _near(fr, f2)]
                nm = near[0] if near else None
            if nm:
                t.set("chordName", nm)
                t.set("displayName", nm)
                named.append((fr, nm))
                done += 1
    return done


def _near(a: list[int], b: list[int]) -> bool:
    """Two shapes the hand holds as one: on the strings both play, the same but for one string (a melody
    note on top); strings only one of them plays don't count (the bass notes on the beat, the top
    strings on the up strums)."""
    common = [(x, y) for x, y in zip(a, b) if x >= 0 and y >= 0]
    return bool(common) and sum(1 for x, y in common if x != y) <= 1


def hand_shapes(root: ET.Element, gap: float = 1.0) -> int:
    """Hand shapes (the chord frame Rocksmith draws) over each run of the same chord, and an anchor
    (hand position) at each shape that moves the hand. Returns the number of shapes."""
    lv = _level(root)
    tpl = root.findall("chordTemplates/chordTemplate")
    chords = sorted(lv.findall("chords/chord"), key=lambda c: float(c.get("time")))
    groups: list[list] = []
    for c in chords:
        t = float(c.get("time"))
        cid = int(c.get("chordId", 0))
        name = (tpl[cid].get("chordName") or "") if 0 <= cid < len(tpl) else ""
        key = name or f"#{cid}"                       # a smaller shape of the same chord stays in its frame
        n = sum(1 for i in range(6) if 0 <= cid < len(tpl) and int(tpl[cid].get(f"fret{i}", -1)) >= 0)
        sus = max([float(x.get("sustain") or 0) for x in c.findall("chordNote")] + [0.0])
        end = t + max(sus, 0.1)
        same = groups and (groups[-1][3] == key or (0 <= cid < len(tpl) and 0 <= groups[-1][0] < len(tpl)
                                                    and _near(_frets(tpl[cid]), _frets(tpl[groups[-1][0]]))))
        if same and t - groups[-1][2] < gap:
            groups[-1][2] = max(groups[-1][2], end)
            if n > groups[-1][4]:
                groups[-1][0], groups[-1][4] = cid, n             # the frame: the fullest shape
        else:
            groups.append([cid, t, end, key, n])
    for k in range(len(groups) - 1):                      # a shape ends where the next starts
        groups[k][2] = min(groups[k][2], groups[k + 1][1] - 0.001)
    hs = lv.find("handShapes")
    if hs is None:
        hs = ET.SubElement(lv, "handShapes")
    for x in list(hs):
        hs.remove(x)
    for cid, a, z, _k, _n in groups:
        ET.SubElement(hs, "handShape", chordId=str(cid), startTime=f"{a:.3f}", endTime=f"{max(z, a + 0.05):.3f}")
    hs.set("count", str(len(groups)))
    # anchors: the lowest fretted note of the shape (open chords: 1st fret), widened to fit it
    notes = sorted(lv.findall("notes/note"), key=lambda n: float(n.get("time")))
    marks = [(a, cid, None) for cid, a, _z, _k, _n in groups] + [(float(n.get("time")), None, n) for n in notes]
    marks.sort(key=lambda m: m[0])
    an = lv.find("anchors")
    if an is None:
        an = ET.SubElement(lv, "anchors")
    for x in list(an):
        an.remove(x)
    last = None
    for t, cid, n in marks:
        if cid is not None and 0 <= cid < len(tpl):
            fr = [int(tpl[cid].get(f"fret{i}", -1)) for i in range(6)]
            fretted = [f for f in fr if f > 0]
        else:
            f = int(n.get("fret", 0))
            fretted = [f] if f > 0 else []
            if last is not None and (not fretted or last[0] <= f <= last[0] + last[1] - 1):
                continue
        lo = min(fretted) if fretted else 1
        width = max(4, (max(fretted) - lo + 1) if fretted else 4)
        if lo + width - 1 > 24:
            lo = max(1, 24 - width + 1)
        if last != (lo, width):
            ET.SubElement(an, "anchor", time=f"{t:.3f}", fret=str(lo), width=str(width))
            last = (lo, width)
    an.set("count", str(len(an)))
    return len(groups)


def borrow_timeline(root: ET.Element, ref_xml: str | Path) -> bool:
    """The bars, sections and phrases of the song's other arrangement (bass_RS2.xml), so all
    arrangements share one grid and the same parts. Phrase difficulty stays at this one level."""
    try:
        ref = ET.parse(str(ref_xml)).getroot()
    except (OSError, ET.ParseError):
        return False
    done = False
    for tag in ("ebeats", "phrases", "phraseIterations", "sections"):
        src, dst = ref.find(tag), root.find(tag)
        if src is None or dst is None or not len(src):
            continue
        new = ET.fromstring(ET.tostring(src))
        if tag == "phraseIterations":
            for pi in new:
                for h in list(pi):
                    pi.remove(h)                          # hero levels belong to the other arrangement
        if tag == "phrases":
            for ph in new:
                ph.set("maxDifficulty", "0")
        root.insert(list(root).index(dst), new)
        root.remove(dst)
        done = True
    return done


def _set_text(root: ET.Element, tag: str, text: str, after: str | None = None) -> None:
    el = root.find(tag)
    if el is None:
        el = ET.Element(tag)
        anchor = root.find(after) if after else None
        root.insert(list(root).index(anchor) + 1 if anchor is not None else 0, el)
    el.text = text


def same_bars(root: ET.Element, beat_map, meter: int = 4):
    """(tab beat times, XML beat times) when the tab has this song's bars — as many 4/4 bars as the
    XML beat map, each about as long (the tool's own Guitar Pro files: bass.gp5, guitar_rhythm.gp5,
    song_tracks.gp5, written on these bars) — else None."""
    eb = [(float(e.get("time")), int(e.get("measure", -1))) for e in root.iter("ebeat")]
    return same_bars_list(eb, beat_map, meter)


def same_bars_list(eb, beat_map, meter: int = 4):
    """:func:`same_bars` from the tab's beats [(time, measure number or -1)]."""
    import gpexport as gx
    beat_t, downs = gx.bar_grid(beat_map, meter)
    bars = [i for i, _m in sorted(downs.items(), key=lambda kv: kv[1])]
    starts = [k for k, (_t, m) in enumerate(eb) if m >= 0]
    if not bars or len(starts) != len(bars):
        return None
    src, dst = [], []
    for k, (e0, i0) in enumerate(zip(starts, bars)):
        e1 = starts[k + 1] if k + 1 < len(starts) else len(eb)
        for b in range(min(meter, e1 - e0)):
            if i0 + b < len(beat_t):
                src.append(eb[e0 + b][0])
                dst.append(float(beat_t[i0 + b]))
    if len(src) < 8:
        return None
    a, z = np.diff(src), np.diff(dst)
    ok = (a > 0) & (z > 0)
    r = np.median(a[ok] / z[ok]) if ok.any() else 0
    return (src, dst) if 0.9 < r < 1.1 else None


def build(gp_path: str | Path, y: np.ndarray, sr: int, track=None, lead_track=None, shift: float = 0.0,
          meta: dict | None = None, cents: int | None = None, ref_notes=None,
          timeline_from: str | Path | None = None, shapes: str = "up3",
          beat_map=None, represent: bool = True, bonus: bool = False) -> tuple[str, dict]:
    """(rhythm_RS2.xml text, report) — the tab's rhythm track on the guitar stem ``y``."""
    import rsexport as rx
    import stems2midi as s2m
    ni = _ni()
    gp_path = Path(gp_path)
    if track not in (None, ""):
        tr = ni.pick_track(ni.gp_tracks(gp_path), track)
    else:
        tr, _ld = split_guitars(gp_path, None, lead_track)
        if tr is None:
            gtr = guitar_tracks(gp_path)
            if len(gtr) != 1:
                raise ValueError(f"{gp_path.name}: no rhythm guitar track (one named rhythm / acoustic, or with "
                                 "chords) — choose one with --rhythm-track (tracks: "
                                 + ", ".join(f"{t['index'] + 1} {t['name']}" for t in ni.gp_tracks(gp_path)) + ")")
            tr = gtr[0]
    xml_text = track_xml(gp_path, tr["index"], "Rhythm")
    root = ET.fromstring(xml_text.encode("utf-8"))
    opens = list(tr.get("tuning") or [40, 45, 50, 55, 59, 64])
    capo = int(tr.get("capo", 0) or 0)
    ev = _events(root, opens, capo)
    if len(ev) < 8:
        raise ValueError(f"{gp_path.name} ({tr['name']}): too few strums to line up")
    y = np.asarray(y, np.float32)
    y = y.mean(axis=0) if y.ndim > 1 else y
    bars = same_bars(root, beat_map) if beat_map else None
    if bars is not None:      # a tab on this song's own bars (rhythm.py's draft, song_tracks.gp5): beat for beat
        f = time_map(*bars)
        retime(root, f, 0.0)
        info = {"method": "bars", "offset": 0.0, "share_on_attack": None}
    else:
        onsets = s2m.stem_onsets(y, sr)
        song, info = ni.line_up([(t, max(0.05, d), p if p else 60) for t, d, p, _e in ev], onsets,
                                pitch_score=ni.stem_pitch_score(y, sr), ref_notes=ref_notes)
        pairs = [(ev[i][0], s[0]) for s, i in zip(song, info["src"])]
        f = time_map([a for a, _b in pairs], [b for _a, b in pairs])
        retime(root, f, shift - rx.ADVANCE_S)
    dur = len(y) / sr
    meta = {k: v for k, v in (meta or {}).items() if v}
    _set_text(root, "title", meta.get("title", "") or root.findtext("title") or "")
    _set_text(root, "arrangement", "Rhythm", "title")
    _set_text(root, "artistName", meta.get("artist", "") or "", "arrangement")
    _set_text(root, "albumName", meta.get("album", "") or "", "artistName")
    if meta.get("year"):
        _set_text(root, "albumYear", str(meta["year"]), "albumName")
    if cents:
        _set_text(root, "centOffset", str(int(cents)), "tuning")
    if root.find("arrangementProperties") is None:
        ap = ET.Element("arrangementProperties", **{**chord_props(root), "represent": "1" if represent else "0",
                                                     "bonusArr": "1" if bonus else "0"})
        after = root.find("albumYear") if root.find("albumYear") is not None else root.find("albumName")
        root.insert(list(root).index(after) + 1, ap)
    silent = drop_silent(root, y, sr, shift - rx.ADVANCE_S)
    borrowed = bool(timeline_from) and borrow_timeline(root, timeline_from)
    eb = [float(e.get("time")) for e in root.iter("ebeat")]
    _set_text(root, "offset", f"{-(eb[0] if eb else 0.0) + 0.0:.3f}", "arrangement")          # as rsexport does
    ref_len = None
    if borrowed:
        try:
            ref_len = float(ET.parse(str(timeline_from)).getroot().findtext("songLength") or 0) or None
        except (OSError, ET.ParseError, ValueError):
            ref_len = None
    _set_text(root, "songLength", f"{ref_len or max(dur + shift, eb[-1] if eb else 0.0):.3f}", "offset")
    fit = fit_timeline(root)
    partial = drop_partial_mutes(root)
    named = name_shapes(root)
    barres = fix_barres(root)
    smaller = shape_strums(root, shapes)
    strum_sustains(root)            # after the smaller shapes: highDensity = the same shape as the strum before
    n_shapes = hand_shapes(root)
    bare = repeat_chords(root)
    lv = _level(root)
    report = {"hand_shapes": n_shapes, "named": named, "partial_mutes": partial, "barres": barres, "smaller": smaller, "shapes_mode": shapes, "bare": bare, "silent": silent, "fit": fit, "timeline": Path(timeline_from).name if borrowed else "","track": tr["name"], "track_no": tr["index"] + 1,
              "chords": len(lv.findall("chords/chord")), "notes": len(lv.findall("notes/note")),
              "shapes": [t.get("chordName") or "?" for t in root.findall("chordTemplates/chordTemplate")],
              "muted": sum(1 for c in lv.findall("chords/chord") if _muted(c)),
              "up": sum(1 for c in lv.findall("chords/chord") if c.get("strum") == "up"),
              **{k: info.get(k) for k in ("ratio", "offset", "method", "share_on_attack", "tempo_note", "unmatched")}}
    yr = root.find("albumYear")
    if yr is not None and not (yr.text or "").strip():
        root.remove(yr)
    for el in root.iter():          # a chord left without its notes must be <chord … />, not <chord …>\n</chord>:
        if not len(el) and el.text is not None and not el.text.strip():     # DLC Builder's reader then
            el.text = None                                                  # expects a chordNote inside
    return rx._serialize(root), report


def report_line(r: dict) -> str:
    names = []
    for n in r["shapes"]:
        if n not in names:
            names.append(n)
    s = (f"Rhythm — track {r['track_no']} {r['track']!r}: {r['chords']} chord(s)"
         + (f" ({r['up']} up, {r['muted']} muted)" if r["up"] or r["muted"] else "")
         + f", {r['notes']} single note(s); shapes {' '.join(x for x in names if x) or '—'}; "
         + ("on this song's bars, beat for beat (a tab written on them)" if r.get("method") == "bars" else
            f"{(r.get('share_on_attack') or 0):.0%} on an attack of the guitar stem, offset {r.get('offset') or 0:+.2f} s"))
    if r.get("timeline"):
        s += f"; bars and parts as in {r['timeline']}"
    if r.get("alternate"):
        s += (f"; shapes as tabbed, and {r['alternate']} (alternate Rhythm) with {r.get('smaller', 0)} up / muted "
              f"strum(s) on the top {TOP_STRINGS} strings — try both in the game")
    elif r.get("smaller"):
        s += (f"; {r['smaller']} " + ("up / muted strum(s)" if r.get("shapes_mode") == "up3" else "strum(s)")
              + f" on the top {TOP_STRINGS} strings (--rhythm-shapes {r.get('shapes_mode')})")
    if r.get("partial_mutes"):
        s += (f"; {r['partial_mutes']} chord(s) with a muted string among played ones: that string left out "
              "(a string not struck is an empty string in the tab, not a dead note)")
    if r.get("barres"):
        s += f"; {r['barres']} chord fingering(s) with a barre over an open string cleared"
    if r.get("silent"):
        s += f"; {r['silent']} strum(s) where the guitar stem is silent left out"
    fit = r.get("fit") or {}
    if fit.get("moved_start") is not None:
        s += f"; the first part starts at {fit['moved_start']:.2f} s (the COUNT phrase must be empty)"
    if fit.get("moved_end") is not None:
        s += f"; the ending (noguitar) moved to {fit['moved_end']:.2f} s, after the last strum"
    if fit.get("dropped"):
        s += f"; {fit['dropped']} strum(s) before the first part / after the end left out"
    if r.get("tempo_note"):
        s += f"; {r['tempo_note']}"
    if r.get("unmatched"):
        s += "; check " + ", ".join(f"{int(a // 60)}:{a % 60:04.1f}-{int(b // 60)}:{b % 60:04.1f}"
                                    for a, b in r["unmatched"][:6])
    return s + "."


def write_bonus(folder: str | Path, gp_path: str | Path, track=None, shift: float = 0.0,
                meta: dict | None = None) -> tuple[Path, dict]:
    """rhythm_bonus_RS2.xml: another tab's rhythm (shapes as tabbed) as a Bonus arrangement."""
    folder = Path(folder)
    y, m, cents, ref, bmap = _context(folder, shift, meta)
    text, rep = build(gp_path, y, 22050, track, shift=shift, meta=m, cents=cents, timeline_from=ref,
                      shapes="full", beat_map=bmap, represent=False, bonus=True)
    out = folder / RHYTHM_BONUS_XML
    out.write_text(text, encoding="utf-8")
    return out, rep


def write_folder(folder: str | Path, gp_path: str | Path, track=None, shift: float = 0.0,
                 meta: dict | None = None, shapes: str = "both") -> tuple[Path, dict]:
    """rhythm_RS2.xml in a result folder, from its guitar stem."""
    folder = Path(folder)
    y, m, cents, ref, bmap = _context(folder, shift, meta)
    if shapes == "both":    # as Dell does: the main Rhythm as tabbed, an alternate one with smaller up strums
        text, rep = build(gp_path, y, 22050, track, shift=shift, meta=m, cents=cents, timeline_from=ref,
                          shapes="full", beat_map=bmap)
        alt, rep2 = build(gp_path, y, 22050, track, shift=shift, meta=m, cents=cents, timeline_from=ref,
                          shapes="up3", beat_map=bmap, represent=False)
        (folder / RHYTHM2_XML).write_text(alt, encoding="utf-8")
        rep = {**rep, "alternate": RHYTHM2_XML, "smaller": rep2.get("smaller", 0), "shapes_mode": "both"}
    else:
        text, rep = build(gp_path, y, 22050, track, shift=shift, meta=m, cents=cents, timeline_from=ref,
                          shapes=shapes, beat_map=bmap)
        (folder / RHYTHM2_XML).unlink(missing_ok=True)
    out = folder / RHYTHM_XML
    out.write_text(text, encoding="utf-8")
    return out, rep


def _context(folder: Path, shift: float, meta: dict | None):
    """(guitar stem at 22050 Hz, meta, cents off A440, reference XML, beat map) of a result folder."""
    import json
    import stems2midi as s2m
    folder = Path(folder)
    stem = next((folder / f"guitar.{e}" for e in ("wav", "flac") if (folder / f"guitar.{e}").is_file()), None)
    if stem is None:
        raise ValueError(f"no guitar.wav / guitar.flac in {folder} (separate the song with a guitar stem)")
    y = s2m.load_audio(stem, 22050, channels=1)[0]
    pl = {}
    for nj in ("bass.notes.json", "guitar.notes.json"):
        try:
            pl = json.loads((folder / nj).read_text(encoding="utf-8"))
            break
        except (OSError, ValueError):
            continue
    guess = s2m.name_meta(str(pl.get("source") or folder.name.removesuffix("_stems")), folder)
    m = {k: pl.get(k) or guess.get(k) for k in ("artist", "title", "album", "year")}
    m.update({k: v for k, v in (meta or {}).items() if v})
    cents = None
    gpl = folder / "guitar.notes.json"
    if gpl.is_file():
        try:
            g = json.loads(gpl.read_text(encoding="utf-8"))
            c = g.get("tuning_cents")
            if c is not None and abs(c) >= float(g.get("cents_min", 15)):
                cents = int(round(c))
        except (OSError, ValueError):
            pass
    ref = next((folder / n for n in ("bass_RS2.xml", "lead_RS2.xml") if (folder / n).is_file()), None)
    bmap = None
    try:
        import rsexport as rx
        if pl.get("beats"):
            bmap = rx.beat_map_for(pl, shift=shift)
    except Exception:  # noqa: BLE001
        bmap = None
    return y, m, cents, ref, bmap


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a result folder (<song>_stems) with guitar.wav / guitar.flac")
    ap.add_argument("gp", help="Guitar Pro tab with the rhythm guitar")
    ap.add_argument("--track", help="its track (number from 1 or part of the name)")
    ap.add_argument("--shift", type=float, default=0.0, help="EOF lead-in (s)")
    ap.add_argument("--shapes", choices=SHAPES, default="both",
                    help="both: rhythm_RS2.xml as tabbed + rhythm2_RS2.xml with up / muted strums on the top 3 "
                         "strings (default); up3 / top3 / full: one arrangement")
    a = ap.parse_args(argv)
    out, rep = write_folder(a.folder, a.gp, a.track, a.shift, shapes=a.shapes)
    print(report_line(rep))
    print(f"Rocksmith XML (rhythm): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
