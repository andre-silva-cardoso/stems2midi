"""Notes marked as wrong while playing a song in FeedBack — kept per song and
arrangement, and taken back to the stems2midi result folder it came from.

While a song plays (any view: 2D / 3D highway, Tab View), the plugin's
player keys (screen.js) mark the note that just went by: **X** wrong note,
**N** a note is missing here, **Z** undo. With FeedBack's note detection on,
the notes you miss are also collected as suspects. Each mark keeps the chart
time (= the time in EOF), the bar as numbered in the XML / EOF, and the note
(string, fret).

Storage: ``<config>/marks/<song key>.json`` (``%APPDATA%\\stems2midi\\marks``
on Windows) — one file per song file and arrangement, so a song played
again adds to the same list.

Back to the result folder: a ``.feedpak`` made by stems2midi carries
``stems2midi.json`` (the result folder, the EOF lead-in); for anything else
(a .psarc from DLC Builder) the folder is found by artist and title in
``folders.json``, where every stems2midi run registers its folder. Export
writes ``bass.marks.txt`` / ``.json`` (``guitar.`` for the Lead) there;
``--use marks`` with ``--notes-from`` then takes those bars from a tab.
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import zipfile
from pathlib import Path

VERSION = 1
PACK_INFO = "stems2midi.json"          # inside a .feedpak made by stems2midi
KINDS = ("wrong", "missing", "miss")   # miss = note detection (you missed it while playing)
AUTO_MIN = 2                            # a detection miss counts as a suspect from this many plays


def base_dir() -> Path:
    env = os.environ.get("STEMS2MIDI_MARKS_DIR")
    if env:
        return Path(env)
    appdata = os.environ.get("APPDATA")
    root = Path(appdata) / "stems2midi" if appdata else Path.home() / ".config" / "stems2midi"
    return root


def marks_dir() -> Path:
    return base_dir() / "marks"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", s)


def song_key(filename: str, arrangement: str) -> str:
    """File name for a song file + arrangement ("Klepht - Embora Doa.feedpak", "Bass")."""
    stem = Path(str(filename or "song")).name
    base = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" .")[:100] or "song"
    arr = re.sub(r"[^A-Za-z0-9]+", "_", str(arrangement or "arr")).strip("_")[:30] or "arr"
    return f"{base}__{arr}.json"


def stem_for(arrangement: str, folder: str | Path | None = None) -> str:
    """The stems2midi part behind an arrangement: bass for Bass (and the 5-string Rhythm), guitar for
    Lead, rhythm for the Rhythm guitar (rhythm_RS2.xml in the result folder)."""
    a = str(arrangement or "").lower()
    if "rhythm" in a and "bass" not in a and folder is not None and (Path(folder) / "rhythm_RS2.xml").is_file():
        return "rhythm"
    return "guitar" if ("lead" in a or "guitar" in a) and "bass" not in a else "bass"


# ── the marks of a song ─────────────────────────────────────────────────

def empty(song: dict | None = None) -> dict:
    return {"version": VERSION, "song": dict(song or {}), "marks": [], "updated": 0}


def load(filename: str, arrangement: str) -> dict:
    p = marks_dir() / song_key(filename, arrangement)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("marks"), list):
            return data
    except (OSError, ValueError):
        pass
    return empty({"filename": filename, "arrangement": arrangement})


def clean_mark(m: dict) -> dict | None:
    """A mark as sent by the page, checked (None if unusable)."""
    try:
        t = float(m.get("t"))
    except (TypeError, ValueError):
        return None
    kind = str(m.get("kind") or "wrong")
    if kind not in KINDS or not (0 <= t < 24 * 3600):
        return None
    out = {"id": str(m.get("id") or f"{kind}-{t:.3f}")[:40], "t": round(t, 3), "kind": kind}
    for k in ("bar", "beat", "count"):
        if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool):
            out[k] = m[k]
    note = m.get("note")
    if isinstance(note, dict):
        n = {k: note[k] for k in ("t", "s", "f", "sus", "midi") if isinstance(note.get(k), (int, float))}
        if "t" in n:
            out["note"] = n
    notes = m.get("chord")
    if isinstance(notes, list):
        out["chord"] = [{k: x[k] for k in ("s", "f") if isinstance(x.get(k), (int, float))}
                        for x in notes[:8] if isinstance(x, dict)]
    for k in ("comment", "pitch", "status"):
        if m.get(k):
            out[k] = str(m[k])[:200]
    if out.get("status") not in (None, "open", "ok", "fixed"):
        out.pop("status")
    for k in ("expected", "detected"):
        if isinstance(m.get(k), (int, float)):
            out[k] = m[k]
    return out


def save(filename: str, arrangement: str, song: dict, marks: list) -> dict:
    data = empty({**{k: v for k, v in (song or {}).items() if isinstance(v, (str, int, float, list))},
                  "filename": filename, "arrangement": arrangement})
    data["marks"] = sorted((x for x in (clean_mark(m) for m in marks or []) if x), key=lambda m: m["t"])
    data["updated"] = int(time.time())
    d = marks_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / song_key(filename, arrangement)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return data


def clear(filename: str, arrangement: str) -> str:
    """Start over: the song's marks move to marks/archive/ (kept, out of the
    way) and the list is empty. Returns the archive file name ("" if none)."""
    p = marks_dir() / song_key(filename, arrangement)
    if not p.is_file():
        return ""
    arch = marks_dir() / "archive"
    arch.mkdir(parents=True, exist_ok=True)
    dest = arch / f"{p.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json"
    os.replace(p, dest)
    return dest.name


def all_songs() -> list[dict]:
    """[{filename, arrangement, title, artist, wrong, missing, miss, updated}] newest first."""
    out = []
    for p in sorted(marks_dir().glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        song = data.get("song") or {}
        ms = data.get("marks") or []
        if not ms:
            continue
        row = {k: song.get(k, "") for k in ("filename", "arrangement", "title", "artist")}
        for k in KINDS:
            row[k] = sum(1 for m in ms if m.get("kind") == k and m.get("status") != "ok")
        row["updated"] = data.get("updated", 0)
        out.append(row)
    return sorted(out, key=lambda r: -r["updated"])


# ── where the song came from ────────────────────────────────────────────

def registry_path() -> Path:
    return base_dir() / "folders.json"


def register_folder(folder: str | Path, meta: dict) -> None:
    """Remember a result folder by artist / title (never raises)."""
    try:
        folder = str(Path(folder).resolve())
        p = registry_path()
        try:
            reg = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(reg, list):
                reg = []
        except (OSError, ValueError):
            reg = []
        artist, title = str(meta.get("artist") or ""), str(meta.get("title") or "")
        if not title:
            return
        reg = [r for r in reg if r.get("folder") != folder]
        reg.append({"artist": artist, "title": title, "folder": folder, "updated": int(time.time())})
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(reg[-500:], ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001 — a convenience
        pass


def pack_info(song_path: str | Path) -> dict:
    """``stems2midi.json`` inside a .feedpak (zip or folder), {} if none."""
    p = Path(song_path)
    try:
        if p.is_dir():
            f = p / PACK_INFO
            return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if p.is_file() and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                if PACK_INFO in z.namelist():
                    return json.loads(z.read(PACK_INFO).decode("utf-8"))
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        pass
    return {}


def find_folder(song_path: str | Path | None, artist: str, title: str) -> tuple[Path | None, dict]:
    """The result folder of a song: from its .feedpak, else by artist and title
    in the registry (the most recent run). (folder or None, pack info)."""
    info = pack_info(song_path) if song_path else {}
    f = info.get("folder")
    if f and Path(f).is_dir():
        return Path(f), info
    try:
        reg = json.loads(registry_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        reg = []
    a, t = norm(artist), norm(title)
    hits = [r for r in reg if norm(r.get("title")) == t and (not a or not norm(r.get("artist"))
                                                            or norm(r.get("artist")) == a)]
    for r in sorted(hits, key=lambda r: -int(r.get("updated") or 0)):
        if Path(r.get("folder") or "").is_dir():
            return Path(r["folder"]), info
    return None, info


def folder_shift(folder: str | Path, default: float = 0.0) -> float:
    """The EOF lead-in a result folder was made with (its song_lead<N>s.ogg)."""
    for f in sorted(Path(folder).glob("song_lead*s.ogg")):
        m = re.fullmatch(r"song_lead(-?[\d.]+)s\.ogg", f.name)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    if (Path(folder) / "song.ogg").is_file():
        return 0.0
    return default


# ── export ──────────────────────────────────────────────────────────────

def _mmss(x: float) -> str:
    m, s = divmod(max(0.0, float(x)), 60)
    return f"{int(m)}:{s:04.1f}"


def _what(m: dict, names=None) -> str:
    if m.get("kind") == "missing":
        return "missing note"
    n = m.get("note") or {}
    if "s" in n and "f" in n:
        txt = f"string {int(n['s']) + 1}"
        if names and isinstance(n.get("midi"), (int, float)):
            txt += f" ({re.sub(r'-?[0-9]+$', '', names(int(n['midi']) - int(n['f'])))})"
        txt += f" fret {int(n['f'])}"
        if names and isinstance(n.get("midi"), (int, float)):
            txt += f" = {names(int(n['midi']))}"
    elif m.get("chord"):
        txt = "chord " + " ".join(f"{int(x.get('s', 0)) + 1}/{int(x.get('f', 0))}" for x in m["chord"])
    else:
        txt = "note"
    if m.get("kind") == "miss":
        return f"missed while playing ×{m.get('count', 1)}: {txt}"
    return "wrong: " + txt


def suspects(marks: list) -> list[dict]:
    """The marks that count: yours (wrong / missing, not set ok), and
    detection misses on the same note in AUTO_MIN+ plays."""
    out = []
    for m in marks:
        if m.get("status") == "ok":
            continue
        if m.get("kind") == "miss" and int(m.get("count", 1)) < AUTO_MIN:
            continue
        out.append(m)
    return out


def bar_ranges(bars: list[int]) -> str:
    """[3, 4, 5, 9] → "3-5, 9"."""
    bars = sorted(set(int(b) for b in bars))
    out, i = [], 0
    while i < len(bars):
        j = i
        while j + 1 < len(bars) and bars[j + 1] == bars[j] + 1:
            j += 1
        out.append(f"{bars[i]}-{bars[j]}" if j > i else f"{bars[i]}")
        i = j + 1
    return ", ".join(out)


def to_text(data: dict, shift: float = 0.0, folder: str | Path | None = None) -> str:
    song = data.get("song") or {}
    marks = data.get("marks") or []
    use = suspects(marks)
    head = f"{song.get('artist', '')} - {song.get('title', '')}".strip(" -") or song.get("filename", "")
    lines = [f"Marked while playing: {head} ({song.get('arrangement', '')})",
             "Bars and times as in EOF" + (f"; [song / MP3 time, EOF lead-in {shift:g} s]" if shift else "") + ".",
             ""]
    try:
        from fretting import midi_to_note as names  # noqa: PLC0415 — sibling module, optional
    except Exception:  # noqa: BLE001
        names = None
    for m in use:
        t = m["t"]
        bar = f"bar {m['bar']:>3}" if isinstance(m.get("bar"), (int, float)) else "bar   ?"
        when = _mmss(t) + (f" [{_mmss(t - shift)}]" if shift else "")
        lines.append(f"  {bar}  {when:<16} {_what(m, names)}" + (f"  — {m['comment']}" if m.get("comment") else ""))
    if not use:
        lines.append("  (nothing marked)")
    bars = [int(m["bar"]) for m in use if isinstance(m.get("bar"), (int, float)) and m["bar"] > 0]
    ok = sum(1 for m in marks if m.get("status") == "ok")
    few = sum(1 for m in marks if m.get("kind") == "miss" and int(m.get("count", 1)) < AUTO_MIN)
    lines.append("")
    if ok:
        lines.append(f"{ok} mark(s) set as fine (left out).")
    if few:
        lines.append(f"{few} note(s) missed only once while playing (left out; {AUTO_MIN}+ plays count).")
    if bars:
        spec = bar_ranges(bars)
        lines.append(f"Bars: {spec}")
        if folder:
            stem = stem_for(song.get("arrangement", ""), folder)
            opt = "--lead-notes-from" if stem == "guitar" else "--notes-from"
            lines.append("To take just these bars from a Guitar Pro tab:" if stem == "bass" else
                         "The rhythm's bars to check (fix them in song_tracks.examples.gp5 / the rhythm tab, "
                         "then --gp-examples / --rhythm-notes-from):" if stem == "rhythm" else
                         "The lead's bars to check (a Guitar Pro tab: --lead-notes-from tab.gp5):")
            if stem == "bass":
                lines.append(f'  stems2midi "{folder}" {opt} tab.gp5 --use marks')
    return "\n".join(lines) + "\n"


def export(data: dict, folder: str | Path, shift: float = 0.0) -> list[str]:
    """Write <stem>.marks.json and <stem>.marks.txt in the result folder."""
    folder = Path(folder)
    stem = stem_for((data.get("song") or {}).get("arrangement", ""), folder)
    use = suspects(data.get("marks") or [])
    out = {**data, "shift": shift, "suspects": use,
           "bars": sorted({int(m["bar"]) for m in use if isinstance(m.get("bar"), (int, float)) and m["bar"] > 0})}
    jpath = folder / f"{stem}.marks.json"
    jpath.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tpath = folder / f"{stem}.marks.txt"
    tpath.write_text(to_text(data, shift, folder), encoding="utf-8")
    return [jpath.name, tpath.name]


def marked_bars(folder: str | Path, stem: str = "bass") -> list[int]:
    """The bars (EOF numbers) exported to <stem>.marks.json ([] if none)."""
    try:
        data = json.loads((Path(folder) / f"{stem}.marks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [int(b) for b in data.get("bars") or [] if isinstance(b, (int, float))]
