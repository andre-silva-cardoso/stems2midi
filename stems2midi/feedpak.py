"""The result folder as a ``.feedpak`` — FeedBack's own song package
(https://github.com/got-feedback/feedpak-spec): play it in FeedBack with a
mixer per stem (the bass off, to play along), no DLC Builder / psarc needed.

What goes in (all from the result folder, on the Rocksmith XML's clock — the
EOF lead-in included):

* ``arrangements/bass.json`` (and ``lead.json``) — bass_RS2.xml / lead_RS2.xml
  read with FeedBack's own ``lib/song.py`` (``parse_arrangement`` →
  ``arrangement_to_wire``), so the notes are exactly what FeedBack plays from
  the XML;
* ``stems/`` — ``full`` (the song as recorded, ``song_lead5s.ogg``), and the
  separated stems that add up to it without overlapping: the full set
  (drums, bass, other, vocals[, guitar, piano]) when the run kept them all;
  else bass, the stems that were kept (default: guitar, drums, vocals, piano)
  and "other" = the backing minus those; else bass + backing
  (``backing_no_bass``). The bass is off by default;
* ``song_timeline.json`` — beats and sections of bass_RS2.xml;
* ``lyrics.json`` — from vocals_RS2.xml (same "-" / "+" marks);
* ``cover.jpg`` / ``cover.png`` when the folder has one.

The encoded stems are kept in ``.feedpak_cache/`` and reused while the WAVs
and the lead-in stay the same.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

FEEDPAK_VERSION = "1.16.0"          # full mixdown kept next to separated stems (§5.3)
CACHE = ".feedpak_cache"
ARRANGEMENTS = (("bass_RS2.xml", "bass", "Bass", "bass"), ("lead_RS2.xml", "lead", "Lead", "guitar"),
                ("rhythm_RS2.xml", "rhythm", "Rhythm", "guitar"), ("rhythm2_RS2.xml", "rhythm2", "Rhythm 2", "guitar"),
                ("rhythm_bonus_RS2.xml", "rhythm_bonus", "Rhythm (bonus)", "guitar"))
FULL_SETS = (("drums", "bass", "other", "vocals", "guitar", "piano"), ("drums", "bass", "other", "vocals"))
STEM_NAMES = {"bass": "Bass", "drums": "Drums", "other": "Other", "vocals": "Vocals", "guitar": "Guitar",
              "piano": "Piano", "backing": "Backing (no bass)", "full": "Full mix"}


def _lib_dirs() -> list[Path]:
    here = Path(__file__).resolve().parent
    dirs = [here.parents[1] / "lib", here.parent / "lib"]
    env = os.environ.get("FEEDBACK_DIR")
    if env:
        dirs.append(Path(env) / "lib")
    dirs += [Path.cwd() / "lib", here / "vendor"]
    return [d for d in dirs if (d / "song.py").is_file()]


def load_song_module():
    """FeedBack's ``lib/song.py`` (standard library only)."""
    for name in ("song",):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "arrangement_to_wire") and hasattr(mod, "parse_arrangement"):
            return mod
    mod = sys.modules.get("plugin_stems2midi_fb_song")
    if mod is not None:
        return mod
    dirs = _lib_dirs()
    if not dirs:
        raise RuntimeError("the .feedpak needs FeedBack's lib/song.py: keep the plugin inside FeedBack's "
                           "plugins/ folder or set FEEDBACK_DIR to the FeedBack folder")
    spec = importlib.util.spec_from_file_location("plugin_stems2midi_fb_song", dirs[0] / "song.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["plugin_stems2midi_fb_song"] = mod
    spec.loader.exec_module(mod)
    return mod


# ── pieces ──────────────────────────────────────────────────────────────

def arrangement_json(xml_path: Path, kind: str) -> tuple[dict, dict]:
    """(wire JSON, manifest entry fields) of a Rocksmith XML."""
    song = load_song_module()
    arr = song.parse_arrangement(str(xml_path))
    wire = song.arrangement_to_wire(arr)
    n = 4 if kind == "bass" else 6
    tuning = [int(v) for v in list(wire.get("tuning") or [0] * n)[:n]]
    wire["tuning"] = tuning
    entry = {"tuning": tuning, "capo": int(wire.get("capo") or 0)}
    cents = float(wire.get("centOffset") or 0.0)
    if cents:
        entry["centOffset"] = cents
    return wire, entry


def five_string(wire: dict, entry: dict, notes_json: Path, shift: float) -> bool:
    """A 5-string tab written for Rocksmith's 4 strings (B E A D as E A D G +7,
    −1200 cents) back to a real 5-string bass (B E A D G) — FeedBack has one:
    the notes the XML moved off the top string go back to the G string."""
    rec = float(wire.get("centOffset") or 0) + 1200.0     # what's left: the recording's own A4
    if list(wire.get("tuning") or []) != [7, 7, 7, 7] or abs(rec) > 50:
        return False
    try:
        pl = json.loads(Path(notes_json).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pl = {}
    strings = list((pl.get("tuning") or {}).get("strings") or [])
    if strings[:1] != [23] or len(strings) != 5:
        return False
    top = sorted((round(n["t"] + shift, 3), int(n["m"])) for n in pl.get("notes") or []
                 if n.get("s") == 4 and "m" in n)
    times = [t for t, _m in top]
    import bisect
    base = [23, 28, 33, 38, 43]
    for n in wire.get("notes") or []:
        s_, f_ = int(n.get("s", 0)), int(n.get("f", 0))
        if s_ != 3:
            continue
        i = bisect.bisect_left(times, float(n["t"]) - 0.04)        # the XML plays notes a little early
        while i < len(top) and top[i][0] <= float(n["t"]) + 0.04:
            if top[i][1] == base[3] + f_ and f_ >= 5:
                n["s"], n["f"] = 4, f_ - 5
                if int(n.get("sl", -1)) >= 5:
                    n["sl"] = int(n["sl"]) - 5
                break
            i += 1
    wire["tuning"] = [0, 0, 0, 0, 0]
    wire["centOffset"] = rec
    entry["tuning"] = [0, 0, 0, 0, 0]
    entry.pop("centOffset", None)
    if rec:
        entry["centOffset"] = rec
    return True


def timeline(xml_path: Path) -> dict:
    """song_timeline.json from the XML's ebeats and sections."""
    root = ET.parse(str(xml_path)).getroot()
    beats = []
    for eb in root.iter("ebeat"):
        try:
            beats.append({"time": round(float(eb.get("time")), 3), "measure": int(eb.get("measure", -1))})
        except (TypeError, ValueError):
            continue
    sections = []
    for sec in root.iter("section"):
        try:
            sections.append({"name": sec.get("name") or "section", "number": int(sec.get("number") or 1),
                             "time": round(float(sec.get("startTime")), 3)})
        except (TypeError, ValueError):
            continue
    out = {"version": 1, "beats": beats, "sections": sections}
    downs = [b["time"] for b in beats if b["measure"] > 0]
    if len(downs) >= 2:
        tempos, last = [], None
        for i in range(len(downs) - 1):
            per_beat = [b for b in beats if downs[i] <= b["time"] < downs[i + 1]]
            n = max(1, len(per_beat))
            bpm = round(60.0 * n / max(downs[i + 1] - downs[i], 1e-3), 2)
            if last is None or abs(bpm - last) >= 0.5:
                tempos.append({"time": downs[i], "bpm": bpm})
                last = bpm
        out["tempos"] = tempos
    return out


def lyrics(xml_path: Path) -> list[dict]:
    """lyrics.json (flat list of syllables) from a Rocksmith vocals XML."""
    root = ET.parse(str(xml_path)).getroot()
    out = []
    for v in root.iter("vocal"):
        try:
            out.append({"t": round(float(v.get("time")), 3), "d": round(float(v.get("length") or 0), 3),
                        "w": v.get("lyric") or ""})
        except (TypeError, ValueError):
            continue
    return [s for s in out if s["w"]]


def stem_plan(folder: Path) -> list[tuple[str, list[Path]]]:
    """[(stem id, [wav files summed into it])] — separated stems that add up
    to the song without overlapping."""
    wav = {p.stem.lower(): p for p in folder.iterdir()
           if p.suffix.lower() in (".wav", ".flac") and not p.stem.startswith((".", "song"))}
    for full_set in FULL_SETS:
        if all(k in wav for k in full_set):
            return [(k, [wav[k]]) for k in full_set]
    backing = next((p for k, p in sorted(wav.items()) if k.startswith("backing_no_")), None)
    if backing is not None:
        removed = backing.stem[len("backing_no_"):].split("_")
        if all(k in wav for k in removed):
            # some of the other stems kept (the default: guitar, drums, vocals, piano): each its
            # own mixer slider, and "Other" = the backing minus them (what wasn't kept)
            kept = [k for k in ("drums", "vocals", "guitar", "piano", "other") if k in wav and k not in removed]
            if kept:
                rest = [] if "other" in kept else [("other", [backing] + [("-", wav[k]) for k in kept])]
                return [(k, [wav[k]]) for k in removed] + [(k, [wav[k]]) for k in kept] + rest
            return [(k, [wav[k]]) for k in removed] + [("backing", [backing])]
    return [("bass", [wav["bass"]])] if "bass" in wav else []


def _stamp(files: list, shift: float) -> str:
    def one(p):
        sign, p = p if isinstance(p, tuple) else ("", p)
        return f"{sign}{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}"
    return "|".join(one(p) for p in files) + f"|{shift:g}"


def encode_ogg(files: list[Path], dest: Path, shift: float) -> None:
    """``files`` summed (a ("-", path) entry is subtracted), ``shift`` s of
    silence in front (or cut), as Ogg Vorbis (written in blocks: libsndfile's
    Vorbis encoder crashes on one big write)."""
    import soundfile as sf
    data, sr = None, None
    for p in files:
        sign, p = p if isinstance(p, tuple) else ("", p)
        a, r = sf.read(str(p), dtype="float32", always_2d=True)
        if sign == "-":
            a = -a
        if sr is None:
            data, sr = a, r
        else:
            if r != sr:
                raise ValueError(f"{p.name}: {r} Hz, not {sr} Hz")
            n = max(len(data), len(a))
            data = np.pad(data, ((0, n - len(data)), (0, 0))) + np.pad(a, ((0, n - len(a)), (0, 0)))
    n = int(round(abs(shift) * sr))
    if shift > 0:
        data = np.concatenate([np.zeros((n, data.shape[1]), np.float32), data])
    elif shift < 0:
        data = data[n:]
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.999:
        data = data * (0.999 / peak)
    tmp = dest.with_name(".part_" + dest.name)
    with sf.SoundFile(str(tmp), "w", sr, data.shape[1], format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(data), 32768):
            f.write(data[i:i + 32768])
    os.replace(tmp, dest)


def _yaml(manifest: dict) -> str:
    try:
        import yaml
        return yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
    except ImportError:
        return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"   # JSON is valid YAML


def safe_name(s: str) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", str(s or "")).strip(" .")
    return re.sub(r"\s+", " ", s)[:120]


# ── the package ─────────────────────────────────────────────────────────

def build(folder: str | Path, meta: dict | None = None, shift: float = 0.0, charter: str = "",
          song_audio: str = "", model: str | None = None, out_dir: str | Path | None = None,
          log=None) -> tuple[Path, list[str]]:
    """Write ``<Artist> - <Title>.feedpak`` (zip) in ``folder`` (or ``out_dir``).
    Returns (path, warnings)."""
    folder = Path(folder)
    meta = dict(meta or {})
    say = log or (lambda m: None)
    warns: list[str] = []
    cache = folder / CACHE
    files: dict[str, bytes | Path] = {}

    arrangements = []
    xml_for_timeline = None
    for xml_name, aid, name, kind in ARRANGEMENTS:
        x = folder / xml_name
        if not x.is_file():
            continue
        wire, entry = arrangement_json(x, kind)
        if not wire.get("notes") and not wire.get("chords"):
            continue
        if kind == "bass" and five_string(wire, entry, folder / "bass.notes.json", shift):
            warns.append("5-string bass (B E A D G) in the package — the XML's 4-string version stays for Rocksmith")
        files[f"arrangements/{aid}.json"] = json.dumps(wire, ensure_ascii=False).encode("utf-8")
        arrangements.append({"id": aid, "name": name, "type": kind, "file": f"arrangements/{aid}.json", **entry})
        xml_for_timeline = xml_for_timeline or x
        if not meta.get("artist") or not meta.get("title"):
            root = ET.parse(str(x)).getroot()
            for k, tag in (("artist", "artistName"), ("title", "title"), ("album", "albumName"),
                           ("year", "albumYear")):
                if not meta.get(k) and (root.findtext(tag) or "").strip():
                    meta[k] = root.findtext(tag).strip()
    if not arrangements:
        raise ValueError("no bass_RS2.xml / lead_RS2.xml with notes in the folder")

    # audio
    stems = []
    full = folder / song_audio if song_audio else None
    if full is None or not full.is_file():
        full = next((p for p in sorted(folder.glob("song*.ogg")) if not p.name.startswith(".")), None)
    if full is not None and full.is_file():
        files["stems/full" + full.suffix.lower()] = full
        stems.append({"id": "full", "name": STEM_NAMES["full"], "file": "stems/full" + full.suffix.lower(),
                      "default": False})
    else:
        warns.append("no song audio (song*.ogg) for the full mix")
    stamps_file = cache / "stamps.json"
    try:
        stamps = json.loads(stamps_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stamps = {}
    plan = stem_plan(folder)
    if plan:
        cache.mkdir(exist_ok=True)
    for sid, srcs in plan:
        dest = cache / f"{sid}.ogg"
        st = _stamp(srcs, shift)
        if not dest.is_file() or stamps.get(sid) != st:
            say(f"Encoding the {sid} stem…")
            encode_ogg(srcs, dest, shift)
            stamps[sid] = st
        files[f"stems/{sid}.ogg"] = dest
        stems.append({"id": sid, "name": STEM_NAMES.get(sid, sid.title()), "file": f"stems/{sid}.ogg",
                      "default": sid != "bass"})
    if plan:
        stamps_file.write_text(json.dumps(stamps), encoding="utf-8")
    if not plan:
        warns.append("no separated stems (bass.wav + backing) — only the full mix, the bass can't be muted")
        if stems:
            stems[0]["default"] = True
    if not stems:
        raise ValueError("no song audio or stems in the folder")

    # timeline, lyrics, cover
    tl = timeline(xml_for_timeline)
    files["song_timeline.json"] = json.dumps(tl).encode("utf-8")
    manifest = {
        "feedpak_version": FEEDPAK_VERSION,
        "title": meta.get("title") or folder.name.removesuffix("_stems"),
        "artist": meta.get("artist") or "Unknown",
    }
    if meta.get("album"):
        manifest["album"] = str(meta["album"])
    if str(meta.get("year") or "").isdigit():
        manifest["year"] = int(meta["year"])
    if charter:
        manifest["authors"] = [{"name": charter, "role": "charter"}]
    duration = 0.0
    try:
        import soundfile as sf
        duration = max(float(sf.info(str(p)).duration) for p in files.values() if isinstance(p, Path))
    except Exception:  # noqa: BLE001
        duration = max([b["time"] for b in tl["beats"]] or [0.0])
    manifest["duration"] = round(duration, 3)
    manifest["arrangements"] = arrangements
    manifest["stems"] = stems
    if model and plan:
        manifest["stem_separation"] = {"engine": "audio-separator" if model == "roformer" else "demucs",
                                       "model": "BS-Roformer-SW" if model == "roformer" else model,
                                       "version": "1.0.0"}
    manifest["song_timeline"] = "song_timeline.json"
    voc = folder / "vocals_RS2.xml"
    if voc.is_file():
        syl = lyrics(voc)
        if syl:
            files["lyrics.json"] = json.dumps(syl, ensure_ascii=False).encode("utf-8")
            manifest["lyrics"] = "lyrics.json"
    cover = next((folder / f"cover.{e}" for e in ("jpg", "jpeg", "png") if (folder / f"cover.{e}").is_file()), None)
    if cover is not None:
        name = "cover.png" if cover.suffix.lower() == ".png" else "cover.jpg"
        files[name] = cover
        manifest["cover"] = name
    # where it came from: marks made while playing it in FeedBack go back to this folder (marks.py)
    files["stems2midi.json"] = json.dumps({"tool": "stems2midi", "folder": str(folder.resolve()),
                                           "shift": round(float(shift), 3)}, ensure_ascii=False).encode("utf-8")
    files["manifest.yaml"] = _yaml(manifest).encode("utf-8")

    out_dir = Path(out_dir) if out_dir else folder
    out_dir.mkdir(parents=True, exist_ok=True)
    base = safe_name(f"{manifest['artist']} - {manifest['title']}") or "song"
    path = out_dir / f"{base}.feedpak"
    tmp = out_dir / f".part_{base}.feedpak"
    with zipfile.ZipFile(tmp, "w") as z:
        for arc in ["manifest.yaml"] + sorted(k for k in files if k != "manifest.yaml"):
            src = files[arc]
            comp = zipfile.ZIP_STORED if arc.endswith((".ogg", ".jpg", ".png", ".wav", ".flac")) else zipfile.ZIP_DEFLATED
            if isinstance(src, Path):
                z.write(str(src), arc, compress_type=comp)
            else:
                z.writestr(arc, src, compress_type=comp)
    os.replace(tmp, path)
    return path, warns
