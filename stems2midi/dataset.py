#!/usr/bin/env python3
"""dataset — measure stems2midi against bass charts made by other charters.

Point it at a folder of songs you unpacked yourself (one folder per song, with
the bass arrangement XML — ``arr_bass_RS2.xml``, ``*_bass.xml``… — and the
song's audio, ``.ogg`` / ``.wav``, anywhere below it):

    dataset.bat scan "D:\\CDLC\\unpacked"                  # labels only, no audio: seconds
    dataset.bat run  "D:\\CDLC\\unpacked" --limit 50        # separate + transcribe + compare
    dataset.bat run  "D:\\CDLC\\unpacked" --where picked --limit 40 --shuffle

``scan`` writes ``index.json`` / ``index.csv`` in the results folder: per song
the charter (first folder under the root), artist / title, pick or fingers
(``bassPick``), techniques (slap, pop, hammer-on…), tuning, tempo, notes and
how many are fast repeats of the same note.

``run`` adds, per song, ``<results>/songs/<id>/``:

* ``result.json`` — note F1 vs. the chart (onset ±50 ms; exact pitch and
  octave-free), missed fast repeats, extra notes, the chart's notes (time,
  pitch, string, fret, techniques), this version's notes and its slap guess;
* ``curves.npz`` — the transcription's curves (pitch, level, onset strength)
  and the stem's attack features at every chart note, so the analysis can be
  re-run without the audio.

The bass stem is kept in ``songs/<id>/bass.flac`` (mono, 22 kHz) and reused;
a song with ``result.json`` is skipped (``--force`` redoes it), so a stopped
run carries on where it was. Results: a few hundred KB per song — copy the
results folder (without the .flac files) to share it.

This reads XML and audio files only: unpack the packages with your usual tool.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

AUDIO_EXT = (".ogg", ".wav", ".flac", ".mp3")
REPEAT_S = 0.4            # a fast repeat: the same pitch again within this
SR = 22050


# ── finding songs ───────────────────────────────────────────────────────────

def is_bass_xml(path: Path) -> bool:
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:6000]
    except OSError:
        return False
    if "<song" not in head or "<vocals" in head[:400]:
        return False
    m = re.search(r"<arrangement>([^<]*)</arrangement>", head)
    if m and "bass" in m.group(1).lower():
        return True
    return 'pathBass="1"' in head


def find_audio(xml: Path, root: Path) -> Path | None:
    """The song's audio: the largest non-preview audio file in the XML's folder,
    else up to three folders above it (a toolkit unpack keeps audio apart)."""
    d = xml.parent
    for _ in range(4):
        files = [p for p in d.rglob("*") if p.suffix.lower() in AUDIO_EXT and "preview" not in p.name.lower()
                 and "_stems" not in str(p.parent).lower()]
        if files:
            return max(files, key=lambda p: p.stat().st_size)
        if d == root or d.parent == d:
            break
        d = d.parent
    return None


def song_id(xml: Path, root: Path) -> str:
    parts = list(xml.relative_to(root).parts[:-1])
    while parts and parts[-1].lower() in ("arr", "songs", "bin", "generic", "xml"):   # toolkit unpack layout
        parts.pop()
    s = "__".join(parts) or xml.stem
    return re.sub(r"[^\w.-]+", "_", s)[:120]


def find_songs(root: Path) -> list[dict]:
    out, seen = [], set()
    for xml in sorted(root.rglob("*.xml")):
        if "_stems" in str(xml.parent).lower() or not is_bass_xml(xml):
            continue
        sid = song_id(xml, root)
        if sid in seen:                                     # several bass XMLs: the first (main) one
            continue
        seen.add(sid)
        out.append({"id": sid, "xml": str(xml), "audio": str(find_audio(xml, root) or ""),
                    "charter": xml.relative_to(root).parts[0] if len(xml.relative_to(root).parts) > 1 else ""})
    # a raw unpack (DLC Builder "Unpack PSARC"): the notes are only in the binary .sng, but the
    # manifest JSON has the labels (pick, techniques, tuning…) — listed so the songs worth importing
    # (DLC Builder "Import PSARC" → arr_bass_RS2.xml + .ogg) can be chosen
    have = {Path(r["xml"]).parent for r in out}
    for js in sorted(root.rglob("*.json")):
        if "manifests" not in [x.lower() for x in js.parts] or "_stems" in str(js).lower():
            continue
        attrs = manifest_bass(js)
        if attrs is None:
            continue
        song_dir = js.parents[[x.lower() for x in reversed(js.parts)].index("manifests")]
        if any(h == song_dir or song_dir in h.parents for h in have):
            continue
        sid = re.sub(r"[^\w.-]+", "_", "__".join(song_dir.relative_to(root).parts) or js.stem)[:120]
        if sid in seen:
            continue
        seen.add(sid)
        rel = song_dir.relative_to(root).parts
        out.append({"id": sid, "xml": "", "manifest": str(js), "audio": "",
                    "charter": rel[0] if len(rel) > 1 else "", "attrs": attrs})
    return out


def manifest_bass(js: Path) -> dict | None:
    """The Attributes of a manifest JSON's bass arrangement, else None."""
    try:
        data = json.loads(js.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return None
    for v in (data.get("Entries") or {}).values():
        a = (v or {}).get("Attributes") or {}
        props = a.get("ArrangementProperties") or {}
        if "bass" in str(a.get("ArrangementName", "")).lower() or str(props.get("pathBass", "0")) == "1":
            return a
    return None


def manifest_labels(a: dict) -> dict:
    props = a.get("ArrangementProperties") or {}
    on = lambda k: str(props.get(k, 0)) in ("1", "True", "true")  # noqa: E731
    tun = a.get("Tuning") or {}
    techs = {k: 1 for k in ("slapPop", "hopo", "slides", "unpitchedSlides", "bends", "tapping", "vibrato",
                             "fretHandMutes", "palmMutes", "harmonics", "doubleStops", "sustain", "syncopation",
                             "fifthsAndOctaves", "twoFingerPicking", "fingerPicking") if on(k)}
    return {"artist": str(a.get("ArtistName", "")), "title": str(a.get("SongName", "")),
            "picked": on("bassPick"), "slap_pop": int(on("slapPop")),
            "notes": int(a.get("NotesHard") or 0), "techniques": techs,
            "tuning_offsets": [int(tun.get(f"string{i}", 0)) for i in range(6)],
            "cents": float(a.get("CentOffset") or 0), "tempo": float(a.get("SongAverageTempo") or 0),
            "length": float(a.get("SongLength") or 0),
            "chart": "manifest only: import the .psarc in DLC Builder for the XML + .ogg"}


# ── labels from the chart ───────────────────────────────────────────────────

def chart_labels(xml: str | Path) -> dict:
    import benchmark as bm
    root = ET.parse(str(xml)).getroot()
    ch = bm.parse_rs_xml(xml)
    props = root.find("arrangementProperties")
    p = props.attrib if props is not None else {}
    notes = ch.notes
    reps = sum(1 for a, b in zip(notes, notes[1:]) if b.pitch == a.pitch and b.t - a.t < REPEAT_S)
    techs = bm._tech_counts(ch)
    return {
        "artist": (root.findtext("artistName") or "").strip(), "title": (root.findtext("title") or "").strip(),
        "picked": p.get("bassPick") == "1", "slap_pop": int(p.get("slapPop") == "1"),
        "notes": len(notes), "fast_repeats": reps, "repeat_share": round(reps / max(1, len(notes)), 3),
        "techniques": techs, "strings": ch.strings, "cents": float(root.findtext("centOffset") or 0),
        "tempo": ch.tempo, "length": float(root.findtext("songLength") or 0),
    }


def scan(root: Path, out: Path) -> list[dict]:
    rows = []
    for s in find_songs(root):
        try:
            s.update(chart_labels(s["xml"]) if s["xml"] else manifest_labels(s.pop("attrs")))
        except Exception as e:  # noqa: BLE001 — a broken XML is listed, not fatal
            s["error"] = f"{type(e).__name__}: {e}"
        rows.append(s)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    cols = ["id", "charter", "artist", "title", "picked", "slap_pop", "notes", "fast_repeats", "repeat_share",
            "tempo", "audio", "chart", "error"]
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", delimiter=";")
        w.writeheader()
        w.writerows(rows)
    return rows


# ── one song ────────────────────────────────────────────────────────────────

def bass_stem(song: dict, d: Path, model: str, device: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    import stems2midi as s2m
    cache = d / "bass.flac"
    if cache.is_file():
        y, sr = sf.read(str(cache), dtype="float32")
        return y, sr
    stems, sr, _dev = s2m.separate(song["audio"], model, device)
    y = np.asarray(stems["bass"], np.float32)
    y = y.mean(axis=0) if y.ndim > 1 else y
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    sf.write(str(cache), y, SR, subtype="PCM_16")
    return y, SR


def attack_features(y: np.ndarray, sr: int, times) -> np.ndarray:
    """Per time: click rise (1.5–6 kHz), low rise (30–400 Hz), HF click width (ms), HF drop
    15/40 ms after its peak, HF lead over the low peak (ms), low-band rise time (ms)."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    import stems2midi as s2m
    click, hs = s2m._band_rise(y, sr, 1500.0, 6000.0)
    low, _ = s2m._band_rise(y, sr, 30.0, 400.0)
    sos = butter(4, [2500, min(9000, sr / 2 * 0.95)], btype="band", fs=sr, output="sos")
    sos2 = butter(4, [40, 300], btype="band", fs=sr, output="sos")
    hop = 16
    fs = hop / sr
    eh = 20 * np.log10(librosa.feature.rms(y=sosfiltfilt(sos, y), frame_length=64, hop_length=hop)[0] + 1e-9)
    el = 20 * np.log10(librosa.feature.rms(y=sosfiltfilt(sos2, y), frame_length=256, hop_length=hop)[0] + 1e-9)
    out = np.full((len(times), 8), np.nan, np.float32)
    for k, t in enumerate(times):
        a, z = int((t - 0.03) / hs), int((t + 0.03) / hs) + 1
        if a < 0 or z >= len(click):
            continue
        out[k, 0], out[k, 1] = click[a:z].max(), low[a:z].max()
        i0, i1 = int((t - 0.02) / fs), int((t + 0.04) / fs)
        if i0 < int(0.03 / fs) or i1 + int(0.1 / fs) >= len(eh):
            continue
        j = i0 + int(np.argmax(eh[i0:i1]))
        jl = i0 + int(np.argmax(el[i0:i1 + int(0.03 / fs)]))
        out[k, 2] = np.sum(eh[j - int(0.01 / fs):j + int(0.03 / fs)] > eh[j] - 6) * fs * 1000
        out[k, 3] = eh[j] - eh[j + int(0.015 / fs)]
        out[k, 4] = eh[j] - eh[j + int(0.04 / fs)]
        out[k, 5] = (jl - j) * fs * 1000
        seg = el[j - int(0.02 / fs):j + int(0.06 / fs)]
        pk, base = seg.max(), seg[:int(0.02 / fs)].min()
        out[k, 6] = (np.argmax(seg >= base + 0.9 * (pk - base)) - np.argmax(seg >= base + 0.1 * (pk - base))) * fs * 1000
        out[k, 7] = eh[j] - el[jl]
    return out


ATTACK_COLS = ["click_rise", "low_rise", "hf_width_ms", "hf_drop15", "hf_drop40", "hf_lead_ms", "rise_ms", "hf_minus_low"]


def compare(gt: list[tuple], pred: list[tuple]) -> dict:
    """gt / pred: (time, pitch). Offset from a pitch-aware search (±2 s), then onset ±50 ms."""
    import benchmark as bm
    best = (-1, 0.0)
    for off in np.arange(-2.0, 2.0, 0.01):
        k = len(bm.match(gt, [(t + off, m) for t, m in pred[::2]], 0.04, lambda a, b: a == b))
        if k > best[0]:
            best = (k, float(off))
    off = best[1]
    p = sorted((t + off, m) for t, m in pred)
    lo, hi = gt[0][0] - 1, gt[-1][0] + 1
    p = [x for x in p if lo <= x[0] <= hi]
    exact = bm.match(gt, p, 0.05, lambda a, b: a == b)
    pc = bm.match(gt, p, 0.05, lambda a, b: a % 12 == b % 12)
    hit = {i for i, _ in pc}
    reps = [i for i in range(1, len(gt)) if gt[i][1] == gt[i - 1][1] and gt[i][0] - gt[i - 1][0] < REPEAT_S]
    f1 = lambda k: round(2 * k / max(1, len(gt) + len(p)), 4)  # noqa: E731
    return {"offset": round(off, 3), "gt": len(gt), "pred": len(p), "f1": f1(len(exact)), "f1_pc": f1(len(pc)),
            "recall": round(len(pc) / max(1, len(gt)), 4), "precision": round(len(pc) / max(1, len(p)), 4),
            "repeats": len(reps), "repeats_missed": sum(1 for i in reps if i not in hit),
            "matched": [[i, j] for i, j in pc]}


def run_song(song: dict, out: Path, model: str, device: str) -> dict:
    import benchmark as bm
    import stems2midi as s2m
    d = out / "songs" / song["id"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ch = bm.parse_rs_xml(song["xml"])
    y, sr = bass_stem(song, d, model, device)
    t_sep = time.time() - t0
    dbg: dict = {}
    notes = s2m.transcribe_pyin(y, sr, debug=dbg)
    beats, bpm = ch.beats, ch.tempo or 120.0
    notes, _ = s2m.merge_double_attacks(notes, beats, bpm, y, sr)
    notes, n_soft = s2m.split_soft_repeats(notes, y, sr, beats, dbg.get("soft"))
    notes, _ = s2m.drop_offbeat_flicks(notes, beats, bpm)
    gt = [(n.t, n.pitch) for n in ch.notes]
    res = compare(gt, [(n.start, n.pitch) for n in notes]) if gt and notes else {"error": "no notes"}
    slap = []
    try:
        sd = s2m._sibling("slapdetect")
        slap = [[round(a, 2), round(b, 2)] for a, b in sd.detect_sections(y, sr, notes)]
    except Exception:  # noqa: BLE001 — optional
        pass
    att = attack_features(y, sr, [n.t for n in ch.notes])
    np.savez_compressed(
        d / "curves.npz", hop_s=dbg.get("hop_s", 0.0),
        midi_f=np.asarray(dbg.get("midi_f", []), np.float16), rms_db=np.asarray(dbg.get("rms_db", []), np.float16),
        onset_env=np.asarray(dbg.get("onset_env", []), np.float16),
        rise_curve=np.asarray(dbg.get("rise_curve", []), np.float16), attack=att.astype(np.float16))
    res.update({
        "id": song["id"], "version": s2m.__version__, "model": model, "seconds_separate": round(t_sep, 1),
        "seconds_total": round(time.time() - t0, 1), "soft_splits": n_soft, "slap_sections": slap,
        "beats": [round(b, 3) for b in beats],
        "chart": [[round(n.t, 3), n.pitch, n.string, n.fret, round(n.sustain, 3), list(n.tech)] for n in ch.notes],
        "ours": [[round(n.start, 3), round(n.end - n.start, 3), n.pitch] for n in notes],
        "attack_cols": ATTACK_COLS,
    })
    (d / "result.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def run(root: Path, out: Path, model: str, device: str, where: str = "", limit: int = 0,
        shuffle: bool = False, force: bool = False) -> int:
    idx = out / "index.json"
    rows = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() else scan(root, out)
    rows = [r for r in rows if r.get("audio") and r.get("xml") and not r.get("error")]
    for w in [x.strip().lower() for x in where.split(",") if x.strip()]:
        if w == "picked":
            rows = [r for r in rows if r.get("picked")]
        elif w == "fingered":
            rows = [r for r in rows if not r.get("picked")]
        elif w == "slap":
            rows = [r for r in rows if (r.get("techniques") or {}).get("slap") or (r.get("techniques") or {}).get("pop")]
        elif w == "repeats":
            rows = [r for r in rows if (r.get("repeat_share") or 0) >= 0.2]
        else:
            rows = [r for r in rows if w in (r.get("charter", "") + " " + r["id"]).lower()]
    if shuffle:
        random.Random(1).shuffle(rows)
    done = fails = 0
    log = open(out / "run.log", "a", encoding="utf-8")
    for r in rows:
        if limit and done >= limit:
            break
        if (out / "songs" / r["id"] / "result.json").is_file() and not force:
            continue
        print(f"[{done + 1}{'/' + str(limit) if limit else ''}] {r['id']}", flush=True)
        try:
            res = run_song(r, out, model, device)
            msg = (f"  F1 {res.get('f1')} (any octave {res.get('f1_pc')}), repeats missed "
                   f"{res.get('repeats_missed')}/{res.get('repeats')}, {res.get('seconds_total')} s")
            print(msg, flush=True)
            log.write(f"{r['id']}\t{msg.strip()}\n")
            done += 1
        except Exception as e:  # noqa: BLE001 — next song
            fails += 1
            print(f"  failed: {e}", flush=True)
            log.write(f"{r['id']}\tFAILED {type(e).__name__}: {e}\n{traceback.format_exc()}\n")
        log.flush()
    log.close()
    print(f"Done: {done} song(s), {fails} failed. Results in {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("root", help="folder with the unpacked songs (one folder per song)")
        sp.add_argument("--out", help="results folder (default: <root>\\_stems2midi_dataset)")
        if name == "run":
            sp.add_argument("--model", default="roformer", help="separator (default roformer)")
            sp.add_argument("--device", default="auto")
            sp.add_argument("--where", default="", help="picked, fingered, slap, repeats or a charter name; "
                                                        "comma list = all of them")
            sp.add_argument("--limit", type=int, default=0, help="at most this many songs this run")
            sp.add_argument("--shuffle", action="store_true", help="songs in a random (fixed) order")
            sp.add_argument("--force", action="store_true", help="redo songs that already have results")
    if argv is None:
        try:                                   # dataset.bat: the command line as typed (paths with spaces)
            import s2m_config
            argv = s2m_config.cli_argv()
        except Exception:  # noqa: BLE001
            argv = None
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "_stems2midi_dataset"
    if a.cmd == "scan":
        rows = scan(root, out)
        ok = [r for r in rows if not r.get("error")]
        man = sum(1 for r in ok if not r.get("xml"))
        print(f"{len(rows)} bass chart(s): {sum(1 for r in ok if r.get('picked'))} picked, "
              f"{sum(1 for r in ok if (r.get('techniques') or {}).get('slap') or r.get('slap_pop'))} with slap, "
              f"{man} only unpacked (labels from the manifest; import them in DLC Builder to measure), "
              f"{sum(1 for r in ok if r.get('xml') and not r.get('audio'))} without audio, "
              f"{sum(1 for r in rows if r.get('error'))} unreadable → {out / 'index.csv'}")
        return 0
    return run(root, out, a.model, a.device, a.where, a.limit, a.shuffle, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
