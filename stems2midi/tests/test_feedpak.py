"""Tests for feedpak.py (FeedBack package) and audiotags.py (file tags)."""

import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audiotags  # noqa: E402
import feedpak as fp  # noqa: E402
import rsexport as rx  # noqa: E402
from test_rsexport import _payload  # noqa: E402


def _folder(tmp_path, stems=("bass", "backing_no_bass"), vocals=True):
    try:
        rx.load_gp2rs()
        fp.load_song_module()
    except RuntimeError as e:
        pytest.skip(str(e))
    sf = pytest.importorskip("soundfile")
    p = _payload()
    p["source"] = "Delfins - Canção de Engate.mp3"
    (tmp_path / "bass.notes.json").write_text(json.dumps(p), encoding="utf-8")
    rx.write_xml(tmp_path, shift=2.0, title="Canção de Engate", artist="Delfins")
    sr = 8000
    t = np.arange(sr * 8) / sr
    for s in stems:
        sf.write(str(tmp_path / f"{s}.wav"), (0.1 * np.sin(2 * np.pi * 55 * t)).astype(np.float32), sr)
    sf.write(str(tmp_path / "song_lead2s.ogg"), np.zeros(sr * 10, np.float32), sr, format="OGG", subtype="VORBIS")
    if vocals:
        (tmp_path / "vocals_RS2.xml").write_text(
            '<vocals count="2"><vocal time="3.0" note="254" length="0.4" lyric="can-"/>'
            '<vocal time="3.5" note="254" length="0.5" lyric="ção+"/></vocals>', encoding="utf-8")
    (tmp_path / "cover.jpg").write_bytes(b"\xff\xd8\xff" + b"0" * 2000)
    return tmp_path


def test_feedpak_package(tmp_path):
    d = _folder(tmp_path)
    path, warns = fp.build(d, {"artist": "Delfins", "title": "Canção de Engate", "year": "1996"}, 2.0,
                           charter="ALSRC", song_audio="song_lead2s.ogg", model="roformer")
    assert path.name == "Delfins - Canção de Engate.feedpak" and not warns
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    assert {"manifest.yaml", "arrangements/bass.json", "song_timeline.json", "lyrics.json", "cover.jpg",
            "stems/full.ogg", "stems/bass.ogg", "stems/backing.ogg"} <= names
    import yaml
    m = yaml.safe_load(z.read("manifest.yaml"))
    assert m["artist"] == "Delfins" and m["year"] == 1996 and m["authors"][0]["name"] == "ALSRC"
    assert m["arrangements"][0]["type"] == "bass" and m["arrangements"][0]["tuning"] == [0, 0, 0, 0]
    st = {s["id"]: s["default"] for s in m["stems"]}
    assert st == {"full": False, "bass": False, "backing": True}
    assert m["stem_separation"]["model"] == "BS-Roformer-SW"
    wire = json.loads(z.read("arrangements/bass.json"))
    assert wire["notes"] and wire["notes"][0]["t"] >= 2.0            # on the XML's clock (lead-in)
    assert json.loads(z.read("lyrics.json"))[1] == {"t": 3.5, "d": 0.5, "w": "ção+"}
    tl = json.loads(z.read("song_timeline.json"))
    assert tl["version"] == 1 and any(b["measure"] == 1 for b in tl["beats"])
    import soundfile as sf
    with z.open("stems/bass.ogg") as f:
        a, sr = sf.read(f)
    assert abs(len(a) / sr - 10.0) < 0.05                               # 2 s lead-in + 8 s
    # stems reused on a second run
    stamp = (d / fp.CACHE / "bass.ogg").stat().st_mtime_ns
    fp.build(d, {"artist": "Delfins", "title": "Canção de Engate"}, 2.0, song_audio="song_lead2s.ogg")
    assert (d / fp.CACHE / "bass.ogg").stat().st_mtime_ns == stamp


def test_feedpak_full_stem_set_and_loader(tmp_path):
    d = _folder(tmp_path, stems=("drums", "bass", "other", "vocals"), vocals=False)
    path, _ = fp.build(d, {}, 2.0, song_audio="song_lead2s.ogg")
    import yaml
    m = yaml.safe_load(zipfile.ZipFile(path).read("manifest.yaml"))
    assert [s["id"] for s in m["stems"]] == ["full", "drums", "bass", "other", "vocals"]
    assert m["title"] == "Cancao de Engate"                           # from the XML when not given
    lib = fp._lib_dirs()[0]
    if not (lib / "sloppak.py").is_file():
        pytest.skip("FeedBack's sloppak.py not available")
    sys.path.insert(0, str(lib))
    import sloppak
    dlc = tmp_path / "dlc"
    dlc.mkdir()
    (dlc / path.name).write_bytes(path.read_bytes())
    got = sloppak.load_song(path.name, dlc, tmp_path / "cache")
    assert got.song.arrangements[0].notes and got.song.beats


def _id3(frames: dict, cover: bytes = b"") -> bytes:
    body = b""
    for fid, text in frames.items():
        data = b"\x03" + text.encode("utf-8")
        body += fid.encode() + struct.pack(">I", len(data)) + b"\x00\x00" + data
    if cover:
        data = b"\x00image/jpeg\x00\x03\x00" + cover
        body += b"APIC" + struct.pack(">I", len(data)) + b"\x00\x00" + data
    n = len(body)
    size = bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])
    return b"ID3\x03\x00\x00" + size + body + b"\xff\xfb" + b"\x00" * 400


def test_id3_tags_and_cover(tmp_path):
    img = b"\xff\xd8\xff\xe0" + b"x" * 3000
    f = tmp_path / "Meu_Deus_Visualizer.mp3"
    f.write_bytes(_id3({"TPE1": "Plutónio", "TIT2": "Meu_Deus", "TALB": "Sacrifício", "TYER": "2019"}, img))
    assert audiotags.read_tags(f) == {"artist": "Plutónio", "title": "Meu_Deus", "album": "Sacrifício",
                                      "year": "2019"}
    m = audiotags.tag_meta(f, rx.guess_meta(f.name))
    assert (m["artist"], m["title"], m["album"], m["year"]) == ("Plutónio", "Meu Deus", "Sacrifício", "2019")
    # a name with the artist keeps it; the tags only add album / year
    g = tmp_path / "Delfins - Bandeira.mp3"
    g.write_bytes(_id3({"TPE1": "Other", "TIT2": "Else", "TYER": "1998"}))
    m = audiotags.tag_meta(g, rx.guess_meta(g.name))
    assert (m["artist"], m["title"], m["year"]) == ("Delfins", "Bandeira", "1998")
    # the title tag "Artist_-_Title" (video downloads) without an artist tag
    h = tmp_path / "x.mp3"
    h.write_bytes(_id3({"TIT2": "Klepht_-_Embora_Doa"}))
    assert audiotags.tag_meta(h, {"artist": "", "title": "x"})[("artist")] == "Klepht"
    assert audiotags.save_cover(f, tmp_path) == "cover.jpg"
    assert (tmp_path / "cover.jpg").read_bytes() == img
    assert audiotags.save_cover(f, tmp_path) == ""                    # an existing cover is kept
    assert audiotags.read_tags(tmp_path / "missing.mp3") == {}


def test_five_string_tab_back_to_five_strings(tmp_path):
    try:
        rx.load_gp2rs()
        fp.load_song_module()
    except RuntimeError as e:
        pytest.skip(str(e))
    sf = pytest.importorskip("soundfile")
    tun = [23, 28, 33, 38, 43]
    notes = []
    for i in range(16):
        s = [0, 4, 1, 4][i % 4]
        f = [0, 2, 3, 5][i % 4]
        notes.append({"t": round(1 + i * 0.5, 3), "d": 0.4, "m": tun[s] + f, "v": 100, "s": s, "f": f})
    p = {"version": 2, "bpm": 120, "duration": 10, "beats": [1 + i * 0.5 for i in range(16)],
         "tuning": {"strings": tun, "offsets": [0] * 5}, "notes": notes}
    (tmp_path / "bass.notes.json").write_text(json.dumps(p), encoding="utf-8")
    rx.write_xml(tmp_path, shift=2.0, title="T", artist="A")
    sf.write(str(tmp_path / "song_lead2s.ogg"), np.zeros(8000 * 10, np.float32), 8000, format="OGG",
             subtype="VORBIS")
    path, warns = fp.build(tmp_path, {}, 2.0, song_audio="song_lead2s.ogg")
    assert any("5-string" in w for w in warns)
    z = zipfile.ZipFile(path)
    wire = json.loads(z.read("arrangements/bass.json"))
    assert wire["tuning"] == [0, 0, 0, 0, 0] and not wire["centOffset"]
    got = sorted((round(n["t"] - 2.0, 1), [23, 28, 33, 38, 43][n["s"]] + n["f"], n["s"]) for n in wire["notes"])
    assert [(t, m) for t, m, _s in got] == [(round(n["t"], 1), n["m"]) for n in notes]
    assert {s for _t, _m, s in got} == {0, 1, 4}


def test_five_string_keeps_the_recordings_cents(tmp_path):
    try:
        rx.load_gp2rs()
        fp.load_song_module()
    except RuntimeError as e:
        pytest.skip(str(e))
    sf = pytest.importorskip("soundfile")
    tun = [23, 28, 33, 38, 43]
    notes = []
    for i in range(16):
        s = [0, 4, 1, 4][i % 4]
        f = [0, 2, 3, 5][i % 4]
        notes.append({"t": round(1 + i * 0.5, 3), "d": 0.4, "m": tun[s] + f, "v": 100, "s": s, "f": f})
    p = {"version": 2, "bpm": 120, "duration": 10, "beats": [1 + i * 0.5 for i in range(16)],
         "tuning": {"strings": tun, "offsets": [0] * 5}, "notes": notes, "tuning_cents": 30}
    (tmp_path / "bass.notes.json").write_text(json.dumps(p), encoding="utf-8")
    rx.write_xml(tmp_path, shift=2.0, title="T", artist="A")
    sf.write(str(tmp_path / "song_lead2s.ogg"), np.zeros(8000 * 10, np.float32), 8000, format="OGG",
             subtype="VORBIS")
    path, warns = fp.build(tmp_path, {}, 2.0, song_audio="song_lead2s.ogg")
    assert any("5-string" in w for w in warns)
    z = zipfile.ZipFile(path)
    wire = json.loads(z.read("arrangements/bass.json"))
    assert wire["tuning"] == [0, 0, 0, 0, 0] and wire["centOffset"] == 30
    got = sorted((round(n["t"] - 2.0, 1), [23, 28, 33, 38, 43][n["s"]] + n["f"], n["s"]) for n in wire["notes"])
    assert [(t, m) for t, m, _s in got] == [(round(n["t"], 1), n["m"]) for n in notes]
    assert {s for _t, _m, s in got} == {0, 1, 4}



def test_kept_stems_and_the_rest_as_other(tmp_path):
    sf = pytest.importorskip("soundfile")
    sr = 8000
    sig = {k: np.full((sr, 1), v, np.float32) for k, v in
           (("bass", 0.1), ("guitar", 0.2), ("drums", 0.05), ("vocals", 0.15), ("other", 0.07))}
    for k in ("bass", "guitar", "drums", "vocals"):
        sf.write(str(tmp_path / f"{k}.wav"), sig[k], sr)
    back = sig["guitar"] + sig["drums"] + sig["vocals"] + sig["other"]
    sf.write(str(tmp_path / "backing_no_bass.wav"), back, sr)
    plan = fp.stem_plan(tmp_path)
    assert [k for k, _ in plan] == ["bass", "drums", "vocals", "guitar", "other"]
    srcs = dict(plan)["other"]
    fp.encode_ogg(srcs, tmp_path / "o.ogg", 0.0)
    y, _ = sf.read(str(tmp_path / "o.ogg"), dtype="float32")
    assert abs(float(np.median(y)) - 0.07) < 0.01            # what wasn't kept
