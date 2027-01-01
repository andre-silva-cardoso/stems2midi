"""Notes marked as wrong while playing in FeedBack (marks.py, routes, --use marks)."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import marks as mk  # noqa: E402

SONG = "Klepht - Embora Doa.feedpak"


@pytest.fixture(autouse=True)
def marks_home(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMS2MIDI_MARKS_DIR", str(tmp_path / "home"))
    return tmp_path / "home"


def _marks():
    return [
        {"id": "w-12.5-1-3", "t": 12.5, "kind": "wrong", "bar": 6, "beat": 2,
         "note": {"t": 12.5, "s": 1, "f": 3, "sus": 0, "midi": 36}, "comment": "should be fret 5"},
        {"id": "m-14", "t": 14.0, "kind": "missing", "bar": 7, "beat": 1},
        {"id": "x-20", "t": 20.0, "kind": "miss", "bar": 10, "count": 1, "note": {"t": 20.0, "s": 0, "f": 0}},
        {"id": "x-21", "t": 21.0, "kind": "miss", "bar": 10, "count": 3, "note": {"t": 21.0, "s": 0, "f": 2}},
        {"id": "w-30", "t": 30.0, "kind": "wrong", "bar": 15, "status": "ok", "note": {"t": 30.0, "s": 2, "f": 0}},
        {"id": "bad", "t": "x", "kind": "wrong"},
        {"id": "bad2", "t": 3.0, "kind": "nonsense"},
    ]


def test_save_load_and_list():
    data = mk.save(SONG, "Bass", {"title": "Embora Doa", "artist": "Klepht"}, _marks())
    assert [m["id"] for m in data["marks"]] == ["w-12.5-1-3", "m-14", "x-20", "x-21", "w-30"]   # bad ones out
    again = mk.load(SONG, "Bass")
    assert again["marks"] == data["marks"] and again["song"]["artist"] == "Klepht"
    assert mk.load(SONG, "Lead")["marks"] == []                    # per arrangement
    rows = mk.all_songs()
    assert rows[0]["title"] == "Embora Doa" and (rows[0]["wrong"], rows[0]["missing"], rows[0]["miss"]) == (1, 1, 2)
    assert mk.stem_for("Bass") == "bass" and mk.stem_for("Lead") == "guitar" and mk.stem_for("Rhythm") == "bass"


def test_rhythm_guitar_marks_go_to_rhythm(tmp_path):
    (tmp_path / "rhythm_RS2.xml").write_text("<song/>", encoding="utf-8")
    assert mk.stem_for("Rhythm", tmp_path) == "rhythm" and mk.stem_for("Rhythm 2", tmp_path) == "rhythm"
    assert mk.stem_for("Bass", tmp_path) == "bass"


def test_folder_from_feedpak_or_registry(tmp_path):
    folder = tmp_path / "Klepht_-_Embora_Doa_stems"
    folder.mkdir()
    pak = tmp_path / SONG
    with zipfile.ZipFile(pak, "w") as z:
        z.writestr("manifest.yaml", "title: x\n")
        z.writestr(mk.PACK_INFO, json.dumps({"folder": str(folder), "shift": 5.0}))
    f, info = mk.find_folder(pak, "", "")
    assert f == folder and info["shift"] == 5.0
    other = tmp_path / "other_stems"
    other.mkdir()
    (other / "song_lead5s.ogg").write_bytes(b"")
    mk.register_folder(other, {"artist": "Klépht", "title": "Embora Doa"})
    f, info = mk.find_folder(tmp_path / "Klepht-Embora-Doa_p.psarc", "Klepht", "Embora doa")
    assert f == other.resolve() and info == {}
    assert mk.folder_shift(other, 0.0) == 5.0
    assert mk.find_folder(None, "Klepht", "Outra")[0] is None


def test_export_text_and_bars(tmp_path):
    data = mk.save(SONG, "Bass", {"title": "Embora Doa", "artist": "Klepht"}, _marks())
    files = mk.export(data, tmp_path, shift=5.0)
    assert files == ["bass.marks.json", "bass.marks.txt"]
    text = (tmp_path / "bass.marks.txt").read_text(encoding="utf-8")
    assert "bar   6" in text and "string 2 (A) fret 3 = C2" in text and "should be fret 5" in text
    assert "0:12.5 [0:07.5]" in text and "missing note" in text and "missed while playing ×3" in text
    assert "1 mark(s) set as fine" in text and "1 note(s) missed only once" in text
    assert "Bars: 6-7, 10" in text and "--use marks" in text
    assert mk.marked_bars(tmp_path, "bass") == [6, 7, 10]
    assert mk.marked_bars(tmp_path, "guitar") == []
    assert mk.bar_ranges([3, 4, 5, 9, 11, 12]) == "3-5, 9, 11-12"
    lead = mk.save(SONG, "Lead", {"title": "Embora Doa"}, _marks()[:1])
    assert mk.export(lead, tmp_path) == ["guitar.marks.json", "guitar.marks.txt"]


def test_routes_marks(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import logging
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import routes
    songs = tmp_path / "dlc"
    songs.mkdir()
    folder = tmp_path / "res"
    folder.mkdir()
    with zipfile.ZipFile(songs / SONG, "w") as z:
        z.writestr(mk.PACK_INFO, json.dumps({"folder": str(folder), "shift": 5.0}))
    app = FastAPI()
    routes.setup(app, {"config_dir": tmp_path / "cfg", "log": logging.getLogger("test"),
                       "get_dlc_dir": lambda: str(songs)})
    c = TestClient(app)
    base = "/api/plugins/stems2midi/marks"
    assert c.get(base, params={"file": SONG, "arr": "Bass"}).json()["marks"] == []
    r = c.put(base, json={"file": SONG, "arr": "Bass", "song": {"title": "Embora Doa", "artist": "Klepht"},
                          "marks": _marks()})
    assert r.json() == {"ok": True, "count": 5}
    assert len(c.get(base, params={"file": SONG, "arr": "Bass"}).json()["marks"]) == 5
    assert c.get(base + "/all").json()["songs"][0]["arrangement"] == "Bass"
    j = c.post(base + "/export", json={"file": SONG, "arr": "Bass"}).json()
    assert j["folder"] == str(folder) and j["files"] == ["bass.marks.json", "bass.marks.txt"]
    assert (folder / "bass.marks.txt").is_file() and "[0:07.5]" in j["text"]
    assert c.get(base, params={"file": ""}).status_code == 400
    # a song without a stems2midi folder: the text only
    c.put(base, json={"file": "Other.psarc", "arr": "Bass", "song": {"title": "Nada"}, "marks": _marks()[:1]})
    j = c.post(base + "/export", json={"file": "Other.psarc", "arr": "Bass"}).json()
    assert j["folder"] is None and "No stems2midi result folder" in j["note"] and "bar   6" in j["text"]
    c.put(base, json={"file": "../../etc/passwd", "arr": "Bass", "marks": []})        # stays in the marks dir
    assert not (tmp_path / "etc").exists()


def test_feedpak_knows_its_folder(tmp_path):
    import feedpak as fp
    import test_feedpak as tf
    folder = tf._folder(tmp_path)
    path, _w = fp.build(folder, {"artist": "Band", "title": "Song"}, 2.0, song_audio="song_lead2s.ogg")
    info = mk.pack_info(path)
    assert info["folder"] == str(Path(folder).resolve()) and info["shift"] == 2.0


def test_clear_moves_the_list_to_the_archive():
    mk.save(SONG, "Bass", {"title": "Embora Doa", "chart": "444:123"}, _marks())
    assert mk.load(SONG, "Bass")["song"]["chart"] == "444:123"
    name = mk.clear(SONG, "Bass")
    assert name.endswith(".json") and (mk.marks_dir() / "archive" / name).is_file()
    assert mk.load(SONG, "Bass")["marks"] == [] and mk.all_songs() == []
    assert mk.clear(SONG, "Bass") == ""


def test_route_clear(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import logging
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import routes
    app = FastAPI()
    routes.setup(app, {"config_dir": tmp_path / "cfg", "log": logging.getLogger("test")})
    c = TestClient(app)
    base = "/api/plugins/stems2midi/marks"
    c.put(base, json={"file": SONG, "arr": "Bass", "song": {"title": "T", "chart": "10:5"}, "marks": _marks()})
    assert c.get(base, params={"file": SONG, "arr": "Bass"}).json()["song"]["chart"] == "10:5"
    assert c.post(base + "/clear", json={"file": SONG, "arr": "Bass"}).json()["archived"]
    assert c.get(base, params={"file": SONG, "arr": "Bass"}).json()["marks"] == []
