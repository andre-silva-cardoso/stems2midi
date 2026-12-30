"""Tests for rsexport.py — transcription → Rocksmith 2014 bass XML."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rsexport as rx  # noqa: E402


def _gp2rs_or_skip():
    try:
        return rx.load_gp2rs()
    except RuntimeError as e:
        pytest.skip(str(e))


def _payload(n_bars=6, bpm=120.0, jitter=0.0, tech=None):
    """A bass line: root on beat 1 (long, low), passing notes on 2-4."""
    per = 60 / bpm
    t0 = 1.0
    rng = np.random.default_rng(1)
    beats = [round(t0 + i * per + (rng.normal(0, jitter) if jitter else 0), 4) for i in range(n_bars * 4)]
    notes = []
    for i in range(n_bars * 4):
        t = t0 + i * per
        down = i % 4 == 0
        notes.append({"t": round(t, 4), "d": round(per * (0.9 if down else 0.4), 4),
                      "m": 28 if down else 40, "v": 110 if down else 80,
                      "s": 0 if down else 2, "f": 0 if down else 2})
    notes[5]["lg"] = 1                      # D2 fret 2 → hammer-on? (prev note is on another string)
    notes.insert(6, {"t": notes[5]["t"] + 0.2, "d": 0.1, "m": 42, "v": 70, "s": 2, "f": 4, "lg": 1})
    if tech:
        for n in notes[:8]:
            n["tech"] = "slap" if n["s"] < 2 else "pop"
    return {"version": 2, "bpm": bpm, "duration": t0 + n_bars * 4 * per + 2, "beats": beats,
            "tuning": {"strings": [28, 33, 38, 43], "offsets": [0, 0, 0, 0]},
            "anchors": [{"t": 1.0, "f": 1, "w": 4}], "notes": notes}


def test_regularize_fills_gaps_and_drops_doubles():
    b = np.array([0, .5, 1.0, 1.02, 1.5, 2.5, 3.0])
    r = rx._regularize(b)
    assert np.allclose(np.diff(r), 0.5, atol=0.03)
    assert len(r) == 7


def test_beat_map_downbeats_and_coverage():
    p = _payload(jitter=0.01)
    bm = rx.make_beat_map(p["beats"], p["bpm"], p["notes"], p["duration"])
    times = np.array([t for t, _ in bm])
    assert times[0] >= 0 and times[-1] >= p["duration"] - 0.5
    assert np.allclose(np.diff(times), 0.5, atol=0.02)          # smoothed: no wobble
    downs = [t for t, m in bm if m > 0]
    assert any(abs(d - 1.0) < 0.02 for d in downs)              # bar starts on the low root
    assert [m for _, m in bm if m > 0] == list(range(1, len(downs) + 1))


def test_beat_map_constant_without_tracked_beats():
    p = _payload()
    bm = rx.make_beat_map([], 120.0, p["notes"], p["duration"])
    assert np.allclose(np.diff([t for t, _ in bm]), 0.5, atol=1e-6)


def test_export_xml_structure(tmp_path):
    _gp2rs_or_skip()
    p = _payload(tech=True)
    xml_text, warns = rx.export_xml(p, title="Canção", artist="Delfins", album="X", year="1996")
    root = ET.fromstring(xml_text.encode("utf-8"))
    assert root.tag == "song" and root.get("version") == "7"
    assert root.findtext("title") == "Canção" and root.findtext("albumYear") == "1996"
    assert float(root.findtext("offset")) == pytest.approx(-float(root.findtext("startBeat")), abs=1e-3)
    tun = root.find("tuning")
    assert tun.get("stringCount") == "4" and tun.get("string0") == "0"
    notes = root.findall("levels/level/notes/note")
    assert len(notes) == len(p["notes"])
    assert sum(n.get("slap") == "1" for n in notes) and sum(n.get("pluck") == "1" for n in notes)
    assert notes[6].get("hammerOn") == "1"                       # same string, higher fret, legato
    assert notes[5].get("hammerOn") == "0"                       # legato but came from another string
    assert notes[0].get("sustain") != "0.000" and notes[1].get("sustain") == "0.000"
    phrases = [ph.get("name") for ph in root.findall("phrases/phrase")]
    assert phrases[0] == "COUNT" and phrases[-1] == "END" and "riff1" in phrases
    its = root.findall("phraseIterations/phraseIteration")
    assert [float(i.get("time")) for i in its] == sorted(float(i.get("time")) for i in its)
    assert root.find("sections/section[@name='riff']") is not None
    props = root.find("arrangementProperties")
    assert props.get("pathBass") == "1" and props.get("slapPop") == "1" and props.get("hopo") == "1"
    assert root.findall("levels/level/anchors/anchor")
    assert not warns


def test_export_reads_back_in_feedback(tmp_path):
    gp2rs = _gp2rs_or_skip()
    lib = [d for d in rx._lib_dirs() if (d / "song.py").is_file()]
    if lib and str(lib[0]) not in sys.path:
        sys.path.insert(0, str(lib[0]))
    try:
        import song
    except ImportError:
        pytest.skip("FeedBack lib/song.py not importable")
    x = tmp_path / "arr.xml"
    x.write_text(rx.export_xml(_payload(tech=True), title="t")[0], encoding="utf-8")
    arr = song.parse_arrangement(str(x))
    assert len(arr.notes) == 25 and arr.path_bass
    assert any(n.slap for n in arr.notes) and any(n.pluck for n in arr.notes)
    assert gp2rs  # used


def test_export_needs_tab():
    _gp2rs_or_skip()
    with pytest.raises(ValueError):
        rx.export_xml({"bpm": 120, "notes": [{"t": 0, "d": 1, "m": 40, "v": 90}]})


def test_five_string_becomes_four_string_b_standard():
    _gp2rs_or_skip()
    p = _payload()
    p["tuning"] = {"strings": [23, 28, 33, 38, 43], "offsets": [0, 0, 0, 0, 0]}
    p["notes"][1].update(s=4, f=2)                 # A2 on the G string …
    p["notes"][2].update(s=0, f=0)                 # … and a low B
    xml, warns = rx.export_xml(p)
    assert any("B standard" in w and "+7 +7 +7 +7" in w and "-1200" in w for w in warns)
    root = ET.fromstring(xml.encode("utf-8"))
    tun = root.find("tuning")
    assert tun.get("stringCount") in (None, "4") or int(tun.get("stringCount")) == 4
    assert [int(tun.get(f"string{i}")) for i in range(4)] == [7, 7, 7, 7]      # as in 5-string CDLC
    assert root.findtext("centOffset") == "-1200"
    notes = root.findall("./levels/level/notes/note")
    assert max(int(n.get("string")) for n in notes) <= 3
    t1 = round(p["notes"][1]["t"] - rx.ADVANCE_S, 3)
    moved = [n for n in notes if abs(float(n.get("time")) - t1) < 0.002]
    assert moved and moved[0].get("string") == "3" and moved[0].get("fret") == "7"   # D string, fret 7 = A2
    assert all(int(a.get("fret")) >= 1 for a in root.iter("anchor"))


def test_cli(tmp_path):
    _gp2rs_or_skip()
    src = tmp_path / "bass.notes.json"
    src.write_text(json.dumps(_payload()), encoding="utf-8")
    assert rx.main([str(src), "--artist", "A", "--title", "B"]) == 0
    out = tmp_path / rx.XML_NAME
    assert ET.parse(out).getroot().findtext("artistName") == "A"


def test_works_without_numpy_and_guitarpro(tmp_path):
    """The export must run in any Python: FeedBack's (no numpy?) or the
    engine's (no PyGuitarPro)."""
    import subprocess
    _gp2rs_or_skip()
    src = tmp_path / "bass.notes.json"
    src.write_text(json.dumps(_payload(tech=True)), encoding="utf-8")
    code = (
        "import sys; sys.modules['numpy'] = None; sys.modules['guitarpro'] = None; "
        f"sys.path.insert(0, {str(Path(rx.__file__).parent)!r}); "
        "import rsexport; sys.modules.pop('guitarpro'); sys.modules['guitarpro'] = None; "
        f"print(rsexport.write_xml({str(tmp_path)!r})[0])"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / rx.XML_NAME).is_file()


def test_write_xml_folder_and_meta_from_file_name(tmp_path):
    _gp2rs_or_skip()
    p = _payload()
    p["source"] = "Delfins - Canção de Engate.mp3"
    (tmp_path / "bass.notes.json").write_text(json.dumps(p), encoding="utf-8")
    out, _ = rx.write_xml(tmp_path, year="1996")
    root = ET.parse(out).getroot()
    assert out.name == "bass_RS2.xml"
    assert root.findtext("artistName") == "Delfins" and root.findtext("title") == "Cancao de Engate"   # plain letters for EOF / Builder
    assert root.findtext("albumYear") == "1996"
    out2, _ = rx.write_xml(tmp_path / "bass.notes.json", tmp_path / "x.xml", title="Outro")
    assert ET.parse(out2).getroot().findtext("title") == "Outro"


def test_guess_meta():
    assert rx.guess_meta("A - B - C.mp3") == {"artist": "A", "title": "B - C"}
    assert rx.guess_meta("song.wav") == {"artist": "", "title": "song"}


def _eof_ms(text):
    """EOF's parse_xml_rs_timestamp(): digits after the point are read as
    milliseconds, padded to 3 but never cut."""
    whole, _, frac = text.partition(".")
    return int(whole or 0) * 1000 + (int(frac.ljust(3, "0")) if frac else 0)


def test_times_read_by_eof_like_rocksmith():
    """EOF reads 0.314906 as 314.906 s: every time must have ≤ 3 decimals,
    and once read the EOF way no note may sit before the first beat."""
    _gp2rs_or_skip()
    p = _payload(jitter=0.01)
    p["beats"] = [b + 0.000123 for b in p["beats"]]
    root = ET.fromstring(rx.export_xml(p, shift=4.6)[0].encode())
    times = [e.get("time") for e in root.iter("ebeat")] + [root.findtext("startBeat")]
    times += [n.get("time") for n in root.iter("note")] + [n.get("sustain") for n in root.iter("note")]
    assert all(len(t.partition(".")[2]) <= 3 for t in times), [t for t in times if len(t.partition(".")[2]) > 3][:3]
    beats = [_eof_ms(e.get("time")) for e in root.iter("ebeat")]
    assert beats == sorted(beats)
    assert min(_eof_ms(n.get("time")) for n in root.iter("note")) >= beats[0]


def test_shift_moves_notes_and_beats():
    _gp2rs_or_skip()
    p = _payload()
    r0 = ET.fromstring(rx.export_xml(p)[0].encode())
    r1 = ET.fromstring(rx.export_xml(p, shift=4.6)[0].encode())
    n0 = [float(n.get("time")) for n in r0.iter("note")]
    n1 = [float(n.get("time")) for n in r1.iter("note")]
    assert all(abs(b - a - 4.6) < 0.002 for a, b in zip(n0, n1))
    d0 = [float(e.get("time")) for e in r0.iter("ebeat") if e.get("measure") != "-1"]
    d1 = [float(e.get("time")) for e in r1.iter("ebeat") if e.get("measure") != "-1"]
    assert any(abs(t - (d0[0] + 4.6)) < 0.01 for t in d1)          # same bar lines, later
    assert float(r1.findtext("songLength")) >= float(r0.findtext("songLength")) + 4.5


def test_metadata_without_accents_for_eof_and_builder():
    _gp2rs_or_skip()
    pl = _payload()
    xml, _w = rx.render(pl, title="Canção de Engate", artist="Xutos & Pontapés", album="Ao Vivo — Lisboa")
    assert "<title>Cancao de Engate</title>" in xml
    assert "<artistName>Xutos &amp; Pontapes</artistName>" in xml
    assert "<albumName>Ao Vivo - Lisboa</albumName>" in xml
    xml2, _w = rx.render(pl, title="Canção", keep_accents=True)
    assert "<title>Canção</title>" in xml2


def test_five_string_part_also_as_rhythm(tmp_path):
    _gp2rs_or_skip()
    p = _payload(n_bars=8)
    p["tuning"] = {"strings": [23, 28, 33, 38, 43], "offsets": [0, 0, 0, 0, 0]}
    for n in p["notes"][::2]:
        n.update(s=4, f=2, tech="pop")                  # many notes on the G string
    assert rx.wants_rhythm5(p) and not rx.wants_rhythm5(p, "bass")
    (tmp_path / "bass.notes.json").write_text(json.dumps(p), encoding="utf-8")
    out, warns = rx.write_xml(tmp_path, title="T", artist="A")
    assert any(rx.RHYTHM_XML in w for w in warns)
    r = ET.parse(str(tmp_path / rx.RHYTHM_XML)).getroot()
    assert r.findtext("arrangement") == "Rhythm" and r.findtext("centOffset") == "-1200"
    t = r.find("tuning")
    assert [int(t.get(f"string{i}")) for i in range(6)] == [-5, -5, -5, -5, -4, -9]
    props = r.find("arrangementProperties")
    assert props.get("pathRhythm") == "1" and props.get("pathBass") == "0" and props.get("bonusArr") == "1"
    assert r.findtext("tonebase") == "bass"
    notes = r.findall("./levels/level/notes/note")
    assert {n.get("string") for n in notes} >= {"4"} and not any(n.get("slap") or n.get("pluck") for n in notes)
    b = ET.parse(str(out)).getroot()                    # the bass XML stays 4-string
    assert max(int(n.get("string")) for n in b.iter("note")) <= 3
    few = _payload()
    few["tuning"] = {"strings": [23, 28, 33, 38, 43], "offsets": [0, 0, 0, 0, 0]}
    few["notes"][0].update(s=4, f=1)
    assert not rx.wants_rhythm5(few) and rx.wants_rhythm5(few, "rhythm")


def test_names_without_what_stem_separators_add():
    import rsexport as rx
    assert rx.guess_meta("Delfins - Bandeira-bass-E minor-130bpm-442hz v2.musicxml") == \
        {"artist": "Delfins", "title": "Bandeira"}
    assert rx.guess_meta("Delfins - Bandeira-bass-E-minor-130bpm.mp3")["title"] == "Bandeira"
    assert rx.clean_name("Delfins - 1 lugar ao sol-bass-G minor-110bpm-442hz") == "Delfins - 1 lugar ao sol"
    assert rx.clean_name("Queen - Who Wants to Live Forever (Bass)") == "Queen - Who Wants to Live Forever"
    assert rx.guess_meta("Jay-Z - 99 Problems.mp3") == {"artist": "Jay-Z", "title": "99 Problems"}
    assert rx.guess_meta("a-ha - Take On Me.wav") == {"artist": "a-ha", "title": "Take On Me"}
    assert rx.guess_meta("05 - Sétima Legião - Auto de Fé - Noutro Lugar.mp3") == \
        {"artist": "Sétima Legião", "album": "Auto de Fé", "title": "Noutro Lugar"}
    assert rx.guess_meta("Band - Song - Live 1986.mp3") == {"artist": "Band", "title": "Song - Live 1986"}


def test_lead_from_the_guitar_stem(tmp_path):
    pytest = __import__("pytest")
    pytest.importorskip("librosa")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("mido")
    import stems2midi as s2m
    sr = 22050
    beat = 60 / 100
    melody = [64, 67, 69, 71, 72, 71, 69, 67] * 2                  # E4 G4 A4 B4 C5 …
    y = np.zeros(int(sr * (1 + len(melody) * beat / 2 + 2)), np.float32)
    for k, m in enumerate(melody):
        t = np.arange(int(sr * beat / 2 * 0.9)) / sr
        f = 440 * 2 ** ((m - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3)) * np.exp(-t * 4) * 0.3
        i = int(sr * (1 + k * beat / 2))
        y[i:i + len(tone)] += tone.astype(np.float32)
    src = tmp_path / "Band - Solo.wav"
    sf.write(str(src), y, sr)
    res = s2m.run_pipeline(src, tmp_path / "out", s2m.Options(skip_separation=True, midi_stems=("guitar",), lead=True,
                                                              bpm=100, review=False, suggest=False))
    out = tmp_path / "out"
    assert res.rsxml.get("guitar") == "lead_RS2.xml" and not (out / "bass_RS2.xml").exists()
    root = ET.parse(str(out / "lead_RS2.xml")).getroot()
    assert root.findtext("arrangement") == "Lead"
    props = root.find("arrangementProperties")
    assert props.get("pathLead") == "1" and props.get("pathBass") == "0" and props.get("represent") == "1"
    assert root.find("tuning").get("string5") == "0" and root.find("tonebase") is None
    notes = root.findall("levels/level/notes/note")
    base = [40, 45, 50, 55, 59, 64]
    pitches = [base[int(n.get("string"))] + int(n.get("fret")) for n in notes]
    assert len(notes) >= 0.9 * len(melody) and sum(p in melody for p in pitches) >= 0.9 * len(pitches)
    data = json.loads((out / "guitar.notes.json").read_text())
    assert data["arrangement"] == "Lead" and data["tuning"]["offsets"] == [0] * 6


def test_lead_uses_the_bass_bars(tmp_path):
    import rsexport as rx
    beats = [0.31 + 0.5 * i for i in range(64)]
    bass = {"bpm": 120.0, "beats": beats, "duration": 33.0, "source": "A - B.mp3",
            "tuning": {"strings": [28, 33, 38, 43], "offsets": [0, 0, 0, 0]},
            "notes": [{"t": 0.33 + 0.5 * i, "d": 0.3, "m": 40, "s": 0, "f": 12} for i in range(60)]}
    lead = {"bpm": 120.0, "beats": beats, "duration": 33.0, "source": "A - B.mp3", "arrangement": "Lead",
            "tuning": {"strings": [40, 45, 50, 55, 59, 64], "offsets": [0] * 6},
            "notes": [{"t": 1.07 + 0.75 * i, "d": 0.3, "m": 64, "s": 5, "f": 0} for i in range(42)]}
    (tmp_path / "bass.notes.json").write_text(json.dumps(bass))
    (tmp_path / "guitar.notes.json").write_text(json.dumps(lead))
    bx, _ = rx.write_xml(tmp_path / "bass.notes.json", shift=5.0)
    lx, _ = rx.write_xml(tmp_path / "guitar.notes.json", tmp_path / "lead_RS2.xml", shift=5.0)
    eb = lambda p: [(e.get("time"), e.get("measure")) for e in ET.parse(str(p)).getroot().iter("ebeat")]   # noqa: E731
    b, l_ = eb(bx), eb(lx)
    assert l_[:len(b)] == b[:len(l_)] and len(l_) >= len(b) - 1
    assert ET.parse(str(lx)).getroot().findtext("offset") == ET.parse(str(bx)).getroot().findtext("offset")


def test_names_from_downloads_with_underscores_and_dashes():
    g = lambda n: rx.guess_meta(n)
    assert g("Plutonio_-_Meu_Deus__Visual_128k.mp3") == {"artist": "Plutonio", "title": "Meu Deus"}
    assert g("Delfins_Lugar-ao-Sol.mp3") == {"artist": "Delfins", "title": "Lugar ao Sol"}
    assert g("Delfins_Lugar-ao-Sol-bass-G-minor-110bpm.wav") == {"artist": "Delfins", "title": "Lugar ao Sol"}
    assert g("Xutos-e-Pontapes_A-Minha-Casinha_(Official-Video).mp3") == \
        {"artist": "Xutos e Pontapes", "title": "A Minha Casinha"}
    assert g("Delfins_Bandeira.mp3") == {"artist": "Delfins", "title": "Bandeira"}
    assert g("Queen - Bohemian Rhapsody (Official Video) [HD].mp3") == {"artist": "Queen", "title": "Bohemian Rhapsody"}
    assert g("Queen - Bohemian Rhapsody (Remastered 2011).mp3")["title"] == "Bohemian Rhapsody"
    assert g("The Buggles - Video Killed the Radio Star.mp3")["title"] == "Video Killed the Radio Star"
    assert g("Jay-Z - 99 Problems.mp3") == {"artist": "Jay-Z", "title": "99 Problems"}


def test_bar_lines_from_tracked_downbeats():
    p = _payload()
    bm = rx.make_beat_map(p["beats"], p["bpm"], p["notes"], p["duration"])
    first = next(t for t, m in bm if m == 1)
    # a tracker saying the bars start one beat later wins over the notes
    downs = [b for i, b in enumerate(p["beats"]) if i % 4 == 1]
    bm2 = rx.make_beat_map(p["beats"], p["bpm"], p["notes"], p["duration"], downbeats=downs)
    first2 = next(t for t, m in bm2 if m == 1)
    assert abs((first2 - first) % 2.0 - 0.5) < 0.02 or abs(first2 - first - 0.5) < 0.02
    assert any(abs(t - downs[0]) < 0.02 and m > 0 for t, m in bm2)
    # too few or scattered downbeats: the notes decide
    bm3 = rx.make_beat_map(p["beats"], p["bpm"], p["notes"], p["duration"], downbeats=downs[:2])
    assert bm3 == bm


def test_picked_bass_sets_bass_pick():
    _gp2rs_or_skip()
    p = _payload()
    root = ET.fromstring(rx.export_xml(p)[0].encode("utf-8"))
    assert root.find("arrangementProperties").get("bassPick") == "0"
    p["picked"] = True
    root = ET.fromstring(rx.export_xml(p)[0].encode("utf-8"))
    ap = root.find("arrangementProperties")
    assert ap.get("bassPick") == "1" and ap.get("fingerPicking") == "0"


def test_dataset_scan_finds_bass_charts(tmp_path):
    _gp2rs_or_skip()
    import dataset
    p = _payload()
    p["picked"] = True
    song = tmp_path / "root" / "Shotfirer" / "Band_Song_v1_p"
    (song / "songs" / "arr").mkdir(parents=True)
    (song / "audio").mkdir()
    (song / "songs" / "arr" / "band_bass.xml").write_text(rx.export_xml(p, title="Song", artist="Band")[0],
                                                          encoding="utf-8")
    (song / "audio" / "song.ogg").write_bytes(b"x" * 100)
    (song / "audio" / "song_preview.ogg").write_bytes(b"x" * 500)
    rows = dataset.scan(tmp_path / "root", tmp_path / "out")
    assert len(rows) == 1
    r = rows[0]
    assert r["id"] == "Shotfirer__Band_Song_v1_p" and r["charter"] == "Shotfirer"
    assert r["picked"] is True and r["audio"].endswith("song.ogg") and r["notes"] == len(p["notes"])
    assert (tmp_path / "out" / "index.csv").is_file()


def test_dataset_scan_reads_labels_from_a_raw_unpack(tmp_path):
    import json as _json
    import dataset
    m = tmp_path / "root" / "Dell" / "Band_Song_p" / "manifests" / "songs_dlc_x"
    m.mkdir(parents=True)
    attrs = {"ArrangementName": "Bass", "ArtistName": "Band", "SongName": "Song", "NotesHard": 500,
             "SongAverageTempo": 100, "ArrangementProperties": {"bassPick": 1, "slapPop": 1, "pathBass": 1}}
    (m / "x_bass.json").write_text(_json.dumps({"Entries": {"a": {"Attributes": attrs}}}), encoding="utf-8")
    rows = dataset.scan(tmp_path / "root", tmp_path / "out")
    assert len(rows) == 1 and rows[0]["xml"] == "" and rows[0]["charter"] == "Dell"
    assert rows[0]["picked"] is True and rows[0]["slap_pop"] == 1 and rows[0]["notes"] == 500
