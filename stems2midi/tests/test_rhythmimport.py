"""rhythmimport.py — a Rhythm arrangement (chords) from a Guitar Pro tab, lined up with the guitar stem."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

gp = pytest.importorskip("guitarpro")
import rhythm  # noqa: E402
import rhythmimport as ri  # noqa: E402
import rsexport as rx  # noqa: E402


def _tab(path, bpm=120.0, bars=12):
    """A strummed tab: 2 bars G, 2 bars C, …; down-up 1/8s, the last 1/8 a muted up-stroke."""
    step = 60.0 / bpm
    beat_map = [(round(i * step, 4), (i // 4) + 1 if i % 4 == 0 else -1) for i in range(bars * 4 + 1)]
    chords = [(k * 8 * step, "G" if k % 2 == 0 else "C") for k in range(bars // 2)]
    song = rhythm.build(beat_map, chords, rhythm.parse_strum("D.U.D.U.D.U.D.P."))
    gp.write(song, str(path))
    return step


CHORD_HZ = {"G": (98.0, 123.5, 146.8, 196.0, 246.9), "C": (130.8, 164.8, 196.0, 261.6, 329.6)}


def _stem(strums, sr=22050, dur=40.0):
    """Strums [(time, chord name or None = muted)]: a click and, unless muted, the chord ringing."""
    t = np.arange(int(sr * dur)) / sr
    y = np.zeros_like(t)
    rng = np.random.default_rng(0)
    for a, name in strums:
        i = int(a * sr)
        n = min(int(0.24 * sr), len(y) - i)
        seg = t[:n]
        if name:
            env = np.exp(-seg * 8)
            for f in CHORD_HZ[name]:
                y[i:i + n] += 0.12 * env * np.sin(2 * np.pi * f * seg)
        y[i:i + 60] += 0.3 * rng.standard_normal(len(y[i:i + 60])) * np.exp(-np.arange(len(y[i:i + 60])) / 20)
    return y.astype(np.float32)


def test_rhythm_xml_from_a_tab(tmp_path):
    tab = tmp_path / "song.gp5"
    step = _tab(tab)
    lag = 1.5                                           # the song starts 1.5 s into the stem
    tab_xml = ET.fromstring(ri.track_xml(tab, 0))
    tpl = [t.get("chordName") for t in tab_xml.findall("chordTemplates/chordTemplate")]
    strums = [(lag + float(c.get("time")), None if all(n.get("mute") == "1" for n in c.findall("chordNote"))
               else tpl[int(c.get("chordId"))]) for c in tab_xml.iter("chord")]
    sf = pytest.importorskip("soundfile")
    folder = tmp_path / "Band - Song_stems"
    folder.mkdir()
    sf.write(str(folder / "guitar.wav"), _stem(strums), 22050)
    (folder / "bass.notes.json").write_text(json.dumps({"artist": "Band", "title": "Song"}), encoding="utf-8")
    out, rep = ri.write_folder(folder, tab)
    root = ET.parse(out).getroot()
    assert root.findtext("arrangement") == "Rhythm" and root.findtext("title") == "Song"
    assert root.find("arrangementProperties").get("pathRhythm") == "1"
    names = [t.get("chordName") for t in root.findall("chordTemplates/chordTemplate")]
    assert "G" in names and "C" in names
    chords = root.findall(".//chords/chord")
    assert len(chords) == rep["chords"] >= 80
    assert {c.get("strum") for c in chords} == {"up", "down"}
    assert any(all(n.get("mute") == "1" for n in c.findall("chordNote")) for c in chords)   # passagem
    assert len(root.findall(".//handShapes/handShape")) >= 5
    first = min(float(c.get("time")) for c in chords if c.get("strum") == "down")
    assert abs(first - (lag - rx.ADVANCE_S)) < 0.06       # on the stem's first strum
    assert "Rhythm" in ri.report_line(rep)


def test_split_guitars_finds_the_chord_track(tmp_path):
    tab = tmp_path / "song.gp5"
    _tab(tab)
    rh, ld = ri.split_guitars(tab)
    assert rh is not None and ld is None                # one guitar track, mostly chords → rhythm
    assert ri.chord_share(ri.track_xml(tab, rh["index"])) > 0.8


def test_time_map_carries_on_past_the_ends():
    f = ri.time_map([1.0, 2.0, 3.0, 4.0], [11.0, 12.0, 13.1, 14.1])
    assert float(f(2.5)) == pytest.approx(12.55)
    assert float(f(0.0)) < 11.0 and float(f(5.0)) > 14.1


def test_web_form_rhythm_tab():
    import routes
    o = routes.parse_options({"rhythm_track": "2"})
    o["rhythm_notes_from"] = "/jobs/x/rhythm_notes_from.gp5"
    cmd = routes.build_command("python", Path("in.mp3"), Path("out"), o)
    assert "--rhythm-notes-from=/jobs/x/rhythm_notes_from.gp5" in cmd and "--rhythm-track=2" in cmd


def test_gp_option_assigns_the_tracks(tmp_path, capsys):
    import stems2midi as s2m
    tab = tmp_path / "song.gp5"
    _tab(tab)
    try:
        rc = s2m.main([str(tmp_path / "missing.mp3"), "--gp", str(tab), "--no-pause"])
    except SystemExit as e:
        rc = e.code
    assert rc != 0
    out = capsys.readouterr().out
    assert "rhythm = track 1 'Rhythm guitar'" in out and "lead =" not in out


def test_fit_timeline_empty_count_and_ending():
    x = ET.fromstring("""<song><songLength>20.000</songLength>
      <ebeats>""" + "".join(f'<ebeat time="{i * 0.5:.3f}" measure="{i // 4 + 1 if i % 4 == 0 else -1}"/>'
                            for i in range(41)) + """</ebeats>
      <phraseIterations><phraseIteration time="0.000" phraseId="0"/><phraseIteration time="4.000" phraseId="1"/>
        <phraseIteration time="12.000" phraseId="2"/></phraseIterations>
      <sections><section name="riff" number="1" startTime="4.000"/><section name="noguitar" number="1" startTime="12.000"/></sections>
      <levels><level difficulty="0"><notes count="0"/><chords count="4">
        <chord time="2.600" chordId="0"/><chord time="6.000" chordId="0"/><chord time="13.000" chordId="0"/>
        <chord time="19.990" chordId="0"/></chords></level></levels></song>""")
    fit = ri.fit_timeline(x)
    pis = [float(p.get("time")) for p in x.iter("phraseIteration")]
    secs = {s.get("name"): float(s.get("startTime")) for s in x.iter("section")}
    assert pis[1] == pytest.approx(2.0) and secs["riff"] == pytest.approx(2.0)       # the bar of the first strum
    assert secs["noguitar"] > 13.0 and pis[2] == secs["noguitar"]                    # after the last strum
    assert [float(c.get("time")) for c in x.iter("chord")] == [2.6, 6.0, 13.0] and fit["dropped"] == 1
