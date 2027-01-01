"""rhythmimport.py — a Rhythm arrangement (chords) from a Guitar Pro tab, lined up with the guitar stem."""
import json
import re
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
    assert any(c.get("fretHandMute") == "1" for c in chords)                              # passagem
    tpl = root.findall("chordTemplates/chordTemplate")
    n_str = lambda c: sum(int(tpl[int(c.get("chordId"))].get(f"fret{i}", -1)) >= 0 for i in range(6))  # noqa: E731
    assert any(n_str(c) > 3 for c in chords if c.get("strum") == "up")                    # main: as tabbed
    assert root.find("arrangementProperties").get("represent") == "1"
    alt = ET.parse(folder / ri.RHYTHM2_XML).getroot()                                        # both (default)
    assert alt.find("arrangementProperties").get("represent") == "0"
    atpl = alt.findall("chordTemplates/chordTemplate")
    a_str = lambda c: sum(int(atpl[int(c.get("chordId"))].get(f"fret{i}", -1)) >= 0 for i in range(6))  # noqa: E731
    achords = alt.findall(".//chords/chord")
    assert all(a_str(c) == 3 for c in achords if c.get("strum") == "up")                 # alternate: up3
    assert any(a_str(c) > 3 for c in achords if c.get("strum") == "down")
    assert "alternate" in ri.report_line(rep)
    assert sum(1 for c in chords if c.findall("chordNote")) < len(chords) / 3              # repeats are bare
    text = out.read_text(encoding="utf-8")
    assert not re.search(r"<chord [^>]*[^/]>\s*</chord>", text)    # bare chords self-closed (DLC Builder's reader)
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


def test_shapes_modes():
    x = ET.fromstring("""<song><chordTemplates count="1">
      <chordTemplate chordName="G" fret0="3" finger0="2" fret1="2" finger1="1" fret2="0" finger2="-1"
        fret3="0" finger3="-1" fret4="0" finger4="-1" fret5="3" finger5="3"/></chordTemplates>
      <levels><level difficulty="0"><notes count="0"/><chords count="3">
      <chord time="1.000" chordId="0" strum="down">""" + "".join(
        f'<chordNote time="1.000" string="{i}" fret="{f}" sustain="0"/>' for i, f in enumerate([3, 2, 0, 0, 0, 3])) + """
      </chord><chord time="1.250" chordId="0" strum="up">""" + "".join(
        f'<chordNote time="1.250" string="{i}" fret="{f}" sustain="0"/>' for i, f in enumerate([3, 2, 0, 0, 0, 3])) + """
      </chord><chord time="1.500" chordId="0" strum="down"><chordNote time="1.5" string="0" fret="3" mute="1"/>
      <chordNote time="1.5" string="5" fret="3" mute="1"/></chord></chords><handShapes count="0"/>
      <anchors count="0"/></level></levels></song>""")
    assert ri.shape_strums(x, "up3") == 2                 # the up strum and the muted one
    tpl = x.findall("chordTemplates/chordTemplate")
    assert len(tpl) == 2 and [tpl[1].get(f"fret{i}") for i in range(6)] == ["-1", "-1", "-1", "0", "0", "3"]
    assert tpl[1].get("chordName") == "G"
    up = x.findall(".//chord")[1]
    assert sorted(int(n.get("string")) for n in up.findall("chordNote")) == [3, 4, 5]
    assert ri.hand_shapes(x) == 1                         # one frame: the same chord
    assert ri.repeat_chords(x) >= 1 and x.findall(".//chord")[2].get("fretHandMute") == "1"
    assert ri.shape_strums(ET.fromstring(ET.tostring(x)), "full") == 0


def test_rhythm_tone_from_another_project(tmp_path):
    import dlcproject as dp
    other = tmp_path / "Other.rs2dlc"
    other.write_text(json.dumps({"Tones": [{"Key": "AC", "Name": "AC", "GearList": {"Amp": "DI_Amp_TubePre"}},
                                            {"Key": "DIST", "Name": "DIST", "GearList": {}}]}), encoding="utf-8")
    tone = dp.tone_from_project(f"{other}:ac")
    assert tone["Key"] == "AC" and tone["GearList"]["Amp"] == "DI_Amp_TubePre"
    with pytest.raises(ValueError, match="AC, DIST"):
        dp.tone_from_project(f"{other}:clean")
    folder = tmp_path / "f"
    folder.mkdir()
    xml = '<song><title>S</title><artistName>A</artistName><arrangement>{}</arrangement><tuning string0="0"/></song>'
    (folder / "bass_RS2.xml").write_text(xml.format("Bass"), encoding="utf-8")
    (folder / "rhythm_RS2.xml").write_text(xml.format("Rhythm"), encoding="utf-8")
    proj = dp.build(folder, rhythm_tone=tone)
    base = {a["Fields"][0]["XML"]: a["Fields"][0]["BaseTone"] for a in proj["Arrangements"]}
    assert base == {"bass_RS2.xml": "bass_base", "rhythm_RS2.xml": "AC"} and proj["Tones"][0]["Key"] == "AC"


def test_tab_on_the_songs_own_bars_maps_beat_for_beat(tmp_path):
    tab = tmp_path / "song.gp5"
    step = 0.5
    beat_map = [(round(1.0 + i * step * (1 + 0.002 * i), 4), (i // 4) + 1 if i % 4 == 0 else -1) for i in range(49)]
    song = rhythm.build(beat_map, [(0.0, "G")], rhythm.parse_strum("D...D...D...D..."))
    gp.write(song, str(tab))
    root = ET.fromstring(ri.track_xml(tab, 0))
    pair = ri.same_bars(root, beat_map)
    assert pair is not None
    f = ri.time_map(*pair)
    first = min(float(c.get("time")) for c in root.iter("chord"))
    assert float(f(first)) == pytest.approx(1.0, abs=0.01)                 # the first strum on the first beat
    assert ri.same_bars(root, beat_map[:21]) is None                       # other bars: lined up by ear


def test_builtin_acoustic_tone(tmp_path):
    import dlcproject as dp
    t = dp.builtin_tone("Acoustic")
    assert t["Key"] == "acoustic" and t["GearList"]["PrePedal1"]["Key"] == "Pedal_AcousticEmulator"
    assert dp.builtin_tone("nope") is None
    p = dp.write_tone_file(tmp_path, t)
    assert json.loads(p.read_text(encoding="utf-8"))["GearList"]["Amp"]["Key"] == "DI_Amp_TubePre"


def test_web_form_rhythm_draft():
    import routes
    o = routes.parse_options({"rhythm": "true", "chords": "G Cadd9 A", "strum": "D.U.U.D.U.U.D.P.",
                              "rhythm_tone": "acoustic"})
    cmd = routes.build_command("python", Path("in.mp3"), Path("out"), o)
    assert "--rhythm" in cmd and "--chords=G Cadd9 A" in cmd and "--strum=D.U.U.D.U.U.D.P." in cmd
    assert "--rhythm-tone=acoustic" in cmd
    cmd = routes.build_command("python", Path("in.mp3"), Path("out"), routes.parse_options({}))
    assert "--rhythm" not in cmd


def test_unnamed_variants_get_names_and_stay_in_one_hand_shape():
    def tp(name, fr):
        return f'<chordTemplate chordName="{name}" ' + " ".join(f'fret{i}="{f}" finger{i}="-1"' for i, f in enumerate(fr)) + "/>"
    x = ET.fromstring("""<song><tuning string0="0" string1="0" string2="0" string3="0" string4="0" string5="0"/>
      <capo>0</capo><chordTemplates count="3">""" + tp("G", [3, 2, 0, 0, 0, 3]) + tp("", [3, 2, 0, 0, 0, 2])
                      + tp("", [-1, 3, 2, 0, 3, 2]) + tp("Cadd9", [-1, 3, 2, 0, 3, 3]) + """</chordTemplates>
      <levels><level difficulty="0"><notes count="0"/><chords count="4">
      <chord time="1.0" chordId="0"/><chord time="1.25" chordId="1"/><chord time="1.5" chordId="0"/>
      <chord time="1.75" chordId="1"/></chords><handShapes count="0"/><anchors count="0"/></level></levels></song>""")
    assert ri.name_shapes(x) == 2
    names = [t.get("chordName") for t in x.findall("chordTemplates/chordTemplate")]
    assert names == ["G", "Gmaj7", "Cadd9", "Cadd9"]          # the e string on the 2nd: Gmaj7; no chord → its parent
    assert ri.hand_shapes(x) == 1                              # G ↔ Gmaj7 on the top string: one frame
    assert ri.chord_name_of([3, -1, 0, 0, 1, 0], ri.STD6) == "Cadd9/G"


def test_barre_over_open_string_cleared_and_levels_cut():
    x = ET.fromstring("""<song><chordTemplates count="2">
      <chordTemplate chordName="A" fret0="-1" finger0="-1" fret1="0" finger1="-1" fret2="2" finger2="1" fret3="2"
        finger3="1" fret4="2" finger4="1" fret5="0" finger5="-1"/>
      <chordTemplate chordName="Am" fret0="-1" finger0="-1" fret1="0" finger1="-1" fret2="2" finger2="1" fret3="0"
        finger3="-1" fret4="1" finger4="1" fret5="0" finger5="-1"/></chordTemplates>
      <ebeats><ebeat time="0.0" measure="1"/><ebeat time="2.0" measure="2"/><ebeat time="4.0" measure="3"/></ebeats>
      <phraseIterations><phraseIteration time="0.0" phraseId="0"/><phraseIteration time="4.0" phraseId="1"/></phraseIterations>
      <sections><section name="riff" number="1" startTime="4.0"/></sections>
      <levels><level difficulty="0"><notes count="0"/><chords count="1"><chord time="0.5" chordId="0"/></chords>
      <handShapes count="0"/></level>
      <level difficulty="1"><notes count="0"/><chords count="2"><chord time="0.5" chordId="0"/><chord time="2.5" chordId="0"/>
      </chords><handShapes count="0"/></level></levels></song>""")
    assert ri.fix_barres(x) == 1                               # Am: finger 1 over D (2) and B (1) with G open
    fi = [x.findall(".//chordTemplate")[1].get(f"finger{i}") for i in range(6)]
    assert fi == ["-1"] * 6 and x.findall(".//chordTemplate")[0].get("finger2") == "1"
    ri.fit_timeline(x)
    lv0, lv1 = x.findall(".//level")
    assert [c.get("time") for c in lv1.iter("chord")] == ["2.5"]          # nothing left in COUNT in any level


def test_bass_on_the_beat_top_strings_between_and_partial_mutes():
    def tp(name, fr):
        return f'<chordTemplate chordName="{name}" ' + " ".join(f'fret{i}="{f}" finger{i}="-1"' for i, f in enumerate(fr)) + "/>"

    def ch(t, cid, frets, mute=()):
        notes = "".join(f'<chordNote time="{t}" string="{i}" fret="{f}" sustain="0"' + (' mute="1"' if i in mute else "")
                        + "/>" for i, f in enumerate(frets) if f >= 0)
        return f'<chord time="{t}" chordId="{cid}">{notes}</chord>'
    shapes = [("G", [3, 2, 0, 0, 3, 3]), ("", [3, 2, 0, 0, -1, -1]), ("", [-1, -1, -1, 0, 3, 3]),
              ("", [-1, -1, -1, 0, 3, 2]), ("", [3, 2, 0, 0, 3, 2])]
    x = ET.fromstring('<song><tuning string0="0" string1="0" string2="0" string3="0" string4="0" string5="0"/>'
                      '<capo>0</capo><chordTemplates>' + "".join(tp(n, f) for n, f in shapes) + '</chordTemplates>'
                      '<levels><level difficulty="0"><notes count="0"/><chords>'
                      + ch("1.0", 1, shapes[1][1]) + ch("1.25", 2, shapes[2][1]) + ch("1.5", 3, shapes[3][1])
                      + ch("1.75", 0, shapes[0][1], mute={5})
                      + '</chords><handShapes count="0"/><anchors count="0"/></level></levels></song>')
    assert ri.drop_partial_mutes(x) == 1                       # 32003x with a dead e: the e not played
    last = x.findall(".//chord")[3]
    assert all(n.get("mute") != "1" for n in last.findall("chordNote")) and len(last.findall("chordNote")) == 5
    ri.name_shapes(x)
    names = {"".join("x" if f < 0 else str(f) for f in ri._frets(t)): t.get("chordName")
             for t in x.findall(".//chordTemplate")}
    assert names["3200xx"] == "G" and names["xxx033"] == "G" and names["320032"] == "Gmaj7" and names["xxx032"] == "Gmaj7"
    assert ri.hand_shapes(x) == 1                              # one G frame over the whole pattern


def test_strum_a_hair_before_the_first_part_goes_on_its_bar_line():
    x = ET.fromstring("""<song><songLength>20</songLength>
      <ebeats><ebeat time="0.123" measure="1"/><ebeat time="2.8" measure="2"/><ebeat time="5.502" measure="3"/></ebeats>
      <phraseIterations><phraseIteration time="0.123" phraseId="0"/><phraseIteration time="5.502" phraseId="1"/></phraseIterations>
      <sections><section name="riff" number="1" startTime="5.502"/></sections>
      <levels><level difficulty="0"><notes count="0"/><chords count="2"><chord time="5.501" chordId="0">
      <chordNote time="5.501" string="0" fret="3"/></chord><chord time="6.0" chordId="0"/></chords></level></levels></song>""")
    ri.fit_timeline(x)
    c = x.findall(".//chord")[0]
    assert c.get("time") == "5.502" and c.find("chordNote").get("time") == "5.502"
    assert [p.get("time") for p in x.iter("phraseIteration")] == ["0.123", "5.502"]


def test_new_projects_get_the_same_ids(tmp_path):
    import dlcproject as dp
    xml = '<song><title>S</title><artistName>A</artistName><arrangement>Bass</arrangement><tuning string0="0"/></song>'
    ids = []
    for k in range(2):
        f = tmp_path / f"f{k}"
        f.mkdir()
        (f / "bass_RS2.xml").write_text(xml, encoding="utf-8")
        p = dp.build(f, charter="ALSRC")
        ids.append([(a["Fields"][0]["PersistentID"], a["Fields"][0]["MasterID"]) for a in p["Arrangements"]])
    assert ids[0] == ids[1]


def test_a_strum_on_another_variant_keeps_its_notes():
    import xml.etree.ElementTree as ET
    import rhythmimport as ri
    def tpl(fr):
        return "<chordTemplate " + " ".join(f'fret{i}="{f}"' for i, f in enumerate(fr)) + "/>"
    def chord(t, cid, fr):
        return (f'<chord time="{t}" chordId="{cid}">'
                + "".join(f'<chordNote string="{i}" fret="{f}"/>' for i, f in enumerate(fr) if f >= 0) + "</chord>")
    g3, g2, top = [3, 2, 0, 0, 3, 3], [3, 2, 0, 0, 3, 2], [-1, -1, -1, 0, 3, 3]
    root = ET.fromstring(
        "<song><chordTemplates>" + tpl(g3) + tpl(g2) + tpl(top) + "</chordTemplates><levels><level><chords>"
        + chord(1.0, 1, g2) + chord(1.5, 1, g2) + chord(2.0, 0, g3) + chord(2.5, 2, top) + chord(3.0, 0, g3)
        + '</chords><handShapes><handShape chordId="0" startTime="1.0" endTime="3.5"/></handShapes>'
        + "</level></levels></song>")
    ri.repeat_chords(root)
    has = [bool(c.findall("chordNote")) for c in root.iter("chord")]
    assert has == [True, False, True, False, False]        # the e string changes at 2.0; the up strum is part of G


def test_a_bonus_rhythm_goes_in_the_project_as_bonus(tmp_path):
    import dlcproject as dp
    import feedpak as fp
    xml = ('<song><title>S</title><artistName>A</artistName><arrangement>Rhythm</arrangement>'
           '<tuning string0="0"/></song>')
    for n in ("bass_RS2.xml", "rhythm_RS2.xml", "rhythm_bonus_RS2.xml"):
        (tmp_path / n).write_text(xml.replace("Rhythm", "Bass") if n.startswith("bass") else xml, encoding="utf-8")
    p = dp.build(tmp_path, charter="X", rhythm_tone=dp.builtin_tone("acoustic"))
    got = {a["Fields"][0]["XML"]: (a["Fields"][0]["Priority"], a["Fields"][0]["BaseTone"]) for a in p["Arrangements"]}
    assert got["rhythm_bonus_RS2.xml"] == (2, got["rhythm_RS2.xml"][1])
    assert any(a[0] == "rhythm_bonus_RS2.xml" for a in fp.ARRANGEMENTS)
