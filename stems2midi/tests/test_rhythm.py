"""rhythm.py — chord sheet, strumming pattern, chord shapes, the Guitar Pro draft."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rhythm  # noqa: E402


def test_chord_sheet_keeps_only_chord_lines():
    sheet = "[Intro]\nG  Cadd9 | A\nA casa era ali\n**C**   D\n...G\nEm7 Bb F#m\n"
    assert rhythm.chords_from_sheet(sheet) == ["G", "Cadd9", "A", "C", "D", "G", "Em7", "Bb", "F#m"]
    assert rhythm.vocabulary(rhythm.chords_from_sheet(sheet)) == ["G", "Cadd9", "A", "C", "D", "Em7", "A#", "F#m"]


def test_strum_patterns():
    assert "".join(rhythm.parse_strum("D..U..D..U..D.U.")) == "D..U..D..U..D.U."
    assert "".join(rhythm.parse_strum("B C C B C C B -")) == "D.U.U.D.U.U.D..."
    assert "".join(rhythm.parse_strum("DxUx DxUx DxUx DxUx")) == "DxUxDxUxDxUxDxUx"
    assert "".join(rhythm.parse_strum("baixo, cima, cima, baixo, cima, cima, baixo, passagem")) == "D.U.U.D.U.U.D.P."
    assert "".join(rhythm.parse_strum("D..U..D..U..D.UP")) == "D..U..D..U..D.UP"
    with pytest.raises(ValueError):
        rhythm.parse_strum("DUD")


def test_shapes_open_and_barre():
    assert rhythm.shape("G") == [3, 2, 0, 0, 0, 3]
    assert rhythm.shape("F#m") == [2, 4, 4, 2, 2, 2]                 # E-shape barre
    assert rhythm.shape("Bb") == [None, 1, 3, 3, 3, 1]               # A-shape barre


def test_chords_found_in_a_synthetic_stem():
    sr = 22050
    beats = [i * 0.5 for i in range(33)]                            # 16 s, 120 BPM
    t = np.arange(int(sr * 16)) / sr
    y = np.zeros_like(t)

    def chord(a, b, midis):
        m = (t >= a) & (t < b)
        for p in midis:
            y[m] += 0.2 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t[m])
    chord(0, 8, [43, 47, 50, 55, 59, 67])                            # G
    chord(8, 16, [48, 52, 55, 60, 64])                               # C
    tl = rhythm.detect_chords(y.astype(np.float32), sr, beats, ["G", "C", "D", "Em"])
    assert [c for _t, c in tl] == ["G", "C"] and abs(tl[1][0] - 8.0) < 1.01


def test_build_writes_strums_with_directions(tmp_path):
    gp = pytest.importorskip("guitarpro")
    beat_map = [(i * 0.5, (i // 4) + 1 if i % 4 == 0 else -1) for i in range(17)]
    song = rhythm.build(beat_map, [(0.0, "G"), (2.0, "C")], rhythm.parse_strum("D..U..D..U..D.U."))
    gp.write(song, str(tmp_path / "r.gp5"))
    s = gp.parse(str(tmp_path / "r.gp5"))
    beats = [b for m in s.tracks[0].measures for b in m.voices[0].beats if b.notes]
    assert beats[0].effect.stroke.direction == gp.BeatStrokeDirection.down
    assert beats[1].effect.stroke.direction == gp.BeatStrokeDirection.up
    names = [b.effect.chord.name for b in beats if b.effect.chord]
    song = rhythm.build(beat_map, [(0.0, "G")], rhythm.parse_strum("D.U.U.D.U.U.D.P."))
    gp.write(song, str(tmp_path / "p.gp5"))
    last = [b for b in gp.parse(str(tmp_path / "p.gp5")).tracks[0].measures[0].voices[0].beats if b.notes][-1]
    assert last.effect.stroke.direction == gp.BeatStrokeDirection.up
    assert all(n.type == gp.NoteType.dead for n in last.notes)
    assert names[:2] == ["G", "C"]


def test_bass_roots_move_the_chord_change():
    sr = 22050
    beats = [i * 0.5 for i in range(33)]
    t = np.arange(int(sr * 16)) / sr
    y = np.zeros_like(t)
    for a, b, midis in ((0, 8, [43, 47, 50, 55, 59, 67]), (8, 16, [48, 52, 55, 60, 64])):
        m = (t >= a) & (t < b)
        for p in midis:
            y[m] += 0.2 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t[m])
    # the guitar changes at 8.0 s, the bass already at 7.5 s: per beat with the bass → 7.5
    bass = [(0.0, 7.5, 31), (7.5, 8.5, 36)]
    tl = rhythm.detect_chords(y.astype(np.float32), sr, beats, ["G", "C"], beats_per_step=1, switch=0.15,
                              bass_notes=bass)
    assert [c for _t, c in tl] == ["G", "C"] and tl[1][0] in (7.5, 8.0)
    E = rhythm.bass_evidence(bass, [(0.0, 0.5), (7.5, 8.0)], ["G", "C"])
    assert E[0, 0] == 1.0 and E[1, 1] == 1.0 and E[1, 0] == 0.0


def test_song_tracks_has_bass_and_rhythm(tmp_path):
    gp = pytest.importorskip("guitarpro")
    beat_map = [(i * 0.5, (i // 4) + 1 if i % 4 == 0 else -1) for i in range(17)]
    r1 = rhythm.build(beat_map, [(0.0, "G")], rhythm.parse_strum("D.U.D.U.D.U.D.U."))
    r1.tracks[0].name = "Bass"
    gp.write(r1, str(tmp_path / "bass.gp5"))
    r2 = rhythm.build(beat_map, [(0.0, "C")], rhythm.parse_strum("D.U.D.U.D.U.D.U."))
    import gptracks
    out, note = gptracks.song_tracks(tmp_path, 0.0, r2)
    s = gp.parse(out)
    assert [t.name for t in s.tracks] == ["Bass", "Rhythm guitar"] and len(s.tracks[1].measures) == len(s.tracks[0].measures)
    assert "Rhythm guitar" in note


def test_chords_file_round_trip(tmp_path):
    beat_map = [(round(5.0 + i * 0.5, 3), (i // 4) + 1 if i % 4 == 0 else -1) for i in range(41)]
    tl = [(0.0, "G"), (4.0, "C"), (7.0, "D")]                # stem times; the XML is 5 s later
    p = rhythm.write_chords_file(tmp_path / "chords.txt", tl, beat_map, 5.0, "Song")
    text = p.read_text(encoding="utf-8")
    assert "    1.1    0:05.0   G" in text and "    3.1    0:09.0   C" in text and "    4.3    0:12.0   D" in text
    assert "#    1 | G      | %      | C      | D      |" in text
    edited = text.replace("    3.1    0:09.0   C", "    2.3    C")
    assert rhythm.read_chords_file(edited, beat_map, 5.0) == [(0.0, "G"), (3.0, "C"), (7.0, "D")]
    assert rhythm.read_chords_file("G  C  D\nla la la", beat_map, 5.0) is None       # a chord sheet


def test_a_fifth_with_no_root_under_its_chord_goes_to_the_root():
    from types import SimpleNamespace as N
    import rhythm as rh
    notes = [N(start=0.0, pitch=43), N(start=1.0, pitch=43),          # G chord: G (root) — kept
             N(start=2.0, pitch=43), N(start=3.0, pitch=43),          # C chord, only G (its fifth) → C
             N(start=4.0, pitch=45), N(start=4.5, pitch=52),          # A chord: root there, E kept
             N(start=6.0, pitch=43)]                                  # C/G: a slash chord — kept
    moved = rh.fifths_to_roots(notes, [(0.0, "G"), (2.0, "Cadd9"), (4.0, "A"), (6.0, "C/G")], 28, 67)
    assert moved == [2.0, 3.0]
    assert [n.pitch for n in notes] == [43, 43, 36, 36, 45, 52, 43]


def test_a_note_held_over_the_bar_line_is_tied_into_the_next_bar(tmp_path):
    import guitarpro as gp
    import gpexport as ge
    bm = [(i * 0.5, (i // 4 + 1) if i % 4 == 0 else -1) for i in range(16)]     # 4 bars of 2 s
    pl = {"notes": [{"t": 0.0, "d": 3.9, "m": 36, "s": 1, "f": 3}], "tuning": {"strings": [28, 33, 38, 43]}}
    info = ge.export(tmp_path / "x.gp5", pl, bm)
    s = gp.parse(str(tmp_path / "x.gp5"))
    kinds = [[n.type for b in m.voices[0].beats for n in b.notes] for m in s.tracks[0].measures[:2]]
    assert kinds[0] == [gp.NoteType.normal] and kinds[1] and kinds[1][0] == gp.NoteType.tie
    assert info["notes"] == 1 and info["dropped"] == 0
    ge.export(tmp_path / "y.gp5", pl, bm, bars=[2])         # bar 2 alone: the note starts there
    y = gp.parse(str(tmp_path / "y.gp5"))
    assert [n.type for b in y.tracks[0].measures[0].voices[0].beats for n in b.notes][0] == gp.NoteType.normal


def test_share_of_syllables_where_the_vocals_sing():
    from types import SimpleNamespace as N
    import lyrics as ly
    ph = [(10.0, 12.0), (20.0, 21.0)]
    assert ly.sung_share([N(t=10.5), N(t=20.1), N(t=0.5), N(t=15.0)], ph) == 0.5
