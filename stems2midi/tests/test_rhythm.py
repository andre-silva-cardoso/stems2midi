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
