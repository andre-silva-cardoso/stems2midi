"""gptracks.py — all the parts + lyrics in one Guitar Pro file, one example per part, the song back
from the examples."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

gp = pytest.importorskip("guitarpro")
import gpexport as ge  # noqa: E402
import gptracks as gt  # noqa: E402
import rsexport as rx  # noqa: E402


def _folder(tmp_path):
    f = tmp_path / "Band - Song_stems"
    f.mkdir()
    beats = [i * 0.5 for i in range(65)]                         # 16 bars of 4/4 at 120 BPM
    # the riff (bars 1-4 and 9-16) on A, the verse (5-8) on D: one note a beat
    notes = [{"t": b, "d": 0.4, "m": 33 if not 16 <= i < 32 else 38, "s": 1 if not 16 <= i < 32 else 2, "f": 0}
             for i, b in enumerate(beats[:-1])]
    pl = {"beats": beats, "downbeats": beats[::4], "bpm": 120.0, "duration": 32.0, "notes": notes,
          "tuning": {"strings": [28, 33, 38, 43]}, "title": "Song", "artist": "Band",
          "parts_auto": [{"letter": "A", "b0": 0, "b1": 4, "bars": 4, "name": "riff", "number": 1},
                         {"letter": "B", "b0": 4, "b1": 8, "bars": 4, "name": "verse", "number": 1},
                         {"letter": "A", "b0": 8, "b1": 16, "bars": 8, "name": "riff", "number": 2}],
          "review": [{"bar": k + 1, "p": 0.0} for k in range(16)]}
    (f / "bass.notes.json").write_text(json.dumps(pl), encoding="utf-8")
    bm = rx.beat_map_for(pl)
    ge.export(f / "bass.gp5", pl, bm, markers={1: "riff 1 (A)", 5: "verse 1 (B)", 9: "riff 2 (A)"})
    sylls = [{"text": t, "first": fi, "last": la, "t": 8.0 + k * 0.5, "end": 8.4 + k * 0.5, "pitch": 60 + k}
             for k, (t, fi, la) in enumerate([("Hel", True, False), ("lo", False, True), ("world", True, True)])]
    (f / "vocals.lyrics.json").write_text(json.dumps({"syllables": sylls}), encoding="utf-8")
    return f


def test_song_tracks_with_lyrics(tmp_path):
    f = _folder(tmp_path)
    out, note = gt.song_tracks(f, 0.0)
    s = gp.parse(str(out))
    assert [t.name for t in s.tracks] == ["Bass", gt.VOCALS] and "3 syllables" in note
    assert s.lyrics.trackChoice == 2 and s.lyrics.lines[0].lyrics == "Hel-lo world"
    voc = [b for m in s.tracks[1].measures for b in m.voices[0].beats if b.notes]
    bm = rx.beat_map_for(json.loads((f / "bass.notes.json").read_text(encoding="utf-8")))
    bar = sum(1 for t, m in bm if m > 0 and t <= 8.0 + 0.03)                   # the bar sung at 8.0 s
    assert len(voc) == 3 and any(b.notes for b in s.tracks[1].measures[bar - 1].voices[0].beats)


def test_examples_and_back(tmp_path):
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    ex, note = gt.examples(f)
    e = gp.parse(str(ex))
    assert [h.marker.title for h in e.measureHeaders if h.marker] == ["riff", "verse"]
    assert len(e.measureHeaders) == 8 and "riff 4 bars" in note
    sung = [b for b in range(1, 17) if any(x.notes for x in gp.parse(str(f / gt.TRACKS)).tracks[1]
                                               .measures[b - 1].voices[0].beats)]
    picked = [1, 2, 3, 4, 5, 6, 7, 8]                        # riff bars 1-4, verse bars 5-8
    want = "Hel-lo world" if all(b in picked for b in sung) else ""
    assert e.lyrics.lines[0].lyrics == want and (not want or e.lyrics.trackChoice == 2)
    # fix the riff in the examples: its first note on the 5th fret
    first = e.tracks[0].measures[0].voices[0].beats[0].notes[0]
    first.value = 5
    gp.write(e, str(ex))
    full, note = gt.expand(f, ex)
    s = gp.parse(str(full))
    assert len(s.measureHeaders) == 16 and "3 part(s)" in note
    for bar in (1, 9, 13):                                   # riff 1 and both halves of riff 2
        assert s.tracks[0].measures[bar - 1].voices[0].beats[0].notes[0].value == 5
    assert s.tracks[0].measures[4].voices[0].beats[0].notes[0].value != 5      # the verse untouched
    assert s.lyrics.lines[0].lyrics == "Hel-lo world"                        # vocals kept


def test_vocal_track_is_not_a_guitar():
    assert gt.is_vocal_name("Vocals (lyrics)") and gt.is_vocal_name("Voz") and not gt.is_vocal_name("Rhythm")


def test_your_edits_are_kept_and_lines_shown(tmp_path):
    f = _folder(tmp_path)
    lines = gt.write_all(f, 0.0)
    assert any("All parts together" in x for x in lines)
    s = gp.parse(str(f / gt.TRACKS))
    texts = [b.text for m in s.tracks[0].measures for b in m.voices[0].beats if b.text]
    assert texts == ["Hello world"]                                    # the sung line over the bass
    s.tracks[0].measures[0].voices[0].beats[0].notes[0].value = 7     # you fix something
    gp.write(s, str(f / gt.TRACKS))
    lines = gt.write_all(f, 0.0)
    assert (f / "song_tracks (new).gp5").is_file() and any("kept" in x for x in lines)
    assert gp.parse(str(f / gt.TRACKS)).tracks[0].measures[0].voices[0].beats[0].notes[0].value == 7


def test_bass_tab_on_the_songs_bars_comes_back_beat_for_beat(tmp_path):
    import numpy as np
    import stems2midi as s2m
    f = _folder(tmp_path)
    pl = json.loads((f / "bass.notes.json").read_text(encoding="utf-8"))
    bm = rx.beat_map_for(pl)
    notes, info = s2m.notes_from_file(f / "bass.gp5", np.zeros(22050 * 33, np.float32), 22050, beat_map=bm)
    assert info["method"] == "bars"
    want = sorted(n["t"] for n in pl["notes"] if n["t"] >= bm[0][0] + 1.5)        # from bar 1 on (bass.gp5 starts there)
    got = sorted(n.start for n in notes)
    assert len(got) == len(want)
    assert max(abs(a - b) for a, b in zip(got, want)) < 0.04             # within the 1/16 rounding of bass.gp5


def test_examples_keep_their_parts_when_a_later_run_finds_others(tmp_path):
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    ex, _n = gt.examples(f)
    occ, exl = gt.parts_in(gp.parse(str(ex)))
    assert [o["name"] for o in occ] == ["riff", "verse", "riff"] and len(exl) == 2
    pl = json.loads((f / "bass.notes.json").read_text(encoding="utf-8"))
    pl["parts_auto"] = [{"letter": "A", "b0": 0, "b1": 16, "bars": 16, "name": "verse", "number": 1}]
    (f / "bass.notes.json").write_text(json.dumps(pl), encoding="utf-8")       # a re-run found one long verse
    e = gp.parse(str(ex))
    e.tracks[0].measures[0].voices[0].beats[0].notes[0].value = 5               # riff fixed
    gp.write(e, str(ex))
    full, note = gt.expand(f, ex)
    s = gp.parse(str(full))
    assert "as when the examples were made" in note
    assert s.tracks[0].measures[8].voices[0].beats[0].notes[0].value == 5      # riff 2 still gets the riff
    assert s.tracks[0].measures[4].voices[0].beats[0].notes[0].value != 5      # the verse is the verse


def test_your_markers_in_song_tracks_set_the_parts(tmp_path):
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    ex, _n = gt.examples(f)
    e = gp.parse(str(ex))
    e.notice = []                                              # an examples file from before (no parts inside)
    e.tracks[0].measures[4].voices[0].beats[0].notes[0].value = 9   # the verse example, fixed
    gp.write(e, str(ex))
    s = gp.parse(str(f / gt.TRACKS))
    for h in s.measureHeaders:
        h.marker = None
    for bar, name in ((1, "verse"), (9, "verse"), (13, "bridge")):   # you say: verse, verse again, then a bridge
        s.measureHeaders[bar - 1].marker = gp.Marker(title=name)
    gp.write(s, str(f / gt.TRACKS))
    occ, exl = gt.parts_from_markers(f / gt.TRACKS)
    assert [(o["name"], o["letter"], o["bars"][0]) for o in occ] == [("verse", "A", 1), ("verse", "A", 9), ("bridge", "B", 13)]
    full, note = gt.expand(f, ex)
    assert "markers in song_tracks.gp5" in note and "no example for bridge" in note
    t = gp.parse(str(full)).tracks[0]
    assert t.measures[0].voices[0].beats[0].notes[0].value == 9 and t.measures[8].voices[0].beats[0].notes[0].value == 9


def test_examples_follow_the_markers_of_your_song_tracks(tmp_path):
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    s = gp.parse(str(f / gt.TRACKS))
    for h in s.measureHeaders:
        h.marker = None
    for bar, name in ((1, "intro"), (3, "verse"), (9, "chorus"), (13, "verse")):
        s.measureHeaders[bar - 1].marker = gp.Marker(title=name)
    gp.write(s, str(f / gt.TRACKS))                            # your markers (the file is now yours)
    lines = gt.write_all(f, 0.0)
    ex = f / "song_tracks.examples.gp5"
    e = gp.parse(str(ex))
    assert [h.marker.title for h in e.measureHeaders if h.marker] == ["intro", "verse", "chorus"]
    occ, _ex = gt.parts_in(e)
    assert [o["name"] for o in occ] == ["intro", "verse", "chorus", "verse"]
    assert (f / "song_tracks (new).gp5").is_file() and any("kept" in x for x in lines)


def test_bass_gp_files_take_your_markers(tmp_path):
    import json as _j
    import stems2midi as s2m
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    s = gp.parse(str(f / gt.TRACKS))
    for h in s.measureHeaders:
        h.marker = None
    for bar, name in ((1, "intro"), (3, "verse"), (9, "chorus"), (13, "verse")):
        s.measureHeaders[bar - 1].marker = gp.Marker(title=name)
    gp.write(s, str(f / gt.TRACKS))
    pl = _j.loads((f / "bass.notes.json").read_text(encoding="utf-8"))
    files, warns = s2m.write_gp_files(f, pl, 0.0)
    song = gp.parse(str(f / files["song"]))
    assert [h.marker.title for h in song.measureHeaders if h.marker] == ["intro 1", "verse 1", "chorus 1", "verse 2"]
    ex = gp.parse(str(f / files["examples"]))
    assert [h.marker.title for h in ex.measureHeaders if h.marker] == ["intro", "verse", "chorus"]
    assert any("song_tracks.gp5" in w for w in warns)


def test_a_new_file_you_changed_is_not_written_over(tmp_path):
    f = _folder(tmp_path)
    gt.song_tracks(f, 0.0)
    gt.write_all(f, 0.0)
    ex = f / "song_tracks.examples.gp5"
    ex.write_bytes(ex.read_bytes() + b"\0")                   # your edits
    gt.write_all(f, 0.0)
    new = f / "song_tracks.examples (new).gp5"
    assert new.is_file()
    gt.write_all(f, 0.0)                                      # untouched: written again in place
    assert not (f / "song_tracks.examples (new 2).gp5").is_file()
    new.write_bytes(new.read_bytes() + b"\0")                 # you edit "(new)" too
    mine = new.read_bytes()
    gt.write_all(f, 0.0)
    assert new.read_bytes() == mine and (f / "song_tracks.examples (new 2).gp5").is_file()
