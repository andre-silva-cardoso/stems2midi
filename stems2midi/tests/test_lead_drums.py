"""Lead guitar from a Guitar Pro tab (--lead-notes-from / --lead-sections-from,
guitar.gp5) and the bass-vs-drums check (drumcheck.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_DIR))

import drumcheck as dc  # noqa: E402

SR = 22050
EB = [39, 44, 49, 54, 58, 63]           # E♭ standard guitar


# ── bass vs drums ───────────────────────────────────────────────────────

def _drums(beats, dur):
    y = np.zeros(int(SR * dur), np.float32)
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * 60 * t * (1 + 2 * np.exp(-t * 30))) * np.exp(-t * 12)
    rng = np.random.default_rng(1)
    hat = rng.normal(size=int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 80) * 0.3
    for b in beats:
        i = int(b * SR)
        y[i:i + len(kick)] += kick
        j = int((b + 0.25) * SR)
        y[j:j + len(hat)] += hat
    return y


def test_kick_attacks_are_found_on_time():
    beats = np.arange(0.5, 30, 0.5)
    kick, hits = dc.drum_onsets(_drums(beats, 31), SR)
    assert len(kick) == len(beats)
    assert np.max(np.abs(kick - beats)) < 0.012               # the attack, not the later STFT peak
    assert len(hits) == 2 * len(beats)


def test_constant_offset_and_stray_notes():
    beats = np.arange(0.5, 30, 0.5)
    kick, hits = dc.drum_onsets(_drums(beats, 31), SR)
    notes = list(beats + 0.03) + [10.19]                       # 30 ms late; one note between everything
    c = dc.check(notes, kick, hits, beats)
    assert c["pairs"] == len(beats) and 25 <= c["median_ms"] <= 37
    assert c["away"] == [10.19]
    line, warn = dc.verdict(c)
    assert warn and "after it" in line and "move the chart by -0.0" in line and "1 note(s) away" in line
    assert "10.2" in dc.report(c)
    on_time = dc.check(beats, kick, hits, beats)
    assert abs(on_time["median_ms"]) < 12 and not dc.verdict(on_time)[1] and on_time["away"] == []


def test_no_drums():
    c = dc.check([1.0, 2.0], np.array([]), np.array([]), [])
    assert c["median_ms"] is None and "no kick" in dc.verdict(c)[0]
    assert dc.drum_onsets(np.zeros(SR), SR)[0].size == 0


def test_too_many_stray_notes_are_not_listed():
    c = {"pairs": 50, "notes": 100, "median_ms": 2.0, "iqr_ms": [-5, 5], "tight": 0.6, "chance": 0.1,
         "away": [float(i) for i in range(30)]}
    assert "away" not in dc.verdict(c)[0] and "not listed" in dc.report(c)


# ── lead guitar ─────────────────────────────────────────────────────────

def _lead_payload(bpm=100.0, bars=8, lead=1.0):
    beat = 60 / bpm
    beats = [lead + i * beat for i in range(bars * 4)]
    riff = [(0, 5, 3), (1, 4, 2), (2, 3, 4), (3, 5, 5)]       # (beat, string, fret)
    notes = [{"t": lead + (b * 4 + q) * beat, "d": beat * 0.8, "m": EB[s] + f, "s": s, "f": f, "v": 90}
             for b in range(bars) for q, s, f in riff]
    return {"bpm": bpm, "beats": beats, "duration": lead + bars * 4 * beat + 1, "notes": notes,
            "tuning": {"strings": EB}, "arrangement": "Lead", "source": "Band - Song.mp3"}


def _tone(notes, dur):
    y = np.zeros(int(SR * dur), np.float32)
    for n in notes:
        f0 = 440 * 2 ** ((n["m"] - 69) / 12)
        t = np.arange(int(n["d"] * SR)) / SR
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3)) * np.exp(-t * 3) * 0.3
        i = int(n["t"] * SR)
        y[i:i + len(tone)] += tone[:len(y) - i]
    return y


def test_guitar_track_is_picked():
    import notesimport as ni
    tracks = [{"index": 0, "name": "Rhythm Guitar", "strings": 6, "is_bass": False, "notes": 900},
              {"index": 1, "name": "Electric Bass", "strings": 4, "is_bass": True, "notes": 300},
              {"index": 2, "name": "Drums", "strings": 6, "is_bass": False, "notes": 600, "drums": True},
              {"index": 3, "name": "Solo", "strings": 6, "is_bass": False, "notes": 200}]
    assert ni.pick_track(tracks, kind="guitar")["name"] == "Solo"
    assert ni.pick_track(tracks[:3], kind="guitar")["name"] == "Rhythm Guitar"
    assert ni.pick_track(tracks, "1", kind="guitar")["name"] == "Rhythm Guitar"
    with pytest.raises(ValueError, match="--lead-track"):
        ni.pick_track(tracks[1:3], kind="guitar")


def test_tuning_labels_and_top_note():
    import stems2midi as s2m
    assert s2m.guitar_tuning_label(EB) == "E♭ standard (guitar)"
    assert s2m.guitar_tuning_label([38, 45, 50, 55, 59, 64]) == "Drop D (guitar)"
    N = s2m.Note
    both = [N(start=1.0, end=1.5, pitch=60), N(start=1.0, end=1.5, pitch=67)]
    assert [n.pitch for n in s2m.make_monophonic(both, prefer="high")] == [67]
    assert [n.pitch for n in s2m.make_monophonic(both, prefer="low")] == [60]


def test_guitar_gp_round_trip_and_examples(tmp_path):
    pytest.importorskip("guitarpro")
    import notesimport as ni
    import stems2midi as s2m
    pl = _lead_payload()
    pl["parts_auto"] = [{"letter": "A", "name": "verse", "number": 1, "b0": 0, "b1": 4, "bars": 4},
                        {"letter": "B", "name": "chorus", "number": 1, "b0": 4, "b1": 8, "bars": 4}]
    files, warns = s2m.write_gp_files(tmp_path, pl, 0.0, {"artist": "Band", "title": "Song"})
    assert files == {"song": "guitar.gp5", "examples": "guitar.examples.gp5"}
    assert "--lead-sections-from" in warns[-1]
    tr = ni.gp_tracks(tmp_path / "guitar.gp5")
    assert tr[0]["name"] == "Lead guitar" and not tr[0]["is_bass"] and tr[0]["tuning"] == EB
    raw, info = ni.read_gp(tmp_path / "guitar.gp5", kind="guitar")
    assert info["tuning"] == EB and info["octave"] == 0
    assert [(r[3]["s"], r[3]["f"]) for r in raw[:4]] == [(5, 3), (4, 2), (3, 4), (5, 5)]
    _raw, ex = ni.read_gp(tmp_path / "guitar.examples.gp5", kind="guitar")
    assert [m for m, _t in ex["sections"]] == ["verse", "chorus"]
    bars = s2m.plain_bars(pl)
    assert len(bars) >= 8 and all(b["level"] == "ok" for b in bars) and bars[0]["p"] == 0.0


def test_pipeline_lead_notes_from(tmp_path):
    pytest.importorskip("guitarpro")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("mido")
    import stems2midi as s2m
    pl = _lead_payload()
    s2m.write_gp_files(tmp_path, pl, 0.0, {})
    gp = tmp_path / "guitar.gp5"
    src = tmp_path / "guitar.wav"
    sf.write(str(src), _tone(pl["notes"], pl["duration"]), SR)
    res = s2m.run_pipeline(src, tmp_path / "out", s2m.Options(
        skip_separation=True, midi_stems=("guitar",), lead=True, lead_notes_from=str(gp), bpm=100.0,
        review=False, suggest=False, dlc_project=False, feedpak=False))
    data = json.loads((tmp_path / "out" / "guitar.notes.json").read_text())
    assert data["engine"] == "file" and data["arrangement"] == "Lead" and data["notes_from"] == "guitar.gp5"
    assert data["tuning"]["strings"] == EB and data["tuning"]["offsets"] == [-1] * 6
    assert [(n["s"], n["f"]) for n in data["notes"][:4]] == [(5, 3), (4, 2), (3, 4), (5, 5)]
    assert any("Lead tuning from the Guitar Pro file: E♭ standard (guitar)" in w for w in res.warnings)
    xml = (tmp_path / "out" / s2m.LEAD_XML).read_text(encoding="utf-8")
    assert "<arrangement>Lead</arrangement>" in xml and 'string0="-1"' in xml
    assert (tmp_path / "out" / "guitar.gp5").is_file()


def test_cli_lead_files(tmp_path):
    import stems2midi as s2m
    song = tmp_path / "a.wav"
    song.write_bytes(b"")
    with pytest.raises(SystemExit):
        s2m.main([str(song), "--lead-sections-from", str(tmp_path / "x.mid")])
    with pytest.raises(SystemExit):
        s2m.main([str(song), "--lead-notes-from", str(tmp_path / "missing.gp5")])
    folder = tmp_path / "res"
    folder.mkdir()
    gp = tmp_path / "t.gp5"
    gp.write_bytes(b"GP")
    with pytest.raises(SystemExit):                     # a result folder without guitar.wav
        s2m.main([str(folder), "--lead-sections-from", str(gp)])


def test_pipeline_compares_bass_with_kept_drums(tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("mido")
    import stems2midi as s2m
    beats = np.arange(1.0, 20.0, 0.5)
    notes = [{"t": float(b), "d": 0.4, "m": [33, 40, 38, 36][i % 4]} for i, b in enumerate(beats)]
    src = tmp_path / "bass.wav"
    sf.write(str(src), _tone(notes, 21.0), SR)
    out = tmp_path / "out"
    out.mkdir()
    sf.write(str(out / "drums.wav"), _drums(beats, 21.0), SR)
    res = s2m.run_pipeline(src, out, s2m.Options(skip_separation=True, bpm=120.0, suggest=False,
                                                 dlc_project=False, feedpak=False, gp_export=False))
    data = json.loads((out / "bass.notes.json").read_text())
    assert data["drums_check"]["pairs"] >= 0.8 * len(beats)
    assert any(w.startswith("Bass vs drums:") for w in res.warnings)
    assert "Bass vs drums" in (out / "bass.review.txt").read_text(encoding="utf-8")
