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


# ── 1.7.1: double attacks, an empty COUNT phrase ────────────────────────

def test_double_attacks_merged():
    import stems2midi as s2m
    N = s2m.Note
    beats = [1.0 + 0.5 * i for i in range(40)]                         # 120 BPM: a 1/16 = 125 ms
    ns = [N(start=1.957, end=2.0, pitch=40), N(start=2.0, end=2.4, pitch=40),    # noise 43 ms early
          N(start=3.0, end=3.06, pitch=43), N(start=3.06, end=3.4, pitch=43),    # on the grid, then a wobble
          N(start=4.0, end=4.12, pitch=45), N(start=4.125, end=4.3, pitch=45),   # real 1/16 repeats: kept
          N(start=5.0, end=5.05, pitch=40), N(start=5.05, end=5.3, pitch=41)]    # other pitch: kept
    out, k = s2m.merge_double_attacks(ns, beats, 120.0)
    assert k == 2
    assert [(round(n.start, 3), n.pitch) for n in out] == [(2.0, 40), (3.0, 43), (4.0, 45), (4.125, 45),
                                                           (5.0, 40), (5.05, 41)]
    assert out[0].end == 2.4 and out[1].end == 3.4


def _xml_with_first_note(tmp_path, first, shift, parts=None):
    import rsexport as rx
    beat = 0.5
    beats = [0.25 + i * beat for i in range(200)]
    notes = [{"t": first, "d": 0.2, "m": 40, "s": 0, "f": 0, "v": 90}] + \
        [{"t": 4.25 + i * beat, "d": 0.3, "m": 45, "s": 1, "f": 0, "v": 90} for i in range(150)]
    pl = {"bpm": 120, "beats": beats, "downbeats": beats[::4], "duration": 90, "notes": notes,
          "tuning": {"strings": [28, 33, 38, 43]}}
    (tmp_path / "bass.notes.json").write_text(json.dumps(pl))
    out, warns = rx.write_xml(tmp_path / "bass.notes.json", shift=shift, parts=parts)
    return out.read_text(encoding="utf-8"), warns


@pytest.mark.parametrize("parts", [None, "verse=0:10-0:20, chorus=0:30-0:40"])
def test_first_note_late_in_its_bar_stays_out_of_count(tmp_path, parts):
    import rsexport as rx
    # bar lines (with the 5 s lead-in) every 2 s; the first note 1.5 s into a bar: its nearest
    # bar line is the next one — COUNT used to end there, with the note inside
    xml, warns = _xml_with_first_note(tmp_path, 2.25 + 1.5 - 5.0 + 5.0, 5.0, parts)
    assert rx.first_phrase_notes(xml) == 0
    assert "<phrase " in xml and 'name="COUNT"' in xml
    assert not any("first phrase" in w for w in warns)


def test_first_note_in_the_first_bar_gets_a_count(tmp_path):
    import rsexport as rx
    xml, warns = _xml_with_first_note(tmp_path, 1.3, 0.0)       # bar 1 at 0.25 s, the note on beat 3
    assert rx.first_phrase_notes(xml) == 0 and 'name="COUNT"' in xml
    xml, warns = _xml_with_first_note(tmp_path, 0.26, 0.0)      # on the very first beat: no room
    assert rx.first_phrase_notes(xml) >= 1 and any("first phrase" in w for w in warns)


def test_fake_start_before_an_attack_goes_real_repeats_stay():
    import stems2midi as s2m
    N = s2m.Note
    sr = 22050
    y = np.zeros(int(4 * sr), np.float32)

    def pluck(t0, dur, amp, f0=55.0):
        t = np.arange(int(dur * sr)) / sr
        i = int(t0 * sr)
        y[i:i + len(t)] += (amp * np.sin(2 * np.pi * f0 * t) * np.exp(-t * 2)).astype(np.float32)
    pluck(0.5, 0.45, 0.02)          # the bass barely sounding (end of a note, bleed) …
    pluck(1.0, 0.8, 0.6)            # … then the attack 100 ms after the fake start below
    pluck(2.5, 0.75, 0.6)           # a re-pick 120 ms later on the ringing string: no rise, but a 1/16
    pluck(3.4, 0.5, 0.6)            # held note with a fake start 60 ms in
    ns = [N(start=0.9, end=1.0, pitch=33), N(start=1.0, end=1.7, pitch=33),
          N(start=2.5, end=2.62, pitch=33), N(start=2.62, end=3.2, pitch=33),
          N(start=3.4, end=3.46, pitch=33), N(start=3.46, end=3.9, pitch=33)]
    out, k = s2m.merge_double_attacks(ns, None, 125.0, y, sr)    # 1/16 = 120 ms
    assert k == 2 and [round(n.start, 2) for n in out] == [1.0, 2.5, 2.62, 3.4]
    assert out[-1].end == 3.9


# ── 1.8.1: sub-bass under the tracker, Rocksmith tuning names ───────────

def test_sub_bass_under_the_floor_is_found():
    import stems2midi as s2m
    sr = 22050
    t = np.arange(int(2.5 * sr)) / sr
    f0 = 21.83                                    # F0, the fundamental itself weak (an 808 / synth sub)
    sub = 0.05 * np.sin(2 * np.pi * f0 * t) + sum(a * np.sin(2 * np.pi * f0 * k * t)
                                                  for k, a in ((2, 0.3), (3, 0.6), (4, 0.4), (5, 0.3), (6, 0.2)))
    y = np.concatenate([np.zeros(sr // 2), sub, np.zeros(sr // 2)]).astype(np.float32)
    notes = s2m.transcribe_pyin(y, sr, "A#0", "G4")
    assert notes and all(n.pitch == 17 for n in notes)            # F0 (moved up by octaves for the tab later)
    assert sum(n.end - n.start for n in notes) > 1.8                # the 2.5 s of it, not nothing


def test_bass_tuning_has_six_values_rocksmith_knows(tmp_path):
    import rsexport as rx
    beats = [0.5 + 0.5 * i for i in range(40)]
    notes = [{"t": 2.0 + 0.5 * i, "d": 0.4, "m": 27 + (i % 5), "s": 0, "f": i % 5, "v": 90} for i in range(20)]
    for strings, want in (([27, 32, 37, 42], "-1"), ([26, 33, 38, 43], "0")):
        pl = {"bpm": 120, "beats": beats, "duration": 20, "notes": notes,
              "tuning": {"strings": strings, "offsets": [a - b for a, b in zip(strings, (28, 33, 38, 43))]}}
        (tmp_path / "bass.notes.json").write_text(json.dumps(pl))
        out, _w = rx.write_xml(tmp_path / "bass.notes.json")
        tun = out.read_text(encoding="utf-8").split("<tuning", 1)[1].split("/>", 1)[0]
        assert f'string4="{want}"' in tun and f'string5="{want}"' in tun


# ── recordings off A440 (tape speed) ─────────────────────────────────────────

def test_notes_cents_measures_a_sharp_recording():
    import stems2midi as s2m
    sr, cents = 22050, 40
    notes, parts, t = [], [], 0.0
    for k in range(14):
        m = [28, 33, 35, 38, 40][k % 5]
        f = 440 * 2 ** ((m - 69 + cents / 100) / 12)
        n = int(0.6 * sr)
        tt = np.arange(n) / sr
        parts.append(0.5 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2) + 0.2 * np.sin(4 * np.pi * f * tt))
        notes.append((t, 0.6, m))
        t += 0.6
    y = np.concatenate(parts).astype(np.float32)
    assert abs(s2m.notes_cents(y, sr, notes) - cents) <= 5
    assert s2m.notes_cents(y, sr, notes[:3]) is None          # too few notes to say


def test_recording_cents_goes_into_the_xml():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import rsexport as rx
    assert rx.recording_cents({"tuning_cents": 44}) == 44
    assert rx.recording_cents({"tuning_cents": 6}) == 0        # too small to matter
    assert rx.recording_cents({"tuning_cents": 12}) == 0       # A443: under the default 15
    assert rx.recording_cents({"tuning_cents": 12, "cents_min": 10}) == 12
    assert rx.recording_cents({}) == 0
    try:
        rx.load_gp2rs()
    except RuntimeError as e:
        pytest.skip(str(e))
    import xml.etree.ElementTree as ET
    beats = [i * 0.5 for i in range(40)]
    p = {"bpm": 120.0, "beats": beats, "duration": 20.0, "tuning_cents": -23,
         "tuning": {"strings": [28, 33, 38, 43], "offsets": [0, 0, 0, 0]},
         "notes": [{"t": 2.0 + i * 0.5, "d": 0.4, "m": 33 + i % 3, "v": 90, "s": 1, "f": i % 3}
                   for i in range(16)]}
    root = ET.fromstring(rx.export_xml(p)[0].encode("utf-8"))
    assert root.findtext("centOffset") == "-23"


# ── notes the rhythm / pitch can't have ──────────────────────────────────────

def test_semitone_blips_go_back_into_the_note():
    import stems2midi as s2m
    N = s2m.Note
    notes = [N(0.0, 0.37, 30), N(0.37, 0.50, 31, legato=True), N(0.50, 0.75, 30),      # A A# A: a wobble
             N(1.0, 1.13, 33), N(1.13, 1.26, 34, legato=True), N(1.26, 1.5, 34, legato=True),   # a hammer-on
             N(2.0, 2.12, 35), N(2.12, 2.25, 36), N(2.25, 2.5, 35)]                    # plucked: stays
    out = s2m.drop_semitone_blips(notes)
    assert [n.pitch for n in out] == [30, 30, 33, 34, 34, 35, 36, 35]
    assert out[0].end == 0.50


def test_offbeat_flicks_merge_into_the_note_before():
    import stems2midi as s2m
    N = s2m.Note
    beats = [i * 0.62 for i in range(20)]                    # 96.77 BPM, a 1/16 = 0.155 s
    notes = [N(0.62, 1.20, 33), N(1.24, 1.30, 34), N(1.30, 2.40, 33),   # 1.24 on the grid: stays
             N(2.48, 3.15, 31), N(3.15, 3.21, 32), N(3.21, 3.70, 31)]   # 3.15: off-grid flick
    out, gone = s2m.drop_offbeat_flicks(notes, beats, 96.77)
    assert gone == [3.15] and len(out) == 5 and out[3].end == 3.21


def test_soft_repeats_split_on_a_pluck_click():
    import stems2midi as s2m
    sr = 22050
    beats = [i * 0.5 for i in range(16)]                 # 120 BPM, 8ths every 0.25 s
    t = np.arange(int(sr * 4.0)) / sr
    y = 0.4 * np.sin(2 * np.pi * 55 * t)                 # one A1 ringing …
    rng = np.random.default_rng(0)
    for k in range(1, 8):                                # … re-plucked every 8th: a click + a small swell
        a = int(k * 0.5 * sr)
        n = int(0.012 * sr)
        y[a:a + n] += 0.3 * rng.standard_normal(n) * np.hanning(n)
        y[a:a + int(0.08 * sr)] *= 1.6
    y = y.astype(np.float32)
    note = s2m.Note(0.0, 3.9, 33)
    soft = [k * 0.5 for k in range(1, 8)]
    out, added = s2m.split_soft_repeats([note], y, sr, beats, soft)
    assert added >= 5 and all(n.pitch == 33 for n in out)
    quiet = (0.4 * np.sin(2 * np.pi * 55 * t)).astype(np.float32)    # no clicks: stays one note
    out, added = s2m.split_soft_repeats([note], quiet, sr, beats, soft)
    assert added == 0
