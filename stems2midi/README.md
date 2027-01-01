# Stems → MIDI

Split a song (MP3, WAV, FLAC, OGG, M4A…) into **bass, guitar, drums, vocals,
piano and other** stems with [Demucs](https://github.com/adefossez/demucs), then
transcribe the **bass stem to a MIDI file**. Comes as a FeedBack plugin (screen
in the sidebar) and as a standalone command-line tool.

What you get per song:

| File | What it is |
|---|---|
| `bass.wav`, `guitar.wav`, … | the stems you selected (24-bit WAV or FLAC) |
| `backing_no_bass.wav` | the whole song minus the bass, for play-along |
| `bass.mid` | the bass line as MIDI (GM program 33, Electric Bass finger), tempo = detected BPM |
| `bass.notes.json` | the same notes as JSON (`t`, `d`, `m`, `v`) plus string `s` / fret `f`, the tuning and hand-position anchors |
| `bass.tab.txt` | plain-text bass tab (string & fret per note) for a quick check |
| `stems2midi.json` | run summary (model, device, BPM, files, warnings) |

## Install the engine

Separation needs PyTorch + Demucs (~2 GB). They're listed in
`requirements-ml.txt`, which is **deliberately not** `requirements.txt`, so the
plugin loader doesn't auto-download 2 GB on every fresh install.

**Easy way:** open *Stems → MIDI* in FeedBack and click **Install dependencies**.
This uses FeedBack's own Python and installs into a private folder
(`<config>/stems2midi/pylib`) that only the separation worker sees, so it can't
clash with the server's packages. On Windows that gives you the CPU build of
PyTorch.

**NVIDIA GPU (much faster — ~30 s instead of ~5 min per song):** make a
separate venv with the CUDA build of PyTorch and point the plugin at it:

```powershell
py -3.12 -m venv C:\stems-venv
C:\stems-venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
C:\stems-venv\Scripts\python -m pip install -r plugins\stems2midi\requirements-ml.txt
```

Use the CUDA index that matches your driver (see
https://pytorch.org/get-started/locally). Then in the plugin click **Python…**,
enter `C:\stems-venv\Scripts\python.exe` and **Save** (or set the
`STEMS2MIDI_PYTHON` environment variable). **Re-check** should now show a green
`GPU: …` pill.

The first separation downloads the model weights (~80 MB per model) into the
PyTorch cache. After that it runs offline.

## Windows installer (another PC)

`installer/` holds a one-click installer, packaged as `stems2midi-install.zip`
(top level: `INSTALAR.bat`, `install.ps1`, `stems2midi.bat`, `LEIA-ME.txt`,
`stems2midi/` = this plugin). `INSTALAR.bat` detects the NVIDIA driver's CUDA
version, finds/installs Python 3.10–3.13, creates `.venv`, installs the newest
CUDA build of PyTorch the driver supports (falling back build by build, then to
CPU), installs the rest, verifies the GPU and runs a 10 s end-to-end test. It
can also create a desktop shortcut (drop audio files on it), set
`STEMS2MIDI_PYTHON` for the FeedBack plugin and copy the plugin into a FeedBack
folder. Options: `-Cuda cu126`, `-Force`, `-SkipTest`, `-FeedBackDir <path>`, `-Yes`.
`-FFmpeg` also installs ffmpeg (needed for M4A/AAC/WMA) when it isn't on the
PATH: the gyan.dev "release essentials" build goes into `<install>\ffmpeg\`
and its `bin` folder is added to the user PATH (no admin, no winget). The tool
also finds that copy by itself, so it works before FeedBack is restarted.
`ATUALIZAR.bat -FFmpeg` does the same on an existing install.

**Many songs in one go:** call the launcher from your own batch file with
`call` (without it the batch stops after the first song). `stems2midi.bat`
only waits for a key at the end when its own window was opened by dragging
files onto it; `--no-pause` (or `STEMS2MIDI_NOPAUSE=1`) turns that off always:

```bat
@echo off
for /r %%f in (*.mp3 *.m4a) do call stems2midi.bat "%%f" --skip-done --no-pause
```

`--skip-done` skips a song whose `<song>_stems` folder already has
`stems2midi.json` (written only when a run finishes), so an interrupted song is
done again and the batch can be re-run after adding songs.

**Checks only, on songs already done:** `stems2midi.bat "<song>_stems" --recheck`
runs this version's checks without separating or transcribing again — the
recording's A440 offset (`centOffset`), the review (`bass.review.txt`), bass vs
drums when the folder kept `drums.wav` (otherwise the earlier result is kept) —
and writes the XML / feedpak again with this version's fixes; the notes don't
change. Fixes to the transcription itself (extra repeated notes, sub-bass) need
`--retranscribe`. Every result folder under the current one:

```bat
@echo off
for /d /r %%d in (*_stems) do call stems2midi.bat "%%d" --recheck --no-pause
```

`cmd` reads `.bat` files in the console code page (850 on Portuguese Windows),
so folder names with accents typed into a batch file saved as UTF-8 or ANSI
come out wrong: save it as UTF-8 and add `chcp 65001 >nul`, or loop with
`for /r` / `for /d` so no names are typed.

**Updating:** extract the new zip anywhere and run `ATUALIZAR.bat`
(`install.ps1 -Update`): it finds the earlier install (this folder, `install_dir`
in `stems2midi.ini`, or `STEMS2MIDI_PYTHON`), copies the new tool into it,
pip-installs only the small packages that are missing (no PyTorch / models),
runs `--check` and copies the plugin to FeedBack again — seconds.
`ATUALIZAR.bat -Url "<share link>"` downloads the zip first (Google Drive /
Dropbox share links are turned into direct downloads) and remembers the link
(`update_url` in `stems2midi.ini`): after that a plain `ATUALIZAR.bat` fetches
whatever the link holds. The updater also installs a `torchaudio` that works
with the installed PyTorch (same version, else the newest of the same CUDA
build, `--no-deps`) for the lyrics' MMS aligner — the alignment itself is
done in numpy, so torchaudio's compiled part need not match PyTorch. `INSTALAR.bat`
offers the same when it finds an earlier install elsewhere.

## Command line

```bash
python tools/stems2midi.py song.mp3                      # bass + guitar stems, backing, bass.mid
python tools/stems2midi.py song.mp3 --stems all --quantize 16
python tools/stems2midi.py song.mp3 --model htdemucs_ft --stems bass
python tools/stems2midi.py bass_only.wav --skip-separation --bpm 98   # transcribe only
python tools/stems2midi.py --check                       # what's installed, GPU or not
```

Main options (`--help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `-o DIR` | `<song>_stems/` | output folder |
| `--model` | `htdemucs_6s` | `htdemucs_6s` (6 stems incl. guitar/piano), `htdemucs` (4 stems, fastest), `htdemucs_ft` (4 stems, cleanest bass, ~4× slower) |
| `--device` | `auto` | `cpu`, `cuda`, `mps` |
| `--stems` | `bass,guitar,drums,vocals,piano` | stems to save, or `all` (models without a stem skip it) |
| `--midi` | `bass` | stems to transcribe (`none` to skip) |
| `--engine` | `auto` | `pyin` (monophonic, default for bass) or `basic-pitch` (polyphonic, optional) |
| `--quantize` | `0` | snap to 1/8, 1/16 or 1/32 notes on the detected beat grid |
| `--bpm` | auto | force the MIDI tempo |
| `--tuning` | `auto` | bass tuning for the tab: `auto` (4-string E standard, E♭ standard or Drop D from the lowest note played often — see below), `auto5` (the same, or 5-string B standard), `4`, `5`, `5c`, `drop-d`, `eb`, `d-standard`, `drop-c`, `5-drop-a`, note names `"D1 A1 D2 G2"`, MIDI `26,33,38,43`, offsets `--tuning=-2,0,0,0`, or `none` |
| `--picked` / `--fingered` | fingered | the bass is played with a pick: the Rocksmith XML says so (`bassPick="1"`, DLC Builder *Bass picked*); kept for re-runs on the folder; ini `picked = yes`. Not detected from the audio (see below) |
| `--max-fret` | `24` | highest fret on the neck |
| `--fmin/--fmax` | `B0`/`G4` for bass | pitch range |
| `--shifts N` | `1` | Demucs test-time augmentation: slightly better, N× slower |
| `--no-backing` | | don't write the mix-without-bass |
| `--no-review` | | don't check the transcription against the stem (see *Review against the stem*) |
| `--notes-from FILE` | | take the bass notes from AnthemScore / Guitar Pro / MuseScore (MusicXML or MIDI) — see *Notes from another transcriber* |
| `--phrase-bars` | `4` | Rocksmith XML: a phrase (Riff Repeater unit) every N bars inside each section; `0` = one per section |
| `--lyrics FILE` | | line the lyrics up with the vocals → `vocals.ultrastar.txt` + `vocals_RS2.xml` (see *Lyrics*) |
| `--language` | guessed | lyrics language: `pt`, `en`, `es`, `fr`, `de`, `it` |
| `--lyrics-aligner` | `auto` | `mms` (speech model), `simple` (no model), `auto` = mms when it loads |
| `--repo DIR` | | load Demucs weights from a local folder (offline) |

## How the bass transcription works

1. The bass stem is downmixed and resampled to 11 kHz.
2. [pYIN](https://librosa.org/doc/main/generated/librosa.pyin.html) tracks the
   fundamental frame by frame (93 ms window, 11.6 ms hop), down to B0 (or the
   lowest open string, if lower); the global tuning offset of the recording (often 10–30 cents off
   A440) is measured and removed before rounding to semitones.
3. **Attacks first, one note per attack.** An onset curve (46 ms STFT) is
   peak-picked in two tiers: strong attacks relative to the loudest one
   nearby, and weaker re-plucks relative to the *typical* attack height,
   accepted only if the short-frame level really rises (≥ 3 dB). This finds
   fast repeated 8ths/16ths without turning the flux wiggles of a ringing note
   into extra notes.
4. Each note's pitch is the median over its first ~110 ms (the fretted note —
   slides and the flat sag of a dying string are ignored); it ends at the next
   attack, an 18 dB drop or when the string stops sounding. A new *stable*
   pitch held ≥ 90 ms without a new attack becomes its own note (hammer-on,
   pull-off, slide target). Attacks without pitch (dead notes) are skipped.
5. Velocity comes from the attack level. Tempo comes from the full mix's beat
   tracker, folded into 60–170 BPM (use `--bpm` for faster songs).
6. Optional quantisation snaps to a beat-synchronous grid whose phase is fitted
   to the notes themselves.

### Measured on real charts

`benchmark.py` scores the transcription against charts you already finished
(see below). On five songs (htdemucs_6s, CPU):

| Song | Note-sequence F1 | Precision | Recall | Your chart's own sync error |
|---|---|---|---|---|
| Delfins – Canção de Engate | 0.81 | 0.76 | 0.89 | ±20 ms |
| Manic Street Preachers – La Tristesse Durera | 0.80 | 0.74 | 0.85 | −110…+125 ms |
| Phil Collins – Do You Remember | 0.50 | 0.51 | 0.49 | ±135 ms |
| Xutos & Pontapés – Circo de Feras | 0.91 | 0.89 | 0.93 | ±135 ms |
| Xutos & Pontapés – À Minha Maneira | 0.81 | 0.81 | 0.81 | −70…+65 ms |

(The previous pitch-run segmentation scored 0.73 / 0.70 on the first two.)
Weak spots: sustained synth-like bass with high double stops (Phil Collins),
and techniques — slap/pop, slides, dead notes are not detected yet.
`htdemucs_ft` separates the bass slightly better (+0.015 F1 on a test clip)
at ~4× the time.

**Basic Pitch** (`pip install basic-pitch`; may not install on the newest
Python versions — use a 3.10/3.11 venv if it fails) adds a
polyphonic engine used automatically for guitar/piano MIDI; for bass it's
reduced to a single line (lowest note wins).

## Which model / settings (GPU)

**BS-RoFormer** (`--model roformer`): the 6-stem BS-RoFormer SW (jarredou) run
through the `audio-separator` package (`INSTALAR.bat -Roformer`, or
`pip install "audio-separator[cpu]"` in the engine's Python). Bass SDR on
MVSEP's multisong set: htdemucs_6s 11.4, htdemucs_ft 12.1, BS-RoFormer SW 14.6.
The model (~0.7 GB) goes to `%LOCALAPPDATA%\stems2midi\models`
(`$STEMS2MIDI_MODELS` or `--repo` to change). Same six stems; slower than
Demucs and without progress during the separation. The option hints suggest
it when the bass stem misses the song's low end or most bars look doubtful.

Tested on 30 s of Delfins *Lugar ao Sol* (1:40–2:10, where htdemucs_6s put
the thin bass in the guitar stem): bass stem's low end 53 dB under the song
with htdemucs_6s, 3.3 dB with BS-RoFormer. On an easy excerpt (*Canção de
Engate*, 45 s) both give the same transcription (F1 0.89 / 0.88 vs the hand
chart). Speed on a 2-core CPU: htdemucs_6s 1.3× real time, BS-RoFormer ~10×
(a GPU makes both fast).

`htdemucs_6s` (default) is the only model with a separate guitar stem.
For the **bass transcription** `htdemucs_ft` is a little better and `--shifts 2`
doesn't help (note F1 vs the charts):

| | `htdemucs_6s` | `htdemucs_6s --shifts 2` | `htdemucs_ft` |
|---|---|---|---|
| Delfins | 0.822 | 0.821 | 0.827 |
| Katy Perry (slap) | 0.579 | 0.584 | 0.606 |

`htdemucs_ft` runs four models, so separation takes ~4× longer: on a 2-core
CPU ~15 min per song instead of ~3–4; on an 8 GB RTX 3050 roughly 1–2 min
instead of under 30 s (estimate) — fine when you only need the bass. Demucs
works on ~8 s chunks, so VRAM use stays well under 8 GB; on an out-of-memory
error the job falls back to the CPU by itself.

## Held notes vs. re-plucks

A same-pitch note that starts right where the previous one ends is kept only
if its attack reaches 25 % of the song's strong attacks (97th percentile of
the onset curve); weaker "attacks" are the wobble of a held or fading note and
are merged into it. Before, a note fading out at the end of a song came out as
a row of short identical notes. Note F1 on 13 charted songs: Delfins
0.822 → 0.858 (18 → 2 stray notes in the fade), Katy Perry 0.579 → 0.659,
Relax 0.618 → 0.648, the others within ±0.005 (0.30 merged more but cost up to
0.013 elsewhere). `STEMS2MIDI_REPEAT_MIN_ATTACK=0` turns it off.

**A repeat that isn't one** (1.7.1–1.7.2): the same note started twice within
0.15 s, when only one of the two starts is an attack in the stem — the bass's
30–400 Hz band rises ≥ 6 dB there, and < 3 dB at the other (or the other sits
≥ 8 dB below it) — becomes one note from the real attack. On the GNR stems
(*Dunas*, *Sangue Oculto*, *Sub 16*) the fake start sat in the dip before the
attack (the end of the previous note, finger / pick noise: 10–28 dB under
it), 50–140 ms early, or in the middle of a held note: 69 / 21 / 5 notes out
of 698 / 603 / 823. A later start is dropped only under 3/4 of a 1/16 (a
re-pick of a ringing string may not show a rise); repeats where each start
(or neither) is an attack stay — e.g. the fast 1/16s in *Sub 16* at 3:13.
Two starts under 80 ms and 0.6 of a 1/16 apart with nothing to choose are
merged from the first. Notes from a Guitar Pro / MIDI file are left alone.

## Beats and bar lines (`--beats`, Beat This!)

The beat map of the XML (and the tempo for quantizing) comes from the full mix.
With **[Beat This!](https://github.com/CPJKU/beat_this)** installed (Foscarin,
Schlüter & Widmer, ISMIR 2024, MIT; `ATUALIZAR.bat -BeatThis`, or
`pip install beat-this einops soxr rotary-embedding-torch`) it is used by default
(`--beats auto`): it also gives the bar's first beat, so the bar lines no longer
have to be guessed from the bass notes. Its model (~80 MB) is downloaded on the
first use, or put `beat_this-final0.ckpt` in the models folder
(`%LOCALAPPDATA%\stems2midi\models`). Without it — or with `--beats librosa` —
librosa's tracker is used as before.

Against hand charts (beats within 70 ms, local drift allowed): Canção de Engate
librosa 0.98 / Beat This 0.99 (bar lines 0.97); À minha maneira (159 BPM)
librosa tracked half time (80.8 BPM, 0.65) — Beat This the chart's tempo (0.995,
bar lines 0.97); Circo de feras both at half the chart's 206 BPM (0.87 / 0.88).
Tracking the drums stem instead of the mix didn't help. ~10 s per song on a CPU.

## Tuning: auto (4-string) and auto5

The bass is tracked down to B0 whatever tuning you pick (pYIN can't go lower:
a note heard an octave too low, under its floor, is tracked again with a longer
frame, so it keeps its name — A1 heard as A0 used to come out as A#). With
`auto` (the default) the tuning comes from the **lowest note played often**
(≥ 8 times and ≥ 4 % of the notes): D#1 → E♭ standard, D1 → Drop D, otherwise
E standard; notes below D1 are taken as the bass's sub-octave (synth / 808
bass, octave slips) and moved up an octave, with a warning when there are many.
`auto5` does the same but picks a 5-string in B standard when the song often
goes below D1. With a fixed tuning, a warning suggests lower strings when
**at least 10 notes and 8 % of all notes** fall below the lowest open string
(they are moved up an octave). Measured on 15 charted songs: Korn *Word Up* (D standard)
30 % of its notes below E1, Primus 17 %; the E-standard songs 0–6 % (slides,
octave slips) — tracking down to B0 changed the E-standard songs' scores by
< 0.01.

**Sub-bass under the floor** (1.8.1): a synth / 808 sub-bass two octaves down
(F0 = 22 Hz, G#0 = 26 Hz), whose sound is mostly its 2nd–3rd harmonics, gave no
pitch at all, so whole bars stayed empty ("bass sounds where there is no
note"). Where the stem is loud but no pitch was found for ≥ 0.25 s, it is
tracked again down to D0 with a 4× longer frame; those notes are then moved up
by octaves like the others. Halocene *Tattoo*: loud frames with a note 70 % →
95 %; Lauren Babic *Easy On Me*: 56 % → 79 %; GNR, Klepht, Plutónio, Engate:
0–3 notes more. The review judges such a note on its octave above (the
CQT starts at A0); its mean doubt per bar went 0.81 → 0.74 and 0.83 → 0.70.
`--retranscribe` on a result folder transcribes `bass.wav` again with the
current version (no new separation; the earlier beats, parts and slap kept).

**Rocksmith's tuning name**: Rocksmith matches all six tuning values of a bass
arrangement against its named tunings, so the unused string4/string5 now carry
string3's offset (E♭ standard = −1 ×6). With 0 there, an E♭ bass showed as
*Custom tuning* (fixed in 1.8.1; run the folder again for the XML).

**Pick or fingers** (1.9.6): tried to tell them apart from the stem (attack
brightness, click shape, rise time) on four labelled songs — Nestor and In the
End (picked), Drive and Fear of the Dark (fingers). The bass's tone and the mix
weigh more than the attack: Fear of the Dark (fingers) has the sharpest
attacks, Drive (fingers) the softest, the picked songs fall in between. So it
is an option for now (`--picked`, a checkbox on the plugin screen); detection
needs many more labelled songs.

**Fast repeats of one note** (1.9.5): palm-muted 8ths or picked 16ths on one
note barely dip in the low end, so they came out as one long note (The Final
Countdown: 446 of 1264 tab notes missing, Drive 137 of 615). Two changes,
measured on seven reference charts (The Final Countdown GP, the official Drive,
In the End and Nestor charts, three hand charts) with BS-RoFormer stems:

* the onset threshold goes from 0.3 to 0.2 of the local maximum;
* a weaker onset (0.15) inside a note splits it when it sits on the 1/16 grid
  and the stem shows the pick / finger click (1.5–6 kHz rise ≥ 10 dB) together
  with a low-band rise (≥ 3 dB).

Note F1: The Final Countdown 0.75 → 0.85, À minha maneira +0.06, Nestor +0.05,
In the End +0.05, Drive +0.03, Engate −0.01, Circo −0.02 (mean +0.04).

**Notes a semitone off / off the rhythm** (1.8.12), measured against a Guitar
Pro tab of *The Final Countdown* (1264 notes):

* a short note with no attack of its own, one semitone off the note it grew
  out of, right before that note is plucked again (A A♯ A, the A♯ ~130 ms) is
  the fading note's pitch wobbling, not a note: it goes back into the note
  before. 76 of the 131 extra notes, none of them in the tab; notes 894 → 815
  with the same 759 matching the tab (F1 0.70 → 0.73). Other songs: 0–2 each;
* a note shorter than 3/4 of a 1/16, off the 1/16 and triplet grid and
  crowding a neighbour is strum / fret noise or a slide's passing pitch: it
  goes into the note before and is listed in the warnings (André Sardet,
  acoustic: 15, mostly a semitone off; other songs 1–2).

`--cents-min` (ini `cents_min`, default 15 ≈ A444 / A436) sets from how many
cents off A440 the recording gets a `centOffset`; the notes are read on the
recording's own grid either way.

**Problems** (1.8.11): the worst signs are listed first as `PROBLEM: …` (red on
the plugin screen, `!!!` at the end of the command line) and written to
`_PROBLEMS.txt` in the result folder — the run still finishes. They are: a
low-quality source (under 32 kHz, mono, under 96 kb/s), a nearly empty bass
stem (30 dB or more under the song's low end), a review with a quarter of the
bars likely wrong or a stem that is hard to read, and a third of the bass notes
above the 12th fret (the stem holds guitar, piano or voice). `--recheck` lists
them too. To find every such song after a batch: `dir /s /b _PROBLEMS.txt`.

**Held notes cut in pieces** (1.8.11): when half the notes or more start with
no new attack right after a note of the same pitch (a long synth / pad note,
Dulce Pontes' *Canção do Mar*: 483 pieces → 91 notes), the bass is transcribed
again as `--sustained` by itself; `--no-auto-sustained` keeps the pieces.

**Empty bass stem** (1.8.10): when the chosen separator (e.g. roformer) gives a
bass stem with (almost) nothing in it — 50 dB or more under the song's low end
(40–250 Hz) — the song is separated again with htdemucs_6s, and that result is
kept when it has the bass. Seen with a 22 kHz mono, ~50 kb/s MP3 (João Pedro
Pais, *Mentira*): BS-RoFormer put the whole song in the vocals stem. A
low-quality source (under 32 kHz, mono or under 96 kb/s) also gets a warning:
a better copy of the song gives better stems.

**Recordings off A440** (1.8.8): older records were often mastered from tape
running a little fast or slow, so the whole song sits 20–50 cents away from
A440 (Alcoolémia's *Não sei se mereço*: +40 cents). The notes are already read
on the recording's own grid, so the tab is right, but a bass tuned to A440
sounds out of tune with the song. After transcribing, the tool measures the
pitch heard during the long notes against the notes themselves
(`tuning_cents` in `bass.notes.json`) and, from ±15 cents (`--cents-min`), writes it as the
arrangement's `centOffset` (Rocksmith XML → DLC Builder's *A440* tuning pitch,
and the feedpak), so the tuner asks for the bass that much higher or lower.
The review's pitch check uses the same offset. Result folders from earlier
versions get it when the folder is run again (no new transcription).

## String & fret choice (`fretting.py`)

A pitch can be played in several places (E2 = D-string 2, A-string 7, E-string
12). `fretting.assign_frets()` picks one place per note for the whole line at
once, with these priorities:

1. **fewest / smallest hand jumps** — the hand is modelled by its anchor (index
   finger fret, reaching 4 frets); moving costs `3 + 1 per fret`, ×1.5 inside
   fast runs (< 150 ms between notes), ×0.5 when there's a rest ≥ 0.5 s;
2. **at or below the 12th fret** — +0.5 per fret above 12;
3. tie-breakers: lower positions, no string skipping, no 4-finger stretch below
   the 5th fret, open strings free in the first positions but discouraged when
   the hand sits at the 5th fret or higher; an open string within 0.6 s of a
   fretted note on the string just below it costs 1.0, so the note goes to
   that string's 5th fret and the hand stays on one string (Incubus *Drive*:
   A0 E3 A0 E3 → E5 E3 E5 E3). String/fret agreement with Drive's official
   chart 0.71 → 0.91; with six hand charts 0.88 → 0.91 on average (Phil
   Collins +3 %, Manic −1.7 %, the others within 1 %).

The optimum over the whole line is found by dynamic programming (Viterbi over
fingering × hand position), so it can accept a slightly higher position now to
avoid a jump later. Double stops/chords are assigned to distinct strings within
one hand span. Notes outside the instrument's range move by octaves (or are
dropped with `out_of_range="drop"`), with a warning. On random 300-note lines it
needs ~3× fewer position shifts than a "lowest fret" greedy choice. All weights
live in `fretting.Weights`. For Guitar Pro input the tab already has strings
and frets, so this is only needed to re-fret for another tuning/string count.

**Open strings or fretted notes (`--fewer-open-strings`, ini `fewer_open = yes`).**
On 45 charts by DjPavs, Dell and Shotfirer only 53 % of the disagreements were
about the hand position; most of the rest was an open string here where the
charter frets the note (the open A vs. the E string's 5th fret). Their charts
have 9 % open strings, these 19 %. With the option an open string costs as
much as a hand shift (`open_any` 1.0, `shift` 2.0): string/fret agreement
0.67 → 0.76 on those 45, 0.69 → 0.72 on 11 other charters' charts, but 0.91 →
0.85 on five of André's own charts, which use open strings — so it is a
style, off by default.

## Slap & pop

Slap bass follows a simple playing rule: **inside the parts you slap, notes
with their own attack on the lower strings (E/A, plus B on a 5-string) are
slaps and on the two highest (D/G) pops** (hammer-ons/pull-offs/slides stay
plain) — that's where the charters put them too (in the 11 charts, 79 % of
slaps on E/A — Relax and Primus also slap the D string — and 98 % of pops
on D/G). The transcription has no strings, so
the boundary is a pitch: up to E2 (A string, 7th fret) slap, F2 and up pop
(tested 0–5 semitones above open D: E2/F2 is best), and the notes are then
fretted with slaps on E/A and pops on D/G. So the work is to
know *where* the slap parts are; the per-note marking is then automatic.
Tested on 11 slap/pop CDLCs (Delfins, Dirty Loops, Primus, Korn, Frankie Goes
to Hollywood, Lenny Kravitz, Seinfeld, Katy Perry, Jamiroquai, 2× RHCP) and
4 fingerstyle ones.

* **Transcription:** `--slap all`, `--slap "0:32-1:05, 2:10-2:40"` or
  `--slap auto` (UI: *Slap sections*). Notes get `"tech": "slap"|"pop"` in
  `bass.notes.json`, ▲/● markers in the piano roll and an `S`/`P` row under
  the tab. With the sections taken from the charts, end-to-end slap F1 is
  0.87–1.00 on Delfins, Korn, Relax, Katy Perry, Can't Stop and Dark
  Necessities (pop 0.74–1.00 where the chart has pops); it is low where the
  transcription itself is (Primus, Seinfeld, Dirty Loops) and zero on Lenny
  Kravitz's *Fly Away*, whose slapped verses are almost inaudible in the mix
  (both Demucs models return a silent bass stem there).
* **`--slap auto` (experimental)** guesses the sections from the attack
  sound (`slapdetect.py`, a small model in `slap_model.json`; leave-one-song-out
  on the 15 songs: slap F1 0.86–0.97 on Delfins, Katy Perry and Dark
  Necessities, 0.4–0.7 on Korn, Relax, Primus, Seinfeld, near zero on Can't
  Stop and Fly Away; on fingerstyle songs it wrongly marks 5–17 % of the
  song). It prints the sections it chose — treat them as a first draft, fix
  them (UI: *Edit these sections*) and re-run.
* **Octave pops** (pop an octave above the slap just played) are fretted with
  the octave shape — two strings up, two frets higher (slap E-3 → pop D-5,
  A-5 → G-7), as charters do for 99 % of them (395/398 in the 11 charts); the
  plain fretting matched 84 %, now 96 %.
* **Pops an octave low:** when the slapped root keeps ringing under the pop
  (octave patterns), the transcription often keeps the root's pitch — 68 % of
  the pops in *California Gurls*, ~15 % in *Can't Stop*. A spectral fix was
  tried and rejected (it broke as many notes as it fixed), so check octave
  pops when correcting the notes.
* **Pop vs slap from the sound:** the high octaves (C6–C8, the click you see
  in AnthemScore) were measured on the 11 songs: pops *and* slaps both have
  them (that is what `--slap auto` uses to find the slapped parts), but they
  don't tell a pop from a slap — leave-one-song-out AUC 0.37–0.79, versus
  0.76–1.00 for plain pitch, which is the rule used.
* **Finished charts (`chart_tools.py`)** — the most useful today: after you've
  corrected the notes, mark slap/pop in EOF's XML in one go instead of note
  by note:

  ```bash
  python plugins/stems2midi/chart_tools.py slap "PART REAL_BASS_RS2.xml" --sections "0:21-0:42, 1:26-1:38, 2:46-3:25"
  ```

  writes `PART REAL_BASS_RS2.slap.xml` (all difficulty levels, existing marks
  kept, `--clear` to redo, `--include-legato` if your charts slap hammer-ons
  too). Against the charters' own marks: Delfins slap F1 0.95 / pop 0.91,
  Dirty Loops 0.85 / 0.77, Primus 0.71 / 0.78 (Primus also slaps the D
  string). Import it back in EOF (File → Import → Rocksmith) or take it to
  DLC Builder.

## Benchmark against your own charts (`benchmark.py`)

Put each finished song in its own folder with the Rocksmith bass XML from EOF
(`PART REAL_BASS_RS2.xml`) and the audio it is synced to (`guitar.ogg`), then:

```bash
python plugins/stems2midi/benchmark.py "C:\...\myCDLCs\Work"
python plugins/stems2midi/benchmark.py WORK --only Delfins --model htdemucs_ft
python plugins/stems2midi/benchmark.py WORK --reuse-stems      # re-transcribe, don't separate again
python plugins/stems2midi/benchmark.py WORK --slap-from-chart  # also score slap/pop (sections from each chart)
```

It writes `report.md` / `report.json` (plus each song's `bass.mid`,
`bass.tab.txt`, `bass.notes.json`) to `WORK/_stems2midi_benchmark/`.
Fret-hand mutes are left out (no pitch). **Note-sequence F1** matches same
pitch in the same order within ±0.3 s, so it doesn't depend on how well the
chart itself is synced; **strict F1** needs ±50 ms. The report also gives the
chart's own sync error vs. the detected attacks, string/fret agreement of
`fretting.py` with your tab, beat-tracking accuracy and the techniques your
chart uses.

## Measuring against other charters (`dataset.py`)

To tune the transcription on many songs: unpack charts you have (CDLC from
experienced charters, official songs) with your usual tool so each song folder
holds the bass arrangement XML (`arr_bass_RS2.xml`, `*_bass.xml`…) and the
song's audio (`.ogg` / `.wav`) anywhere below it, then on the PC with the GPU:

```bat
dataset.bat scan "D:\CDLC\unpacked"                       :: labels only: seconds
dataset.bat run  "D:\CDLC\unpacked" --shuffle --limit 50   :: separate + transcribe + compare
dataset.bat run  "D:\CDLC\unpacked" --where picked --limit 40
```

`scan` writes `_stems2midi_dataset\index.csv` (charter = first folder under
the root, artist / title, pick or fingers, slap / pop and other techniques,
tuning, tempo, fast repeats). `run` separates the bass (BS-RoFormer, kept as
`songs\<id>\bass.flac`), transcribes it and compares with the chart:
`songs\<id>\result.json` (note F1, missed fast repeats, the chart's and this
version's notes, the slap guess) and `curves.npz` (pitch / level / onset
curves and attack features at every chart note — enough to re-run the
segmentation without the audio). A song with results is skipped, so a run can
stop and go on later; `--force` redoes it. A raw unpack (DLC Builder's *Unpack PSARC*: `songs\bin\*.sng`, `audio\*.wem`,
`manifests\…\*_bass.json`) has no readable notes; `scan` still lists those songs
with the labels of the manifest (pick, techniques, tuning, tempo, notes) and
`chart` = "manifest only", so you can pick the ones worth importing with
*Import PSARC* (which writes `arr_bass_RS2.xml` + `.ogg`). `--where` takes `picked`,
`fingered`, `slap`, `repeats` (≥ 20 % fast repeats) or part of a charter's /
song's name. To share the results, copy the folder without the `.flac` files.
It reads XML and audio only.

First sample (2.0.1, 45 songs: 19 Dell, 21 DjPavs, 5 Shotfirer; 16 picked,
18 fingers, 11 slap): pitch-class F1 0.75 (picked 0.83, fingers 0.75, slap
0.66), exact F1 0.65. Of the 35 310 chart notes, 10.8 % have no note of ours
within 50 ms, 7.5 % are fast repeats of the same note, 2 % are a semitone off
(mostly one song each: Mika, Miles Davis, a live album), 3.4 % another pitch.
Our notes came 27–30 ms after the charted ones (→ `rsexport.ADVANCE_S` 15 →
25 ms). Pick vs fingers from the attack (8 features, ridge, leave-one-out):
62 % right vs 53 % always guessing "fingers" — not reliable, so `--picked`
stays a choice. Fretting: see `--fewer-open-strings`.

## Defaults (`stems2midi.ini`)

Any command-line option can get a default in `stems2midi.ini` — the Windows
installer writes one to `%APPDATA%\stems2midi\stems2midi.ini` (Linux/macOS:
`~/.config/stems2midi/stems2midi.ini`; also read next to the plugin folder and
from `$STEMS2MIDI_CONFIG`). The command line always wins.

```ini
[defaults]
; seconds of silence EOF adds at the start of guitar.ogg — the Rocksmith XML
; is moved by this much (same as --shift); also used by the FeedBack plugin
lead_silence = 5
;tuning = auto
;model = htdemucs_6s
;language = pt            ; lyrics language (default: guessed from the text)
;phrase_bars = 4          ; Rocksmith phrase (Riff Repeater unit) length; 0 = one per section
;charter = ALSRC          ; author of the DLC Builder project (and its DLC key)
;fetch_meta = yes         ; look up album art + lyrics on the web (iTunes, LRCLIB)
;dlc_project = yes        ; write Artist_Title.rs2dlc + song.ogg next to the XML
;gp_export = yes          ; write bass.gp5 + bass.examples.gp5
;model = roformer         ; BS-RoFormer (needs INSTALAR.bat -Roformer)

[feedback]
; where the installer copies the plugin
plugins_dir = C:\Program Files\feedback\current\resources\slopsmith\plugins
```

The plugin screen shows which file it read (Engine panel).

## Song parts from the start (`--parts`)

```bash
python stems2midi.py "Band - Song.mp3" --parts "intro=0:00-0:21, verse=0:21-0:42, chorus=0:42-1:05" --slap verse,chorus
```

**`--parts auto`** finds the parts in the audio (`structure.py`: bar-by-bar
harmony and timbre, recurrence + Laplacian spectral clustering — McFee & Ellis
2014) and numbers them: `intro 1 (A) 0:01 · verse 1 (B) 0:37 · chorus 1 (C)
1:06 · verse 2 (B) 1:37 …` — the same letter means the same music. Names are a
guess (loudest repeated part → chorus, the other main repeated part → verse, a
part that always comes right before the chorus → prechorus, one-offs before /
after → intro / outro, in the middle → bridge). The full list is printed (UI:
*Edit these parts* copies it into the field) so you can fix the names and run
again. Against 7 charted songs: boundaries within ±2.5 s F 0.62, same-part
agreement 0.67, names right on 52 % of the bars (Can't Stop 96 %, Fly Away
76 %, Word Up 72 %, California Gurls 60 %; songs whose parts differ mostly in
the vocals score lower). `--slap verse,chorus` works with `auto` too.

`--parts` (UI: *Song parts*) names the first occurrence of each part (times
in the audio file you give); the repeats are found by their notes and the
XML gets the Rocksmith sections/phrases, as `chart_tools.py structure` does.
`--slap` then also takes part names: `--slap verse,chorus` slaps every verse
and chorus. A result folder can be redone the same way:
`stems2midi.py "Band - Song_stems" --parts "…" --slap verse`.

## Songs where the bass stem holds more than the bass (`--only`, `--sustained`)

Demucs puts *every* low instrument in the bass stem: orchestral cellos and
double basses, piano left hand, synth bass. In Queen's *Who Wants to Live
Forever* the bass guitar only comes in at 2:50 — before that the "bass" is the
orchestra (447 of 738 notes). Two options:

* `--only "2:50-5:20"` (times in the song, or bar numbers as in EOF:
  `--only "40-90"`) — notes elsewhere are dropped. On a result folder it works
  on the existing transcription (the full one is kept in
  `bass.notes.full.json`). UI: *Bass plays only in*.
* `--sustained` — ballads, long held notes over strings / pads: a repeated
  note counts only when the level clearly rises again (≥ 4 dB), and double
  triggers (a very short note and the same pitch right after) are merged. On
  that song: 291 → 87 notes after 2:50. Not the default: on the benchmark songs
  it costs a little on fast repeated notes. UI: *long held notes (ballad)*.

Slow songs may also get a doubled tempo (143.6 instead of ~72 BPM): the bar
lines come out half as long — `--bpm 72`.

## Second pass: options worth a re-run (`suggest.py`)

After the first pass the tool looks at what it found and prints the options
worth trying, with the reason, in the warnings and at the end of
`bass.review.txt`, plus one command that re-runs on the result folder (its
bass stem — no new separation; the beats, slap sections, parts, `--only`,
`--sustained` and a set `--bpm` of the earlier run are kept):

| Hint | When | Fired on |
|---|---|---|
| `--sustained` | ≥ 25 % of the notes start right after the same pitch with no dip in level (a held note cut in pieces) | Queen 44 %; others ≤ 17 % |
| `--only "1:40-4:32"` | ≥ 10 % of the notes (≥ 20, ≥ 20 s) come from stretches where the stem is 12+ dB under its loud part | Queen 42 %; others ≤ 1 % |
| `--bpm` half | tempo ≥ 135 with the held-notes hint | Queen (143.6 → 71.8) |
| `--bpm` double | tempo ≤ 85 with a note every ≤ 0.3 beat | Xutos *À minha maneira* (80.7 → 159) |
| `--notes-from` | the review finds most bars doubtful (+ how weak the fundamental is) | Bandeira (fundamental 9 dB under the harmonics) |
| `--model htdemucs_ft` | the bass stem's low end (40–250 Hz) is 12+ dB under the song's in its best quarter of 4 s windows — the separation put the bass elsewhere (a thin / high bass taken for guitar by the 6-stem model). Already on `htdemucs_ft`: `--skip-separation` with a stem from another separator. Runs the song again (new separation) | Delfins *Lugar ao Sol* (29.7 dB; a web separator's stem: 4.2); Bandeira 4.7 |

None fired on the other benchmark songs. They are hints, not automatic
changes: each option also hurts some songs (e.g. a 3 dB re-pluck rule gains
on Delfins and loses 3 points on Manic). Choosing between two transcriptions
bar by bar with the review score was tried and gained nothing (≤ 0.001 F1 on
7 songs): the review spots doubtful bars but can't tell which of two
plausible readings is right. `--no-suggest` turns the hints off; a 5-string
bass is already suggested by the tuning check.

## Notes from another transcriber (`--notes-from`, `notesimport.py`)

Some bass sounds are hard for the built-in tracker. When the bass has almost
no fundamental — thin mixes: in Delfins' *A Bandeira* the low E is 20–35 dB
below its 3rd harmonic (B2) in the stem — it locks on the harmonic (B2/C3
instead of E1) or hears no note at all, and notes go missing. A neural
transcriber such as **AnthemScore** copes better, but its MusicXML / MIDI sits
on a fixed tempo grid that drifts away from the band. `--notes-from` takes those
notes (pitches as they are) and puts them on the song's time:

1. global fit — tempo ratio and offset with the most notes on an attack of the
   bass stem; bass lines repeat, so fits one or two beats off score almost as
   well: the candidates are told apart by how well the stem sounds those
   pitches (or their harmonics) at those times. Files written at half / double
   (or 3:2) the song's tempo — common in hand-made tabs — are tried when the
   file's length says so, and when fewer than half the notes land on an
   attack every ratio from 0.4 to 2.6 is (a tab typed in at 100 BPM for a
   57.5 BPM song: Plutónio *Meu Deus*, ×1.74);
   when even the best ratio leaves the stem not sounding the file's pitches
   (the band's tempo changes where the file's doesn't — Iron Maiden *Fear of
   the Dark*, tab at a fixed 75 BPM), the notes are lined up one by one with a
   quick transcription of the stem (pitch classes, semi-global alignment),
   and the result kept if it fits better;
2. segment re-fit — every 16 notes may move up to ±1 s (a cost for moving
   keeps repetitive lines from jumping a beat): follows the places where the
   band holds a beat longer than the file;
3. local warp — the median distance to the nearest attack, smoothed over
   ±8 s, follows the tempo drift;
4. every start snapped to the attack it sits on (±60 ms); overlaps cut;
5. every end trimmed to where the stem goes quiet (10 dB under the note's
   peak): notation programs write bass lines legato, filling the rests, and
   the chart would otherwise hold notes through silences.

On a result folder, the slap sections and song parts of the earlier run are
kept unless `--slap` / `--parts` are given.

**Only some bars from the file** — `--use`:

* `all` (default) — every note from the file;
* `doubtful` — the built-in transcription, and the bars the review flags
  (*likely wrong* / *worth a check*) taken from the file;
* `"12-30, 45-60"` (bar numbers as in EOF) or `"1:02-1:30"` (times as in EOF,
  i.e. with the lead-in) — those bars from the file.

The result says which bars came from the file. On stems the review can hardly
read (no fundamental — *A Bandeira*) both versions score alike, so `all` is
usually better there; `doubtful` helps where the built-in transcription is
mostly right. UI: the select next to the file.

Then the usual: beat map, strings/frets, slap/pop, song parts, phrases,
Rocksmith XML, review.

```bash
python stems2midi.py "Delfins - Bandeira.mp3" --notes-from "Bandeira (AnthemScore).musicxml"
python stems2midi.py "Delfins - Bandeira_stems" --notes-from bandeira.mid     # on an earlier result
```

UI: *Bass notes from another transcriber* (file) in the form. The result says
how many notes fell on an attack and the tempo difference (*A Bandeira*:
749 notes, 80 % on an attack, the file 1.5 % slower than the song,
+2.63 s), and the stretches where the file's notes mostly miss the attacks (a
part missing, repeated or played differently in the file). Accepted:
`.musicxml`, `.xml`, `.mxl`, `.mid`, and Guitar Pro (below).

### Guitar Pro tabs (`.gp3` `.gp4` `.gp5`, `.gpx` `.gp`)

A tab of the song (Ultimate Guitar, Songsterr exports, your own) given to
`--notes-from` is read with FeedBack's Guitar Pro reader (`lib/gp2rs.py`, the
GP import's; `.gpx`/`.gp` through `lib/gp2rs_gpx.py`; the installer ships both
in `vendor/`; needs PyGuitarPro) and lined up the same way. On top of the
notes it keeps what the tab says:

* **the bass track** — the first track marked as bass (MIDI program 32–39 or
  a bass tuning, but not one named strings / synth / vocals… — MIDI-made
  files put those on low tunings; a name with bass/baixo breaks ties); a file
  with no bass track says so and lists the tracks; `--track 2` or
  `--track "Bass 2"` for another (UI: the box under the file);
* **as performed** — repeats, voltas, D.S./D.C./Coda/Fine expanded, tempo
  changes followed (`.gpx`/`.gp`: FeedBack's GP6–8 reader plays repeats
  once — the tool warns; save as `.gp5` then);
* **the tuning** (with *Bass tuning: auto*: 5-string, drop D, E♭… as in the
  tab) and **each note's string and fret** — the tab's fingering instead of
  the tool's;
* **slap / pop** and **hammer-on / pull-off / slide** marks;
* dead notes help the fit and are then left out (no pitch);
* a bass tabbed on a guitar-tuned track (E2 A2 D3 G3 B3 E4) is moved an
  octave down and fretted by the tool.

Measured on the five songs with a tab and a hand-made chart (bass stem from
the MP3; aligned F1 vs. the chart, strings/frets in agreement):

| Song | Tab | Lined up | F1 | Strings/frets |
|---|---|---|---|---|
| Delfins — Canção de Engate | 110 BPM | +5.83 s | 0.998 | 100 % |
| Manic — La Tristesse Durera | 98 BPM, 142 dead notes | +3.27 s | 0.958 | 100 % |
| Phil Collins — Do You Remember | 93 BPM | +3.29 s | 0.972 | 100 % |
| Xutos — À minha maneira | 158 BPM | +13.35 s | 0.924 | 100 % |
| Xutos — Circo de feras | 187 BPM for a 96 BPM song | ×1.94, +5.07 s | 0.982 | 100 % |

(The built-in transcription on the same stems: 0.79–0.86.) Without the
segment re-fit Delfins was 0.853 (the band drifts a beat's worth after 2:50);
without the double-time search Circo was 0.17. The AnthemScore MusicXML of
Circo de feras gains the same way (0.17 → 0.98).

```bash
python stems2midi.py "Xutos & Pontapés - Circo de feras.mp3" --notes-from "Circo de feras.gp5"
python stems2midi.py "Circo de feras_stems" --notes-from "Circo de feras.gp5" --track 2
```

When most bars of a song look doubtful to the review (a stem like this), it
ranks the bars within the song instead (the worst 15 % = *likely wrong*, the
next 15 % = *worth a check*) and says so.

### One example of each part (`--sections-from`, `gpsections.py`)

`bass.review.txt` ends with the song's parts guessed from the audio (same
letter = same music, bars numbered as in EOF, doubtful bars per part), the
bars to write as the example of each letter (as long as its shortest
occurrence, where the review trusts the transcription most) and the
`--parts` spec to correct and reuse.

When the stem is hard to read but the song has few different parts, write
**each different part once** in Guitar Pro (bass track, .gp4/.gp5; .gpx/.gp
also read) and start each with a **marker** (Section → Marker) named like the
part: intro, verse, chorus, bridge, solo, outro, riff… (Portuguese works too:
refrão, verso, ponte, introdução, final). A riff that the verse just repeats
needs writing only once; order and tempo don't matter; a part that ends
differently can be a second example with the same name.

    stems2midi "Delfins - Canção de Engate.mp3" --sections-from exemplos.gp5
    stems2midi "Delfins - Canção de Engate_stems" --sections-from exemplos.gp5   (result folder)

Each example is slid over the song beat by beat and compared with the bass
stem (its notes on the stem's attacks with the stem sounding their pitch; the
stem's attacks there covered); the best set of non-overlapping placements is
kept (dynamic programming over the beats). There its notes — strings, frets,
slap/pop, hammer-ons — replace the built-in transcription; elsewhere (fills,
variations no example matches) the transcription stays and the review flags
it. The beat grid is the tracked one or, when the examples fit a constant
tempo better (a wrong tracked tempo, a stem without drums), a constant grid
found near the tracked / the file's tempo. The marker names become the
Rocksmith sections (unless `--parts` is given). The warnings list where each
example was placed and which weren't found.

Measured on *Canção de Engate* (Delfins; hand chart, 469 notes) with 12
examples of 8 bars (364 notes, near-duplicate blocks of the full tab left
out) and only a low-pass of the mix as the "stem": examples placed over 93 %
of the song, F1 0.95 there (time error p90 23 ms), 0.88 for the whole song
(built-in transcription alone: 0.42; the full tab: 0.99). With a wrong
tracked tempo (117 vs 112 BPM) the constant grid takes over: 0.82.

## Review against the stem (`review.py`)

After transcribing, every bar is checked against the bass stem and the bars
most likely to have mistakes are listed, so the review in EOF can start there
instead of listening to the whole song. Per bar it measures:

* **attacks with no note** — clear attacks in the stem with no note starting
  there (often pops / ghost notes the pitch tracker heard as unpitched, or fast
  runs);
* **notes without a clear attack** — possible ghosts of a held note;
* **pitch not clearly in the stem** / **a different note sounds stronger** /
  **octave below/above sounds stronger** — wrong note or wrong octave;
* **bass sounds where there is no note** — missing or too-short notes;
* **bass very quiet** — quiet bars are guesswork (fades, breaks).

A small model (`review_model.json`, trained on 15 hand-made charts) turns these
into the chance the bar has mistakes: **bad** (red) and **check** (amber).
Tested leave-one-song-out: the bars flagged as most suspect (top quarter) had
mistakes 83 % of the time, against 52 % for the least suspect quarter
(AUC 0.71; 0.6–0.86 on most songs, weaker on very busy or synth bass).

Where to see it:

* `bass.review.txt` in the result folder — bars sorted most suspect first,
  numbered like the bars in EOF, with the time in the song and in EOF
  (`[…]`, when `lead_silence` / `--shift` is set);
* the piano roll in FeedBack — red/amber bands over the bars, and a
  *Bars to review* list under it (click a bar to hear the stem there);
* `notes.json` → `review`.

`--no-review` skips it (it takes a few seconds).

### Bass vs drums (`drumcheck.py`)

When the separation gives a drums stem (every model does; in a result folder
only if `drums.wav` was kept), the bass notes — where the XML places them —
are compared with the drums. Nothing is moved; it's a check:

* **with the kick** — how many notes start with a kick drum hit (±60 ms) and
  the median distance to it. The kick's attack is taken where its envelope
  (30–150 Hz, zero-phase filter) reaches half of the hit — the STFT onset
  curve puts a kick ~50 ms late. A constant offset over 20 ms gets a warning
  ("the attacks may be detected late, or the bassist plays behind the beat")
  with the shift that would cancel it; ±15 ms is the precision of the check.
  On *Canção de Engate* (drums taken from the backing track, so approximate)
  the bass stem's own attacks sit +3 ms from the kick and the notes as
  exported +5 ms — the export's 15 ms advance (`ADVANCE_S`, fitted on hand
  charts) checked against the drums.
* **away from the drums** — notes that start more than 50 ms from every drum
  hit *and* more than 40 ms off the 1/16 grid: often separation leftovers or a
  misplaced attack, listed (time in the song / in EOF) to listen to. When they
  are more than 10 % of the notes (a busy, syncopated part, or the beats are
  off) they are only counted.

The line goes to the warnings and the block to `bass.review.txt`;
`notes.json` → `drums_check`. `--no-drums-check` turns it off.

## Lyrics → UltraStar Creator / EOF / Rocksmith (`lyrics.py`)

Give the lyrics as plain text — **one sung line per line, every repeat written
out** (no `[Chorus] x2`; lines like `[Chorus]` or `(x2)` are ignored) — and the
tool lines every syllable up with the vocals stem:

```bash
python stems2midi.py "Band - Song.mp3" --lyrics letra.txt          # with the transcription
python stems2midi.py "Band - Song_stems" --lyrics letra.txt         # later, on a result folder
python lyrics.py "Band - Song_stems" --lyrics letra.txt --language pt  # same, lyrics only
```

In FeedBack: paste them in *Lyrics* before starting, or later under the result
(*Lyrics → Paste the lyrics…*; needs the vocals stem, which a run with lyrics
always saves).

You get, in the result folder:

* `vocals.ultrastar.txt` — UltraStar song (`#BPM:400`, `#GAP` = first
  syllable, line breaks from your lines, the sung pitch per syllable). Open it
  in **UltraStar Creator** to fine-tune, or import it in **EOF** (PART VOCALS
  track → File › Import › Lyrics). With a lead-in (`lead_silence` / `--shift`)
  the times follow EOF's `guitar.ogg` and `#MP3:guitar.ogg`, like the files you
  make by hand; without one, the song's own audio.
* `vocals_RS2.xml` — the Rocksmith 2014 vocals arrangement (`-` = the word goes
  on, `+` = end of line, like EOF's `PART VOCALS_RS2.xml`) for DLC Builder.
* both files are written **without accents** (ã → a, ç → c, é → e; curly
  quotes and long dashes made plain): Rocksmith's lyric font, EOF and some
  UltraStar tools only take plain letters. `--keep-accents` (or
  `keep_accents = yes` in `stems2midi.ini`) keeps them;
* `vocals.lyrics.json` — the timed syllables (as given, with accents); `lyrics.py <folder> --shift 5`
  (no `--lyrics`) writes the two files again with another shift / names.

An existing **UltraStar .txt** can be given as the lyrics too: its syllables,
words and line breaks are kept and only the times are redone (useful to
re-time a file you split by hand, or one made for another version of the song).

Syllables are split with the `pyphen` hyphenation dictionaries (pt, en, es,
fr, de, it…; installed by the installer) or, without it, simple rules. To
control the split, write it yourself: `un-faith-ful`, `can-ção`.

Two aligners:

* **mms** (default when it loads) — torchaudio's MMS forced aligner, a speech
  model that knows the letters of 1100+ languages. Every syllable is placed;
  a "anything" token between lines absorbs ad-libs, backing vocals and solos.
  Downloads ~1.2 GB once (to `%USERPROFILE%\.cache\torch\hub`); on the GPU it
  takes seconds, on CPU a minute or two.
* **simple** — no model: lyric lines are matched to the sung phrases (pauses
  in the vocals stem), then syllables to the attacks inside each line. Line
  starts are usually right (on a 4-minute test song most lines within 0.3 s),
  words inside lines are rough, and songs whose lines repeat (same chorus line
  four times) can slip by a line — check in UltraStar Creator.

To measure it against a song you already did by hand:
`lyrics.py "<folder>" --lyrics letra.txt --compare "PART VOCALS_RS2.xml"`
prints how far line and word starts are from yours.

## Workflow with EOF (Editor on Fire)

1. Transcribe the song (with a bass tuning; give *Song parts* and *Slap
   sections* — times or part names — if you know them). You get `bass_RS2.xml`
   and `bass.review.txt` (bars to check first).
2. If the EOF project's `guitar.ogg` has EOF's lead-in silence, set
   `lead_silence` in `stems2midi.ini` once, or line the XML up with it: UI *Rocksmith XML … line it up with EOF's audio* (choose
   `guitar.ogg`), or `--align-to guitar.ogg` / `--shift <seconds>`.
3. In EOF, **select the PART REAL_BASS track first**, then File › Import ›
   Rocksmith. Import replaces the *active* track; on a track that isn't a pro
   bass/guitar track it silently does nothing.
4. The notes land in **difficulty 0** (the first difficulty tab), not Expert:
   EOF numbers the populated difficulties from 0 when it exports and reads them
   back the same way. Leave them there — the export works the same and DLC
   Builder makes the other levels.
5. The bar lines don't need fixing bar by bar: notes are placed in seconds,
   the beat map only drives the bar lines, phrase starts and EOF's grid. Fix it
   when the tempo was misread (e.g. half/double — re-run with `--bpm`) or bar 1
   is on the wrong beat. If you move beats, check that EOF didn't drag the
   notes along.
6. Sections and slap/pop: see below (`chart_tools.py structure`), or by hand in
   EOF:
   * slap in bulk: select the notes (drag, or Ctrl+A) → Note › Rocksmith ›
     Toggle › Slap (Ctrl+Shift+S);
   * then pops: Edit › Selection › Conditional deselect (Alt+D) to keep only
     the notes on D/G (the "lanes" are the strings) → Note › Rocksmith ›
     Remove › Slap, then Toggle › Pop (Ctrl+Shift+P);
   * sections: Beat › Rocksmith › Place RS Section (Shift+S) with "Also add as
     RS phrase".
7. Lyrics: import `vocals.ultrastar.txt` on the PART VOCALS track (File ›
   Import › Lyrics), or fix it in UltraStar Creator first; or give DLC Builder
   `vocals_RS2.xml` directly.
8. Export from EOF and build the psarc in DLC Builder as usual.

## Song parts and bulk slap/pop (`chart_tools.py structure`)

Name each part once — its first occurrence — and the repeats are found by
their notes (same pitch at the same beat position for ≥ 60 % of the notes,
bars from the XML's beat map):

```bash
python plugins/stems2midi/chart_tools.py structure "PART REAL_BASS_RS2.xml" \
    --define "intro=0:05-0:21, verse=0:21-0:42, chorus=0:42-1:05" --copy-tech
```

* writes Rocksmith **sections + phrases** (verse 1/2/3…, phrases verse1,
  verse2…; stretches in between become `riff` or `noguitar`) — names must be
  Rocksmith ones (intro, verse, prechorus, chorus, bridge, solo, outro, riff…);
* `--copy-tech`: slap/pop and hammer-on/pull-off of each **first** occurrence
  are copied to the matching notes of its repeats — mark one verse by hand
  in EOF, export, run this, import again;
* `--slap verse,chorus`: mark slap (E/A) / pop (D/G) in every occurrence of
  those parts at once, then fix the few exceptions in EOF;
* prints what it found, with how alike each repeat is (`verse (67%) 1:35`).

Works on EOF's export or on `bass_RS2.xml`; the result is
`<name>.structure.xml` (import with File → Import → Rocksmith, PART REAL_BASS
selected). Plain Python, no extra packages; installer: `chart_tools.bat`.

In EOF itself: select notes (drag, or Ctrl+A) → Note › Rocksmith › Toggle ›
Slap (Ctrl+Shift+S) / Pop (Ctrl+Shift+P); Edit › Selection › Conditional
deselect (Alt+D) keeps only notes on chosen strings; Beat › Rocksmith › Place
RS Section (Shift+S) places one section at a time.

## Lead guitar (`--lead`, experimental)

`--lead` (ini `lead = yes`, a checkbox on the plugin screen) also transcribes
the **guitar stem** one note at a time (pYIN, D2–E6) into **`lead_RS2.xml`**,
a Rocksmith Lead arrangement in E standard (strings and frets chosen like the
bass; hammer-ons from notes without their own attack), added to the DLC
Builder project. It suits solo lines; chords come out as their loudest note.
Needs a model with a guitar stem (htdemucs_6s, roformer); with
`--skip-separation` the input is taken as the guitar stem. Plutónio *Meu
Deus* (BS-RoFormer guitar stem): 474 notes, 85 % on an attack of the stem,
pitch classes in the song's key. Re-running on the folder rewrites it.

### The lead from a Guitar Pro tab (`--lead-sections-from`, `--lead-notes-from`)

The same two ways as the bass, on the guitar stem (both imply `--lead`):

* `--lead-sections-from FILE.gp5` — **one example of each part**, each at a
  marker (intro, verse, solo…), found in the song beat by beat by the guitar
  stem's attacks and pitches (`gpsections.py`) and used wherever it is played;
  elsewhere the built-in transcription stays. The markers become the sections
  when none are given (`--parts`, or the bass's in a result folder).
* `--lead-notes-from FILE` — the whole lead part (Guitar Pro, MIDI or
  MusicXML) lined up with the guitar stem like `--notes-from`.
* `--lead-track N|NAME` — the track (default: a track named lead/solo, else
  the first 6–8-string non-bass, non-drum track; `--track` stays the bass's).

A 6-string tab keeps its strings, frets and tuning (E♭ standard, Drop D…: the
Lead XML gets the offsets); a chord keeps its top note (the Lead XML has
single notes). Every lead run also writes **`guitar.gp5`** and
**`guitar.examples.gp5`** (one example per part, on the song parts found in
the audio — bars where the guitar plays first), like `bass.gp5`. On a result
folder only `guitar.wav` is transcribed again, on the beats and parts the
bass got:

    stems2midi "Song_stems" --lead-sections-from guitar.examples.gp5

On the plugin screen: tick *also a Lead arrangement*, then choose the tab and
*one example of each part* / *the whole song*. Tried on Klepht *Por Uma
Noite* (Songsterr tab, E♭, 5 tracks): the lead track was picked, its 349
notes lined up with the guitar stem (68 % on an attack — that stem also holds
the acoustic rhythm guitar). The guitar stem mixes rhythm and lead, and
htdemucs_6s's is weak: use roformer.

## Rhythm arrangement drafted from the guitar stem (`--rhythm`)

Optional (not on by default): `--rhythm` makes a Rhythm arrangement with no tab
at all — `rhythm.py`'s draft (chords every beat, following the bass, and a
strumming pattern) written as `guitar_rhythm.gp5` + `song_tracks.gp5`, then
taken into `rhythm_RS2.xml` like a tab (below), beat for beat on the song's
bars. In FeedBack's screen: *also a Rhythm arrangement from the guitar*.

```bat
stems2midi.bat song.mp3 --rhythm --chords "G Cadd9 A C D" --strum "baixo cima cima baixo cima cima baixo passagem"
stems2midi.bat "<song>_stems" --rhythm --rhythm-tone acoustic        :: on a result folder
```

`chords.txt` (next to the draft): every chord change as `bar.beat  time  chord`
(the bars of the XML / EOF / Guitar Pro), then the bars four to a line. Edit it
— move a change, fix a chord — and run again with `--chords chords.txt`: its
changes are used as they are (a plain chord sheet only gives the chords).

`--chords` (default auto: the major / minor chords heard in the guitar stem),
`--strum` (default auto), `--rhythm-shapes`, `--rhythm-tone` as below. A tab
written on the song's own bars (this draft, `song_tracks.gp5` after fixing it
in Guitar Pro, `bass.gp5`) is placed beat for beat; any other tab is lined up
with the guitar stem by ear.

**Tone:** `--rhythm-tone acoustic` puts this tool's own acoustic-guitar tone
in the DLC Builder project (Acoustic Emulator → TubePre DI → PA600 cab, studio
EQ + plate reverb, multiband compressor — the chain of DjPavs' acoustic tone in
*Bitch*, with settings of its own) and writes it as `acoustic.tone.json` next
to the project.

## Rhythm arrangement from a Guitar Pro tab (`--rhythm-notes-from`, `--gp`)

The Lead arrangement is one note at a time; a strummed guitar needs chords.
`--rhythm-notes-from tab.gp5` writes `rhythm_RS2.xml` (arrangement *Rhythm*)
from the tab's rhythm guitar track, as FeedBack's own Guitar Pro → Rocksmith
writer reads it: chord shapes with their names (the tab's chord diagrams),
chords and single notes, strum direction (the tab's stroke arrows: up stays
up), muted strums (dead notes → fret-hand mutes), slides, palm mutes… Then:

* the tab's strums are lined up with the attacks of the **guitar stem** like
  `--notes-from` does for the bass (tempo ratio + offset, or note by note when
  the band drifts), and every time in the XML follows that map;
* hand shapes over each run of the same chord, an anchor where the hand moves,
  no sustain tail on strums closer than 0.6 s, repeats of the same chord
  `highDensity`;
* the bars, sections and phrases are the bass XML's (`bass_RS2.xml` in the
  folder), so all arrangements share one grid and the same parts;
* a dead note among played strings ("32003x": DLC Builder "muted string on
  non-muted chord") is left out — a string not struck is an empty string in the
  tab; part shapes (the bass notes on the beat `3200xx`, the top strings on the
  up strums `xxx033` / `xxx032`) take the name of the full shape they belong to
  and stay in its hand shape; a strum a few ms before the first part's bar line
  is put on it (else it sits in COUNT);
* a chord diagram's fingering with a barre over an open string (DLC Builder:
  "barre over open strings") is cleared; every difficulty level of the tab is
  cut to the same span (nothing in COUNT in any level);
* DLC Builder's checks: strums where the guitar stem is silent (the tab
  going on past the recording) or after the song's end are left out; the first
  phrase (COUNT) is kept empty — the next part starts at the bar of the first
  strum — and the closing `noguitar` section / END phrase move after the last
  strum ("The first phrase contains notes", "Note inside a noguitar section",
  "Note after song end");
* the DLC Builder project and the `.feedpak` get the Rhythm arrangement.

```bat
stems2midi.bat "<song>_stems" --rhythm-notes-from song.gp5 [--rhythm-track 2]
stems2midi.bat song.mp3 --gp song.gp5          :: bass + lead + rhythm from ONE tab
```

**Smaller shapes and bare repeats (`--rhythm-shapes`).** Rocksmith listens for
every string of a chord; an up strum sounds mostly the high strings, so a
6-string G on every up strum is half missed. Looked at in DjPavs' *Bitch*
(Meredith Brooks): the main rhythm charts its 1/16 strumming on **three
strings** (302 of 357 strums; F#m `x x x 2 2 2`, E `x x x 1 0 0`), the muted
1/16s as `fretHandMute` chords (280); the acoustic rhythm keeps the open shapes
(D on 4 strings, A on 5, E / F#m on 6). In both only ~18 % of the strums
carry their notes — the first of each hand shape, or one that rings / is
palm-muted; the rest are bare `<chord>`s that Rocksmith draws as the shape's
frame. So:

* `both` (default): `rhythm_RS2.xml` with the tab's shapes **and**
  `rhythm2_RS2.xml`, an alternate Rhythm (priority 1, `represent` 0) where up
  strums and muted strums are on the top 3 strings — pick in the game;
  `up3` / `top3` (every strum on 3 strings) / `full`: one arrangement.
  Measured on six acoustic CDLC (`_Acustico`: Wicked Game and What Happens
  Tomorrow by Shotfirer, Walking on Sunshine by Dell, Bitch by DjPavs, Good
  Luck Babe, This Is Amazing Grace): the main rhythms keep the full open /
  barre shapes on the up strums too (Wicked Game 5.2–5.5 strings on every
  1/8, What Happens Tomorrow 5.9 on the off 1/16s); Dell's *alternate* rhythm
  puts 91 % of its up strums on the top strings; muted strums (fret-hand
  mutes) sit on the off 1/16s (Bitch 73–97 %). Hence both, the game decides;
* the chord keeps its name and its hand shape (the frame shows the full shape);
* a shape the tab leaves unnamed gets the name of the chord its notes make
  (G with the top string on the 2nd fret → Gmaj7; with the bass note first,
  C/G…), else of the named shape it differs from on one string; such a
  variant (a melody on the top string) stays in the chord's hand shape;
* notes only on the first strum of each hand shape (and on ringing /
  palm-muted ones); muted strums are `fretHandMute` chords.

**Rhythm tone (`--rhythm-tone`, ini `rhythm_tone`).** The Rhythm arrangement's
base tone in the DLC Builder project: a tone of DLC Builder's tone collection,
or one of another project — `--rhythm-tone "…\Bitch.rs2dlc:AC"` (DjPavs'
acoustic: Acoustic Emulator pedal → TubePre DI → PA600 cab, studio EQ + plate).

**The tab is remembered.** After a Rhythm taken from a tab (`--rhythm-notes-from`,
`--gp`, `--gp-examples`), later runs on the folder (`--retranscribe`,
`--recheck`, …) take it from the same tab again (`.rhythm_source.json`); a
`--rhythm` draft replaces it only when `--chords` or `--strum` ask for one.
**Bass fifths and chords.txt.** When the folder has a `chords.txt` (written by
`--rhythm`), a transcribed bass note on the chord's fifth, in a chord where the
bass never plays the root, is moved to the root (below it): a stem with almost
no fundamental sounds its 3rd harmonic, the fifth. Slash chords (C/G) are left
alone; `--no-chord-roots` keeps the notes as heard. Notes from a Guitar Pro /
MIDI file are never changed.

**Your song structure.** When the parts found in the audio are wrong (a hard
bass stem), put markers in `song_tracks.gp5` where each part starts — the
same names as in the examples (verse, chorus, riff, bridge…; same name = same
music): `--gp-examples` then places the examples by them (after the parts
stored in the examples file itself, before the ones found in the audio). The
examples are cut by them too: with your markers in song_tracks.gp5, the next
run on the folder (e.g. `--recheck`) writes the examples of *your* parts
(`song_tracks.examples (new).gp5` if you changed the old one). `bass.gp5` and `bass.examples.gp5` take
your markers too, and `bass.tab.txt` is written on the song's bars, each line
with its bar number (as in EOF / Guitar Pro). A run on a result folder keeps
the bass notes it has (only `--retranscribe` transcribes the stem again). A
`… (new).gp5` you changed (or copied in) is never written over: the next one
is `… (new 2).gp5`. In the Rhythm, a strum on another variant of the shape
(the e string on fret 2 then 3) carries its notes, so Rocksmith shows the
change. Lyrics: when the MMS aligner puts fewer than 60 % of the syllables
where the vocals sing, the vocals' attacks are used instead (run on the folder
with `--lyrics lyrics.txt` to line them up again).

**A Bonus Rhythm.** `--gp-examples-bonus OTHER.examples.gp5` (same parts,
another way to play them — e.g. with melody notes on the top string) builds
`song_tracks.full.bonus.gp5` and takes its rhythm guitar as
`rhythm_bonus_RS2.xml`, a **Bonus** arrangement in the DLC Builder project
(with the rhythm tone) and in the FeedBack package, while `--gp-examples`
keeps the main Rhythm. A whole-song tab works too: `--rhythm-bonus-from FILE.gp5
[--rhythm-bonus-track N]`. Later runs on the folder take it again from the same
file.
`song_tracks.examples.gp5` carries the song's parts as they were when it was cut
(in its notes): `--gp-examples` places the examples by them even if a later run
finds the parts differently, and says which examples it couldn't place.
Marks made while playing the Rhythm in FeedBack go to `rhythm.marks.txt`.

`--gp`: one tab for everything it has — the bass track (= `--notes-from`), the
rhythm guitar (named rhythm / acoustic / chords…, else the guitar track whose
strums are ≥ 30 % chords) and the lead (named lead / solo, else another guitar
track); `--track`, `--rhythm-track`, `--lead-track` choose them by number or
name. All tracks share the tab's bars, so one file is the simplest way to keep
the arrangements together. On a result folder the lead needs its own run
(`--lead-notes-from`). In FeedBack's screen: *Rhythm guitar tab (chords)*.

## Rhythm guitar draft (`rhythm.py`, experimental)

A strummed rhythm part as a first Guitar Pro draft, from a result folder that
has the guitar stem:

```bat
rhythm.bat "<song>_stems" --chords cifra.txt --strum auto
rhythm.bat "<song>_stems" --chords "G Cadd9 A C D" --strum "D..U..D..U..D.U."
```

* `--chords`: a chord sheet (only its chord lines are read — chords above the
  lyrics, `|` and dots allowed) or a list of chord names. They give the
  *vocabulary*; when each chord is played is found in the guitar stem (every
  half bar against the chords' notes, Viterbi-smoothed so a change has to
  hold).
* `--strum`: one bar on the 1/16 grid, `D` down, `U` up, `x` muted, `P`
  passagem (a quick muted stroke on the way back up, before the next down),
  `.` nothing (8 characters = 1/8 grid; `B`/`C` for baixo/cima work too) — or
  words: `--strum "baixo cima cima baixo cima cima baixo passagem"`. `auto`
  reads it from the stem: the 1/16 slots where the guitar strums most often,
  down on even slots and up on odd ones (the hand's motion).

With `bass.notes.json` in the folder the chords are looked at every beat and
the bass's notes count too (its root, mostly, when the chord changes): on Circo
de Feras (acoustic) four changes moved ~0.7 s, each onto the bass note that
starts the new chord (C at 1:05.2, G at 1:10.6, A at 1:15.9, C at 1:21.2).

`song_tracks.gp5` (when the folder has `bass.gp5`): the bass, this rhythm
guitar and the lead (`guitar.gp5`, if any) in ONE file, bar for bar with the
part markers — fix the chords against the bass in Guitar Pro, then
`stems2midi.bat "<song>_stems" --rhythm-notes-from song_tracks.gp5` (the
rhythm track is found by its name).

`guitar_rhythm.gp5`: the song's bars as in the XML / EOF (rests where the
guitar stem is silent), each strum a full
chord in a standard open / barre shape with a stroke arrow, the chord name
(and diagram) where it changes. Circo de Feras (acoustic): G, Cadd9, A, C, D
found in the verse / chorus order of the chord sheets; the strumming read as
`D..U..D..U..DU.U`. Next: chord changes from the lyrics (the chord over a
syllable), a Rocksmith Rhythm arrangement.

## All the parts and the lyrics in Guitar Pro (`gptracks.py`)

Whenever a run writes `bass.gp5`, it also writes (when there is more than the
bass):

* `song_tracks.gp5` — bass (with the part markers), rhythm guitar
  (`guitar_rhythm.gp5`), lead (`guitar.gp5`) and **Vocals (lyrics)**: one note
  per syllable of `vocals.lyrics.json`, at the 1/16 nearest to where it is sung,
  at the sung pitch, with the syllable as Guitar Pro lyrics under it — all on the
  XML / EOF bars;
* `song_tracks.examples.gp5` — one example of each part (riff, verse, chorus…,
  a marker at each) with all the tracks and the words sung in those bars:
  write / fix each part once;
* `--gp-examples song_tracks.examples.gp5` (on the result folder): the whole song
  back from the examples — each part's bars wherever it is played (a longer
  occurrence repeats the example; the vocals / lyrics and each bar's tempo stay
  the song's) → `song_tracks.full.gp5`, then taken in like `--gp` (bass,
  rhythm; the lead in its own run).

```bat
stems2midi.bat "<song>_stems" --gp-examples song_tracks.examples.gp5
```

A track named vocals / voz / lyrics is never taken for a guitar. Each sung
line is also a text over the first beat of its bar on the rhythm guitar (or
the bass): TuxGuitar shows a track's lyrics only with that track selected.
After a run that took in a tab (`--gp`, `--gp-examples`,
`--rhythm-notes-from`), song_tracks.gp5 has that tab's rhythm. A
song_tracks(.examples).gp5 you changed is kept: the new one is
"… (new).gp5". A tab written on the song's bars is taken in beat for beat for
the bass and the lead too (no lining up by ear).

## The transcription in Guitar Pro (`gpexport.py`)

Every transcription also writes **`bass.gp5`** — the whole song on the XML's
bars (bar N = bar N in EOF, the lead-in as empty bars), the tempo bar by bar
(whole BPM with the rounding carried over, so it doesn't drift), strings,
frets, slap/pop and hammer-ons/pull-offs, and a marker at each part found in
the audio ("verse 2 (A)") — and **`bass.examples.gp5`**, one example per part
(the bars the review trusts most), each at a marker with the part's name. Fix
them in Guitar Pro and run on the folder with `--notes-from` (whole song) or
`--sections-from` (examples). Positions are rounded to 1/16. Read back, the
notes land within 30 ms (median) of the transcription. `--no-gp` turns it
off. Reading GP3–5 tabs now also keeps their slap/pop (FeedBack's reader
doesn't carry them; `notesimport._gp_slaps`).

## DLC Builder project, album art and lyrics (`dlcproject.py`, `metafetch.py`)

Next to `bass_RS2.xml` the tool writes a **DLC Builder project**,
`Artist_Title.rs2dlc`, and the song audio for it (`song.ogg`, or
`song_lead5s.ogg` with 5 s of silence added when the XML is moved for EOF's
lead-in): open the project in DLC Builder, add the tones, build. It holds:

* **Base tone** from DLC Builder's tone collection (`~/.rs2-dlcbuilder/tones/
  user.db`, then official.db): `--tone bass_base` or as DLC Builder lists it,
  `--tone "Phil Collins - Do you Remember - Queen 2"` (ini `tone = …`;
  `--list-tones [words]` lists them). It becomes the bass (and 5-string
  Rhythm) arrangement's base tone; tones added in DLC Builder stay.
* **Version** 0.1 for a new project (the package version DLC Builder puts in
  the .psarc name). A re-run that changes an arrangement XML raises it
  (0.1 → 0.2 … 0.9 → 1.0, 1.9 → 2.0 — also from a version set in DLC
  Builder; a 0.10 from earlier versions goes to 1.0); one that changes
  nothing keeps it (`.rs2dlc_state.json` keeps the XMLs' checksums).
* **Author** = your charter name (`--charter ALSRC`, or once in
  `stems2midi.ini`: `charter = ALSRC`; without it DLC Builder uses the one in
  its settings) and a **DLC key** made of it + artist + title
  (`ALSRCDelfinsLugarAoSol`).
* artist / title / album / year (sort fields in plain letters, a leading
  "The" moved off, and the charter name at the end of the title sort —
  DLC Builder names the .psarc from them: `Delfins_Lugar-ao-Sol-ALSRC_v1_p.psarc`;
  `chart_tools.py dlcfix` does the same to an XML saved by EOF), `cover.jpg` when
  there is one, and the arrangements in the folder: bass, the 5-string Rhythm
  XML, `vocals_RS2.xml`. Tuning and A440/A220 come from each XML.
* Paths relative to the project, so the folder can be moved. Running again on
  the folder (`--shift`, `--parts`, `--lyrics`…) **updates** the project and
  keeps what you set in DLC Builder (tones, preview, volumes, IDs, other
  arrangements). `--no-dlc-project` (ini `dlc_project = no`) turns it off.
* With `--skip-separation` the input is a stem, not the song: the audio is
  left for you to set in DLC Builder (or taken from an earlier `song.ogg`, or
  rebuilt from `bass` + `backing_no_bass` in the folder).

**`--fetch-meta`** (ini `fetch_meta = yes`, a checkbox on the plugin screen)
looks the song up by artist and title (from "Artist - Title.mp3", or
`--artist/--title`; track numbers, accents and "(Remastered)" don't matter):

* **album art** of the song's **original album** → `cover.jpg` (DLC Builder
  converts it): MusicBrainz first — the earliest official album (else EP, else
  single) with the song, leaving out compilations, live albums, soundtracks
  and remixes — with its Cover Art Archive front cover (that release's, else
  its release group's); else iTunes Search (1000×1000), where among equally
  good matches an album named like a compilation / live / remaster / deluxe
  edition or by "Various Artists" comes last and then the earliest wins;
* **lyrics** from LRCLIB (lrclib.net, open lyrics database) → `lyrics.txt`
  (section headers out, one sung line per line) and `lyrics.lrc` when it has
  line timings. Without `--lyrics` they are lined up with the vocals as if
  given — check them; edit `lyrics.txt` and run on the folder with
  `--lyrics lyrics.txt` to redo;
* a missing album / year from that match (the original album's).

Files already in the folder are kept. No network or no match is just a note.
Genius has no lyrics API and its terms don't allow fetching its pages, so it
isn't used.

## FeedBack package (`feedpak.py`) and file tags (`audiotags.py`)

Next to the XML the tool also writes **`Artist - Title.feedpak`**, FeedBack's
own song package ([feedpak spec](https://github.com/got-feedback/feedpak-spec)):
copy it to FeedBack's songs folder (or set `feedpak_dir` in `stems2midi.ini` /
`--feedpak-dir` and it is copied there) and FeedBack plays it with a **mixer per
stem** — no DLC Builder, no psarc. It holds, on the XML's clock (EOF lead-in
included):

* `arrangements/bass.json` (and `lead.json`) — `bass_RS2.xml` / `lead_RS2.xml`
  read with FeedBack's own `lib/song.py`, so the notes are what FeedBack plays
  from the XML; a 5-string tab (written for Rocksmith as B E A D, +7 / −1200
  cents) goes back to a real **5-string bass** (B E A D G — FeedBack has one),
  the notes moved off the top string back on the G string;
* `stems/` — `full` (the song as recorded, off by default) and the separated
  stems that add up to it without overlapping: the full set (drums, bass, other,
  vocals[, guitar, piano]) when the run kept them all (`--stems all`); else bass,
  the stems kept (the default since 1.9.2: guitar, drums, vocals, piano) and
  *Other* = the backing minus them; with the bass alone, bass + backing.
  **The bass is off by default**, the rest on;
* `song_timeline.json` (beats, sections, tempo per bar), `lyrics.json` (from
  `vocals_RS2.xml`), `cover.jpg`, the charter as author, the separation model.

The encoded stems are kept in `.feedpak_cache/` and reused while the WAVs and the
lead-in don't change. Re-running on the folder rewrites the package.
`--no-feedpak` / `feedpak = no` turns it off. Checked with the spec's validator
and FeedBack's own loader.

**File tags.** When the file name has no "Artist - Title", the artist and title
come from the file's tags (ID3 in MP3s, Vorbis comments in FLAC/OGG, M4A with
mutagen installed) — e.g. `Plutonio_Meu_Deus.mp3` tagged artist *Plutonio*.
Album and year come from the tags when the name has none. A cover embedded in an
MP3 is saved as `cover.jpg` (before any web lookup).

## Mac copies of your CDLC (`macpack.py`)

Rocksmith reads the DLC when it starts: a package replaced while it runs needs
a restart. Scores and progress are kept per arrangement PersistentID: projects
made by this tool now get IDs derived from the DLC key and the XML (the same
song → the same IDs, even if the .rs2dlc is made again), and `macpack` warns
when an arrangement's ID differs from the copy it replaces.

DLC Builder builds the Mac package (`…_m.psarc`); on the Mac the game wants an
App ID you own and copes badly with long / unusual file names. `macpack.bat`
writes a copy with:

* the App ID set (`appid.appid` inside): `--appid`, or `mac_appid` in
  `stems2midi.ini`, default **221680**;
* a short name: artist and title in up to 10 + 10 letters, no spaces, accents
  or signs — `Xutos & Pontapés – Circo de Feras Acústico` →
  `XutosPonta-CirFerAcus_m.psarc` (small words such as *de*, *the* dropped when
  it doesn't fit, each word cut to its share of the 10 letters).

```bat
macpack.bat "<song>_stems"                          :: every *_m.psarc in the folder
macpack.bat song_m.psarc --appid 248750 --out "D:\Mac CDLC"
```

Everything else in the package is copied byte for byte (on Circo de Feras the
copy differs from DLC Builder's in the 4 bytes of the App ID only). `mac_out`
in the ini sets the folder for the copies. Pure Python (the package's table of
contents is decrypted / encrypted here); for your own CDLC — PC packages
(`_p`) are refused, they hold PC data.

## Rocksmith XML (`rsexport.py`)

Every transcription with a bass tab also writes **`bass_RS2.xml`**, a Rocksmith
2014 bass arrangement, next to `bass.mid` — no extra step. It is written with
FeedBack's own writer (`lib/gp2rs.py`, the Guitar Pro import's), found next to
the plugin (`plugins/stems2midi → ../../lib`), via `FEEDBACK_DIR`, or in the
copy the Windows installer ships (`vendor/gp2rs.py`); it runs in any Python —
no numpy, and PyGuitarPro isn't needed for writing.

* Artist / title come from the file name **"Artist - Title.mp3"** (what stem
  separators add — "-bass-E minor-130bpm-442hz v2", "(Bass)" — is left out,
  also in the result folder's name; "05 - Artist - Album - Title.mp3" gives the
  album too; downloads named "Artist_Song-Title.mp3" — `_` between artist and
  title, `-` for spaces — or "Artist_-_Song_Title (Official Video) 128k.mp3" are
  understood too, video words left out); set them
  (and album / year) with `--artist --title --album --year`. They are written
  **without accents** (Canção → Cancao): EOF garbles them ("CanAAo") and
  Rocksmith's font has no accented letters. `--keep-accents` keeps them;
  `chart_tools.py structure` does the same to EOF's XML.
* **DLC Builder names the .psarc** from artist / title (their sort fields). If
  the project went through EOF with accents in its song properties, EOF writes
  them garbled ("Pontapés" → "PontapAs", "Canção" → "CanAAo") and that ends up
  in the package name. Fix them in EOF (*Song > Properties*) or in DLC Builder,
  or run `chart_tools.py dlcfix "PART REAL_BASS_RS2.xml" --from-folder` (artist
  and title from the folder name "Artist - Title", without accents).
* **No hand-position change on a hammer-on / pull-off** (DLC Builder:
  *position shift into pull-off*): for each run of legato notes with an anchor
  change inside it, one anchor at the picked note covers the run (width up to
  6 frets) and the hand position after the run comes back at the next note; a
  run too wide for one hand position loses the hammer-on/pull-off where the
  hand moves. XMLs edited in EOF: `chart_tools.py dlcfix`.
* UI: **Rocksmith XML** button next to *Download bass.mid*; under the roll,
  *Rocksmith XML with other artist / title…* re-exports with other metadata.
* To redo only the XML of an earlier result (other metadata, or a result made
  before this existed), give the result folder instead of a song:

  ```bash
  python plugins/stems2midi/stems2midi.py "song_stems" --artist Delfins --title "Canção de Engate" --year 1996
  ```

  (Windows installer: drag the `<song>_stems` folder onto `stems2midi.bat`.)
  `--no-rs-xml` skips the file.
* **EOF's lead-in.** When EOF makes a project from an MP3 it adds silence at
  the start of `guitar.ogg` (3–10 s), so a chart made from the MP3 plays early.
  `--align-to guitar.ogg` (with a song or a result folder) measures the offset
  from the audio itself (low-band onset cross-correlation, ±20 ms on 5 test
  songs) and moves notes, beats and phrases; `--shift 5.0` does it by hand.
  UI: *Rocksmith XML: … line it up with EOF's audio* → choose `guitar.ogg`.
* **Sections and phrases.** Sections are the song parts (`--parts`, or a
  `riff` every 8 bars); inside them a **phrase every 4 bars** — in Rocksmith
  the phrase is what Riff Repeater loops (and what difficulty levels are built
  on), so a long verse is not one 30-second block. Stretches with the same
  notes get the same phrase name (`verse1`, `verse2`, `verse1`…), like
  hand-made charts. `--phrase-bars 2|8` or `0` (one phrase per section),
  `phrase_bars = …` in `stems2midi.ini`, or *phrases* in the UI's Rocksmith XML
  form; `chart_tools.py structure` does the same on EOF's XML.
* **5-string tabs.** Rocksmith 2014 only has 4-string bass, so a 5-string tab
  is exported the way custom-song authors chart it (DLC Builder otherwise says
  *Invalid strings used*): the 4 lowest strings, B E A D written like the
  5-string CDLC do (Miley Cyrus' *Midnight Sky*): offsets +7 +7 +7 +7 with
  `centOffset` −1200 (an octave down); notes played on the top string move to
  the string below, 5 frets up. The tab (`bass.tab.txt`, FeedBack) stays
  5-string. An XML made earlier: `chart_tools.py fourstring bass_RS2.xml`.
* **5-string part as Rhythm.** When the top string carries many notes (≥ 10
  and ≥ 5 %), `bass5_rhythm_RS2.xml` is written too: a *Rhythm* (guitar path)
  bonus arrangement an octave down (A220, `centOffset` −1200) tuned B E A D G
  (the unused 6th string also on G: offsets −5 −5 −5 −5 −4 −9) with
  `tonebase` bass — as in 5-string CDLC (Tears for Fears' *Raoul and the Kings
  of Spain*) — so a 5-string bass plays it string for string. Add it next to
  the bass in DLC Builder.
  `--rs-5string rhythm` always writes it, `bass` never (ini `rs_5string`);
  for an XML made earlier: `chart_tools.py rhythm5 bass_RS2.xml`.
* All times are written with 3 decimals, as Rocksmith/EOF expect — EOF reads
  the digits after the point as milliseconds (`0.314906` → 314.9 s), which
  made it drop every note of the first version of this export.

What it writes: beat map from the beats tracked on the mix (smoothed, re-phased
to the bass attacks, 4/4 with bar 1 where the bass hits hardest/lowest),
COUNT / `riff` phrase every 8 bars (`noguitar` on rests) / END — COUNT always
without notes (DLC Builder: "first phrase has notes"): the first phrase starts
at the bar that holds the first note (1.7.1: not the nearest bar line, which
could come after it), on the beat before it when that bar is the song's first,
and a first note up to 30 ms before the phrase is moved onto it; if the song
has notes on its very first beat a warning asks for a lead-in — notes with
string/fret, sustain (≥ 0.25 s), hammer-on/pull-off on legato notes on the same
string, `slap="1"` / `pluck="1"`, anchors from the fretting, tuning,
arrangement properties. Note times are moved 15 ms earlier (charters place
notes a median 16 ms before our detected attacks). One difficulty level — DLC
Builder generates the rest.

Checked on 12 charted songs: the notes match the transcription exactly
(FeedBack reads the file back), and the beat map sits within ±50 ms of the
charter's beats on 94–99 % of beats for Delfins, Katy Perry, Korn and RHCP;
where it doesn't, the tempo was misread (Fly Away: 107 vs 80 BPM — use
`--bpm`) or the chart itself is offset (Manic, Phil Collins ≈ 0.1 s). The
workflow: **import the XML in EOF** (File → Import → Rocksmith), fix notes and
beat map, export, then DLC Builder → psarc.

## In FeedBack

Sidebar → **Stems → MIDI**. Drop a file, pick stems and options, and press
**Separate & transcribe**. Jobs run one at a time in a separate process (the
server stays responsive; a crash or out-of-memory can't take it down) and keep
running if you leave the screen. Each result shows:

* a **piano roll** of the MIDI (click to play from that point),
* **▶ Hear MIDI + backing** — a quick synth render of the MIDI over the
  bass-less backing track, the fastest way to judge the transcription by ear,
* players and download links for every stem, `bass.mid`, and a zip of everything,
* with a bass tuning: the tab, slap/pop markers and the **Rocksmith XML** export.

Jobs and outputs live in `<config>/stems2midi/jobs/` (last 30 kept).

## Marking wrong notes while playing (`marks.py`)

Checking a transcription means playing it; this makes noting what's wrong a
key press. While any song plays in FeedBack — 2D highway, 3D highway or
**Tab View** — the plugin adds player keys:

| Key | |
|---|---|
| **X** | the note that just went by is wrong (the note ~0.25 s before the key: reaction time) |
| **N** | a note is missing here |
| **Z** | undo the last mark |
| **L** | the list: loop a bar (▶), set a mark as fine (✓), delete it, add a note; *Export* |
| **T** | switch to Tab View and back (the desktop build hides Tab View from the Visualization list) |
| **D** | switch to the 2D highway and back (hidden from that list too) |
| **O** | dark outline under the 2D highway's white fret numbers on / off (on by default: white on the yellow / red gems is hard to read) |

**Starting over**: *Clear all* in the list (click twice) or *Clear* on the
plugin screen empties a song's marks; the old list is kept in
`marks\archive\`. The marks remember the chart they were made on (its notes
and times): when you play a new `.feedpak` / psarc of the song, a message and
a banner in the list say the chart changed, so you can clear them or keep them.

A short message confirms each mark (bar, string, fret, note name). With
FeedBack's note detection on, the notes you miss are collected too and count as
suspects from 2 plays (the same note missed again and again, while you play
what you hear, is usually the chart's fault). Marks are kept per song file and
arrangement in `%APPDATA%\stems2midi\marks\`, so you can play the song
several times and keep adding; the plugin screen lists every marked song.

**Export** writes `bass.marks.txt` and `bass.marks.json` (`guitar.` for the
Lead) to the song's stems2midi result folder — bar numbers and times as in EOF,
the song (MP3) time in brackets — and the bars to redo:

    stems2midi "Song_stems" --notes-from tab.gp5 --use marks

takes just the marked bars from a Guitar Pro tab (`--use marks`). The folder
is known from the `.feedpak` (stems2midi writes `stems2midi.json` in it: the
folder and the EOF lead-in); for a `.psarc` from DLC Builder, by artist and
title among the folders stems2midi has written (`folders.json`). When none
matches, export shows the list to copy.

Tab View is a separate FeedBack plugin (bundled with the desktop app; Plugins
→ turn it on). The plugin screen says what state it is in (not installed,
turned off — with a *Turn on* button —, failed to load and why, or ready). If it's missing, `ATUALIZAR.bat -TabView` installs it from
github.com/mattromano/feedBack-plugin-tabview. It shows `.feedpak` songs
only — the package stems2midi writes for every song.

## Tests

```bash
pytest plugins/stems2midi/tests -v
```

Logic tests need only numpy; transcription tests need librosa; route tests use
a fake CLI, so nothing downloads model weights.
