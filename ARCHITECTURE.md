# stems2midi — architecture

How the tool is put together: the processes it runs in, the pipeline from a
song file to the charts, the files that connect the steps, and the loop back
from playing a chart in FeedBack to fixing it. What each option does and how
well it works is in [`stems2midi/README.md`](stems2midi/README.md); this file
is about the structure.

## 1. The big picture

stems2midi turns a recording into charts you can play and edit:

```mermaid
flowchart LR
    MP3["Song<br/>MP3 / FLAC / WAV"] --> S2M["stems2midi<br/>(separate, transcribe, chart)"]
    GP["Guitar Pro tab<br/>(optional: whole song<br/>or one example per part)"] --> S2M
    LYR["Lyrics text<br/>(optional / web)"] --> S2M
    S2M --> FOLDER[("Result folder<br/>Song_stems")]
    FOLDER --> EOF["EOF<br/>(edit the chart)"]
    FOLDER --> DLCB["DLC Builder<br/>(.psarc for Rocksmith)"]
    FOLDER --> GPRO["Guitar Pro / TuxGuitar<br/>(fix the tab)"]
    FOLDER --> FB["FeedBack<br/>(.feedpak: play along)"]
    GPRO -- "--notes-from / --sections-from" --> S2M
    FB -- "marks: wrong notes<br/>(--use marks)" --> FOLDER
```

Everything ends up in one **result folder** per song. Every later step —
re-exporting the XML with a different lead-in, re-transcribing with a tab,
building the DLC Builder project or the `.feedpak` — works from that folder
alone, so the expensive part (separation) runs once.

## 2. Where the code runs

The same code runs three ways:

| Entry point | Who starts it | Python |
|---|---|---|
| `stems2midi.bat` / `lyrics.bat` / `chart_tools.bat` | the user (drag a song on it) | the installer's venv (`.venv`, PyTorch + CUDA) |
| FeedBack plugin screen *Stems → MIDI* | FeedBack's web UI → `routes.py` | **worker**: the same venv (`STEMS2MIDI_PYTHON`), as a subprocess |
| `python -m pytest stems2midi/tests` | developer | any Python with the test deps |

```mermaid
flowchart TB
    subgraph FeedBack["FeedBack (desktop app / server)"]
        UI["screen.html + screen.js<br/>plugin screen · player keys (marks)"]
        R["routes.py<br/>FastAPI router /api/plugins/stems2midi<br/>JobManager (one job at a time)"]
        UI <-- "HTTP JSON" --> R
        LIB["FeedBack lib/<br/>gp2rs.py · gp2rs_gpx.py · song.py · sloppak.py"]
    end
    subgraph Worker["Worker process (ML venv)"]
        CLI["stems2midi.py --json-progress<br/>run_pipeline()"]
        ML["torch · demucs / audio-separator<br/>librosa · Beat This! · MMS (torchaudio)"]
        CLI --> ML
    end
    R -- "subprocess + JSON progress lines" --> CLI
    CLI -. "imports when present,<br/>else stems2midi/vendor/" .-> LIB
    R -. "stdlib-only modules loaded by path:<br/>s2m_config · marks · fretting · rsexport · chart_tools" .-> R
```

Design rules that come from this split:

* **The FeedBack server never imports the ML stack.** Separation and
  transcription run in a subprocess with its own interpreter (set on the
  plugin screen or by the installer through `STEMS2MIDI_PYTHON`). A crash or
  out-of-memory kills the job, not FeedBack. `requirements-ml.txt` is
  deliberately not called `requirements.txt`, so FeedBack's plugin loader
  doesn't pull 2 GB of PyTorch into its own Python.
* **What the server does itself is standard library (plus FeedBack's own
  libs)**: re-exporting the XML, `chart_tools`, marks, settings. `routes.py`
  loads those modules by file path under private names
  (`plugin_stems2midi_*`) so they never clash with other plugins.
* **FeedBack's Rocksmith / Guitar Pro code is reused, not copied by hand**:
  `rsexport.load_gp2rs()` imports `gp2rs.py` from FeedBack's `lib/` when the
  tool runs inside FeedBack, else from `stems2midi/vendor/` (a copy kept in
  the repository for the standalone install).
* **Progress** is one JSON object per line on stdout (`--json-progress`):
  `{"event": "progress", "pct", "stage", "msg"}` … `{"event": "done", …}` —
  the JobManager forwards it to the page, which polls `/jobs`.

## 3. Modules

| Layer | Module | Role |
|---|---|---|
| **Entry / orchestration** | `stems2midi.py` | CLI (`build_parser`, `main`), `Options` → `run_pipeline()` → `Result`; audio I/O, separation, tempo/beats, pYIN transcription, MIDI writing, glue to every module below |
| | `routes.py` | FeedBack plugin backend: job queue, uploads, downloads, environment check / install, XML re-export, marks API |
| | `screen.html`, `screen.js` | plugin screen (jobs, piano roll with review bands, players) and the in-player marking keys |
| | `s2m_config.py` | `stems2midi.ini` defaults (`%APPDATA%\stems2midi`), merged before the command line |
| **Getting notes** | `notesimport.py` | MusicXML / MIDI / Guitar Pro reading and **lining up** a file's notes with the stem (tempo ratio, offset, local warp) |
| | `gpsections.py` | **one example per part** from Guitar Pro, slid over the song beat by beat and placed where it fits (dynamic programming) |
| | `slapdetect.py` | experimental: which parts are slapped |
| **Chart building** | `fretting.py` | string / fret for every note (hand-position DP), tunings (auto, auto5), slap/pop marks, ASCII tab |
| | `structure.py` | song parts from the audio (recurrence + spectral clustering), named verse / chorus / … |
| | `rsexport.py` | Rocksmith 2014 arrangement XML: beat map, sections / phrases (COUNT empty), 5-string Rhythm, names |
| | `gpexport.py` | `bass.gp5` / `guitar.gp5` and the `*.examples.gp5` (one example per part) on the XML's bars |
| | `chart_tools.py` | edit finished XMLs (slap in bulk, structure, DLC Builder fixes); also the parts writer used by `rsexport` |
| **Checking** | `review.py` | bar-by-bar check against the stem (small logistic model `review_model.json`) |
| | `drumcheck.py` | bass notes vs the kick (median offset) and notes away from drums and grid |
| | `suggest.py` | second-pass hints: options worth a re-run (`--sustained`, `--only`, `--bpm`, model…) |
| | `benchmark.py` | score against finished hand charts (precision / recall / F1, beats, fretting) |
| **Song extras** | `lyrics.py` | lyrics → syllables → aligned with the vocals (MMS forced alignment or a simple aligner) → UltraStar + Rocksmith vocals XML |
| | `audiotags.py` | artist / title / album / year / cover from the file's tags (ID3, Vorbis…) |
| | `metafetch.py` | original album art (MusicBrainz / Cover Art Archive, iTunes) and lyrics (LRCLIB) |
| **Packaging** | `dlcproject.py` | DLC Builder project `.rs2dlc` (keeps what you edited in DLC Builder) |
| | `feedpak.py` | FeedBack song package `.feedpak` (arrangements, stems, timeline, lyrics, cover) |
| **Feedback loop** | `marks.py` | notes marked wrong while playing in FeedBack: storage, finding the result folder, export, `--use marks` |
| **Install** | `installer/` | `INSTALAR.bat` / `ATUALIZAR.bat` → `install.ps1` (Python, PyTorch CUDA/CPU, optional RoFormer, Beat This!, Tab View; copies the plugin) |

Sibling modules are imported lazily through `_sibling(name)` (works however
the script was started: CLI, plugin subprocess, tests) so a missing optional
dependency only disables the step that needs it.

## 4. The pipeline (`run_pipeline`)

```mermaid
flowchart TD
    A["Input song"] --> M["Metadata<br/>file name · tags · (web)"]
    M --> SEP{"Separation"}
    SEP -- "htdemucs_6s / _ft / htdemucs" --> STEMS["stems: bass, guitar, drums,<br/>vocals, piano, other<br/>+ backing_no_bass"]
    SEP -- "roformer (audio-separator)" --> STEMS
    SEP -- "--skip-separation" --> STEMS
    STEMS --> BEATS["Beats & downbeats on the mix<br/>Beat This! · else librosa · or --bpm"]
    BEATS --> TR{"Notes, per stem"}
    TR -- "built-in: bass, --lead guitar" --> PYIN["pYIN pitch + onsets<br/>floor lift · weak re-plucks ·<br/>double attacks · monophonic"]
    TR -- "--notes-from" --> NI["notesimport: line up a file"]
    TR -- "--sections-from" --> GS["gpsections: place examples<br/>+ built-in elsewhere"]
    PYIN & NI & GS --> POST["--only filter · quantize · bass.mid"]
    POST --> TAB["fretting: tuning (auto/5-string),<br/>strings & frets, slap/pop"]
    TAB --> PARTS["song parts (given / structure.py)"]
    PARTS --> CHK["review.py · drumcheck · suggest"]
    CHK --> NJ[("bass.notes.json<br/>guitar.notes.json")]
    NJ --> XML["rsexport → bass_RS2.xml<br/>(+ bass5_rhythm, lead_RS2.xml)"]
    NJ --> GPX["gpexport → bass.gp5,<br/>bass.examples.gp5"]
    STEMS --> LY["lyrics.py → vocals.ultrastar.txt,<br/>vocals_RS2.xml"]
    XML & LY --> PROJ["dlcproject → .rs2dlc + song_lead5s.ogg"]
    XML & LY --> PAK["feedpak → Artist - Title.feedpak"]
    PAK --> REG["marks.register_folder<br/>(folders.json)"]
```

Notes on the stages:

1. **Metadata** — `name_meta()` reads "Artist - Title" (and the video /
   separator junk download names carry) and the file's own tags; `--fetch-meta`
   adds album art, year and lyrics from the web.
2. **Separation** — Demucs in-process (`separate`) or BS-RoFormer through
   `audio-separator` (`separate_roformer`). Every stem is kept in memory for
   the steps below; the ones asked for are written (`bass.wav`, `guitar.wav`,
   `backing_no_bass.wav`…).
3. **Beats** — on the full mix (the sum of the stems), once per song. They
   are stored in `notes.json` and reused by every later re-run so bars never
   move between runs.
4. **Notes** — the built-in transcriber is monophonic pYIN at 11 kHz,
   segmented by an onset detector, followed by clean-ups that each fix a
   measured failure (pYIN's floor clamp, held notes cut in pieces, noise
   before an attack read as a note). Notes from a file or from Guitar Pro
   examples replace the built-in notes where they apply and keep their
   strings / frets / techniques.
5. **Tab** — `fretting.assign_frets` models the fretting hand (anchor + 4
   frets) and picks the cheapest path; tunings can be chosen from the
   notes (`--tuning auto` / `auto5`).
6. **Checks** — never change notes; they write `bass.review.txt` and
   warnings (bars likely wrong, parts to use as examples, bass vs drums,
   options worth a re-run).
7. **Outputs** — everything downstream is generated from `notes.json`
   (below), so it can be regenerated without the audio.

Errors in optional steps (review, GP export, lyrics, project, package…) are
caught and reported as warnings: a run never fails over an extra file.

## 5. The result folder — files that connect the steps

| File | Written by | Read by | What |
|---|---|---|---|
| `bass.notes.json` / `guitar.notes.json` | pipeline | rsexport, gpexport, review, re-runs, FeedBack piano roll | **the hub**: notes (t, d, midi, string, fret, tech), beats, downbeats, tuning, anchors, parts, review, options used, metadata |
| `bass.wav`, `guitar.wav`, `drums.wav`, `vocals.wav`, `backing_no_bass.wav` | separation | re-runs (`--sustained`, `--notes-from`…), lyrics, feedpak | stems |
| `bass_RS2.xml`, `lead_RS2.xml`, `bass5_rhythm_RS2.xml`, `vocals_RS2.xml` | rsexport, lyrics | EOF, DLC Builder, feedpak | Rocksmith 2014 arrangements (times include the EOF lead-in) |
| `bass.gp5`, `bass.examples.gp5` (`guitar.*`) | gpexport | you, then `--notes-from` / `--sections-from` | tab for Guitar Pro; `.gp_written.json` stamps keep your edited copies |
| `bass.review.txt`, `bass.tab.txt`, `bass.mid` | pipeline | you | review, ASCII tab, MIDI |
| `vocals.lyrics.json`, `vocals.ultrastar.txt` | lyrics | lyrics re-runs, UltraStar Creator, EOF | timed syllables |
| `song_lead5s.ogg` | pipeline | DLC Builder, feedpak | the song with the EOF lead-in silence |
| `<Artist>_<Title>.rs2dlc`, `.rs2dlc_state.json` | dlcproject | DLC Builder | project; the state file keeps names you edited there |
| `Artist - Title.feedpak` (+ `.feedpak_cache/`) | feedpak | FeedBack | song package; carries `stems2midi.json` (this folder, the lead-in) |
| `bass.marks.txt` / `.json` | marks export | you, `--use marks` | notes marked wrong while playing |
| `stems2midi.json` | pipeline | plugin, re-runs | the run's result summary (files, warnings, suggestions, re-run command) |

### Two clocks

* **Song time** — seconds in the input file / stems; what `notes.json` uses.
* **XML (EOF) time** — song time + the EOF lead-in (`lead_silence` /
  `--shift`, usually 5 s) − 15 ms (`ADVANCE_S`: charters place notes a
  little before the detected attack). XMLs, `.feedpak`, FeedBack's player and
  the marks use this one.

Bars are numbered **as in EOF** (lead-in bars included) everywhere a bar
number is shown or taken: review, GP files, `--use 12-30`, marks.

## 6. Running again on a result folder

`stems2midi "<Song>_stems" [options]` never separates again:

* **Without options that change notes** — rewrite the XML (new lead-in with
  `--shift` / `--align-to`, `--parts`, `--slap`), the GP files, the DLC
  Builder project and the `.feedpak`.
* **With `--retranscribe` / `--notes-from` / `--sections-from` / `--sustained` / `--bpm`** —
  transcribe `bass.wav` again with the earlier run's beats, parts, slap
  sections and metadata (`--skip-separation` on the stem).
* **With `--lead-notes-from` / `--lead-sections-from`** — the same for
  `guitar.wav` (Lead arrangement), on the bass's beats and parts.

Files you edited (GP files, DLC Builder names) are detected and kept; the
new version is written next to them.

## 7. The loop back from playing (marks)

```mermaid
sequenceDiagram
    participant P as Player (FeedBack)
    participant JS as screen.js (marking keys)
    participant R as routes.py
    participant M as marks.py
    participant F as Result folder
    P->>JS: song:loaded (file, arrangement, tuning)
    JS->>R: GET /marks
    Note over P,JS: X wrong · N missing · Z undo · L list<br/>note:miss from note detection
    JS->>JS: note just played (t − 0.25 s), bar from the beat map
    JS->>R: PUT /marks (debounced)
    R->>M: save (%APPDATA%/stems2midi/marks/)
    JS->>R: POST /marks/export
    R->>M: find_folder (.feedpak's stems2midi.json, else folders.json by artist/title)
    M->>F: bass.marks.txt / bass.marks.json
    F-->>F: stems2midi folder --notes-from tab.gp5 --use marks
```

The marking keys are registered with FeedBack's `registerShortcut` in the
player scope, so they work in every view (2D, 3D, Tab View). The chart's
notes and bar numbers come from `window.highway` (`getNotes`, `getChords`,
`getBeats`), loops and seeking from `window.feedBack.setLoop / seek`.

## 8. Extending

* **A new option** — add it to `Options`, `build_parser()` and (for the
  plugin) `routes.parse_options` / `build_command` and `screen.*`; for a
  default in `stems2midi.ini`, the key map in `s2m_config.py`. Store what a
  re-run must remember in `notes.json`.
* **A new step** — a sibling module with a pure function over arrays /
  `notes.json`, called from `run_pipeline` inside `try/except` that turns
  failures into a warning; tests with synthetic audio (sine plucks, clicks)
  in `tests/`.
* **A new output** — generate it from `notes.json` + the folder (so folder
  re-runs can rebuild it), and add it to the folder-mode branch of `main()`.
* **Measure before tuning** — thresholds in the transcription and checks
  were set on real songs (benchmark charts, the user's songs); `benchmark.py`
  scores a change against finished charts.

## 9. Tests

`python -m pytest stems2midi/tests` (≈240 tests, ~30 s). They build their
own audio (synthetic plucks, kicks, tones), Guitar Pro files and XMLs, fake
the network (`metafetch`) and the worker (a fake CLI for the job manager),
and use FastAPI's `TestClient` for the routes; tests that need optional
packages (PyGuitarPro, mido, httpx, FeedBack's lib) skip when they're
missing.
