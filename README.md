# stems2midi

Song → separated stems (Demucs) → **bass transcription** (MIDI, tab, Rocksmith 2014
arrangement XML for EOF / DLC Builder), plus a bar-by-bar review against the bass
stem, lyrics lined up with the vocals (UltraStar / Rocksmith vocals), notes taken from
another transcriber or a **Guitar Pro tab lined up with the recording**, and helper
tools for finished charts. Runs on its own (Windows installer) or as a plugin of
FeedBack.

## Install (Windows 10/11)

1. Download this repository (**Code → Download ZIP**) and extract it.
2. Double-click **`INSTALAR.bat`** (Python 3.12, PyTorch with CUDA when there is an
   NVIDIA GPU, Demucs, librosa…; a few GB, once).
3. Use **`stems2midi.bat`** (drag a song onto it), `lyrics.bat`, `chart_tools.bat`.

Update an existing install from this repository (keeps PyTorch and the models; seconds):

```bat
ATUALIZAR.bat -Url "https://github.com/andre-silva-cardoso/stems2midi"
```

The link is remembered: next time just double-click `ATUALIZAR.bat`.

Instructions in Portuguese: [`LEIA-ME.txt`](LEIA-ME.txt). Everything else
(options, how the transcription works, measurements): [`stems2midi/README.md`](stems2midi/README.md).
How it is built (processes, pipeline, files, the loop back from FeedBack): [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Layout

| Path | What |
|---|---|
| `ARCHITECTURE.md` | how the tool is put together |
| `INSTALAR.bat`, `ATUALIZAR.bat`, `install.ps1` | Windows installer / updater |
| `stems2midi.bat`, `lyrics.bat`, `chart_tools.bat` | command-line tools |
| `stems2midi/` | the tool and FeedBack plugin (`plugin.json`, `routes.py`, `screen.*`) |
| `stems2midi/vendor/` | FeedBack's Rocksmith XML writer and Guitar Pro readers (`gp2rs*.py`), for use outside FeedBack |
| `stems2midi/tests/` | `python -m pytest stems2midi/tests` |

## Command line

```bash
python stems2midi/stems2midi.py "Artist - Title.mp3"                       # stems, bass MIDI/tab, bass_RS2.xml, review
python stems2midi/stems2midi.py "Artist - Title.mp3" --notes-from tab.gp5  # notes from a Guitar Pro tab, lined up
python stems2midi/stems2midi.py "Artist - Title_stems" --sustained         # re-run on a result folder (no new separation)
python stems2midi/stems2midi.py --help
```
