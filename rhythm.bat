@echo off
rem rhythm - rascunho de guitarra ritmo (acordes + strumming) em Guitar Pro a partir de uma pasta de resultados.
rem   rhythm.bat "<musica>_stems" --chords cifra.txt --strum auto
rem   rhythm.bat "<musica>_stems" --chords "G Cadd9 A C D" --strum "D..U..D..U..D.U."
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
rem pasta sem .venv (zip novo extraido noutro sitio): a instalacao indicada no stems2midi.ini ou STEMS2MIDI_PYTHON
if not exist "%PY%" for /f "usebackq tokens=1,* delims==" %%a in (`findstr /b /i /c:"install_dir" "%APPDATA%\stems2midi\stems2midi.ini" 2^>nul`) do for /f "tokens=* delims= " %%c in ("%%b") do if exist "%%c\.venv\Scripts\python.exe" set "PY=%%c\.venv\Scripts\python.exe"
if not exist "%PY%" if defined STEMS2MIDI_PYTHON if exist "%STEMS2MIDI_PYTHON%" set "PY=%STEMS2MIDI_PYTHON%"
if not exist "%PY%" set "PY=python"
rem a linha de comandos tal como foi escrita (caminhos com espacos / barra final)
set S2M_RAW_ARGS=%*
"%PY%" "%HERE%stems2midi\rhythm.py" %*
exit /b %errorlevel%
