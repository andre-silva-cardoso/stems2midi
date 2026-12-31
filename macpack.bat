@echo off
rem macpack - copia Mac do seu CDLC: App ID (mac_appid, por omissao 221680) e nome curto.
rem   macpack.bat "<musica>_stems"          todos os *_m.psarc da pasta
rem   macpack.bat musica_m.psarc --appid 248750 --out "D:\Mac CDLC"
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
rem pasta sem .venv (zip novo extraido noutro sitio): a instalacao indicada no stems2midi.ini ou STEMS2MIDI_PYTHON
if not exist "%PY%" for /f "usebackq tokens=1,* delims==" %%a in (`findstr /b /i /c:"install_dir" "%APPDATA%\stems2midi\stems2midi.ini" 2^>nul`) do for /f "tokens=* delims= " %%c in ("%%b") do if exist "%%c\.venv\Scripts\python.exe" set "PY=%%c\.venv\Scripts\python.exe"
if not exist "%PY%" if defined STEMS2MIDI_PYTHON if exist "%STEMS2MIDI_PYTHON%" set "PY=%STEMS2MIDI_PYTHON%"
if not exist "%PY%" set "PY=python"
rem a linha de comandos tal como foi escrita (caminhos com espacos / barra final)
set S2M_RAW_ARGS=%*
"%PY%" "%HERE%stems2midi\macpack.py" %*
exit /b %errorlevel%
