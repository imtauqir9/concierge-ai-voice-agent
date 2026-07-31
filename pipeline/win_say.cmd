@echo off
REM Windows stand-in for the macOS `say` command used by TTS_BACKEND=system.
REM providers.py calls this as: win_say.cmd "<text to speak>"
REM chcp 65001 keeps Spanish accents intact for the bilingual stages.
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0win_say.ps1" -Text %1
