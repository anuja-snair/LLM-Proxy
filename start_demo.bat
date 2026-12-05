@echo off
rem ---- SecurePrompt AI demo launcher: real LLM (Google Gemini) + Tier 4 judge ----
rem Your Gemini API key goes in secrets.bat (kept out of git). Create it with one line:
rem   set "LLM_API_KEY=your-key-here"      (get a key at https://aistudio.google.com/apikey)
set "LLM_API_KEY=PASTE_YOUR_GEMINI_KEY_HERE"
if exist "%~dp0secrets.bat" call "%~dp0secrets.bat"

set "LLM_PROVIDER=gemini"
set "LLM_MODEL_NAME=gemini-3.5-flash-lite"
set "JUDGE_TIMEOUT_SECONDS=60"
set "LLM_TIMEOUT_SECONDS=90"
rem The Tier 4 judge automatically uses the same provider, key and model.

if "%LLM_API_KEY%"=="PASTE_YOUR_GEMINI_KEY_HERE" (
  echo Create secrets.bat next to this file with your Gemini API key first (see the comment at the top of start_demo.bat).
  pause
  exit /b 1
)

cd /d "%~dp0"
python run_proxy.py
pause
