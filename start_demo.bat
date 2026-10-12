@echo off
rem ---- SecurePrompt AI demo launcher: real LLM (Google Gemini) + Tier 4 judge ----
rem Paste your Gemini API key between the quotes on the next line (get one at https://aistudio.google.com/apikey)
set "LLM_API_KEY=PASTE_YOUR_GEMINI_KEY_HERE"

set "LLM_PROVIDER=gemini"
set "LLM_MODEL_NAME=gemini-3.5-flash-lite"
rem The Tier 4 judge automatically uses the same provider, key and model.

if "%LLM_API_KEY%"=="PASTE_YOUR_GEMINI_KEY_HERE" (
  echo Open start_demo.bat in Notepad and paste your Gemini API key first.
  pause
  exit /b 1
)

cd /d "%~dp0"
python run_proxy.py
pause
