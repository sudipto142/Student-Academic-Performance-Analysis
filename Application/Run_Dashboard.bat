@echo off
cd /d "%~dp0.."
python -m streamlit run Application/app.py
pause