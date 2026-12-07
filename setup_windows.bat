@echo off
REM One-time setup for StockSynth AI (run from the project root in a VS Code terminal)
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
cd frontend
call npm install
cd ..
echo.
echo Setup complete. Next: run_backend.bat (terminal 1) and run_frontend.bat (terminal 2)
