@echo off
set PYTHON_EXE=C:\Users\utkar\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
"%PYTHON_EXE%" -m streamlit run app.py --server.port 8501
pause
