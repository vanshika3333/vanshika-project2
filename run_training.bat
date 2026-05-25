@echo off
set PYTHON_EXE=C:\Users\utkar\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
"%PYTHON_EXE%" src\download_data.py
"%PYTHON_EXE%" src\train_model.py
"%PYTHON_EXE%" src\train_lifestyle_model.py
pause
