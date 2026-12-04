@echo off
rem Tachiemaker をダブルクリックで起動します。
rem - .venv の python を直接使います（activate は不要。PowerShell の実行ポリシーにも関係しません）
rem - 空いているポートを 7860 から自動で選び、ブラウザを自動で開きます
rem - 使い方: start.bat              （プロジェクト名を聞きます。projects\<名前> を開くか作ります）
rem           start.bat フォルダ      （そのフォルダのプロジェクトを開くか作ります）
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
if not exist "%PY%" (
  echo .venv が見つかりません。先に次の 2 行を実行してください:
  echo   python -m venv .venv
  echo   .venv\Scripts\python -m pip install -e ".[ui]"
  pause
  exit /b 1
)

set "FOLDER=%~1"
if "%FOLDER%"=="" (
  set /p "NAME=プロジェクト名（英数字。空なら my-chara）: "
)
if "%FOLDER%"=="" (
  if "%NAME%"=="" set "NAME=my-chara"
)
if "%FOLDER%"=="" set "FOLDER=projects\%NAME%"
for %%I in ("%FOLDER%") do set "PNAME=%%~nxI"

if exist "%FOLDER%\project.yaml" (
  "%PY%" -m tachiemaker.ui "%FOLDER%" --open
) else (
  "%PY%" -m tachiemaker.ui "%FOLDER%" --create "%PNAME%" --open
)
if errorlevel 1 pause
endlocal
