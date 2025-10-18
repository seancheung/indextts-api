@echo off
setlocal enabledelayedexpansion

cd /D "%~dp0"

set HF_HOME=%~dp0huggingface
set HF_ENDPOINT=https://hf-mirror.com

@REM load env
if exist env.txt (
    for /f "delims=" %%i in (env.txt) do set %%i
)

call install.cmd

@REM copy examples
if not exist "examples" (
    xcopy "%git_dir%\examples" "examples" /E /I /Q
)

@REM run
call uv run "%git_dir%\webui.py" || ( echo. && echo failed to start app && goto :error )

:end
exit /b 0

:error
pause