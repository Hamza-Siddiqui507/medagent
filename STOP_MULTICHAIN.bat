@echo off
cd /d "%~dp0"
for /r "%~dp0multichain" %%F in (multichain-cli.exe) do if exist "%%F" (
  "%%F" medchain -datadir="%~dp0chaindata" stop
  goto :done
)
echo multichain-cli.exe not found in the multichain folder.
:done
pause
