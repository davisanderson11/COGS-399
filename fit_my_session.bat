@echo off
rem Fits the newest tape-learning-*.json in Downloads on the cluster and puts the results in Downloads.
cd /d "%~dp0"
python devtools\fit_my_session.py %*
pause
