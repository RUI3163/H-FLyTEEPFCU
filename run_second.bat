@echo off
REM Second flight set: E2 and H3, 3 wordings x 2 methods x 10 flights = 120 flights.
REM The only change against run_wave.bat: the search on the last leg starts right after the last turn (--open-fast-m 0).
REM   run_second.bat          E2 and H3, W1-W3
REM   other routes:           set ROUTES=M2 M3R   before running (M3R = the corrected M3 wording)
REM Results are written as batch_comparison_W16_<route>_<W>.json/.md, so the first set is not touched.
REM Safe to stop and restart: finished flights are skipped (--resume). Start the simulator first.
cd /d %~dp0
if not defined N set N=10
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
if not defined ROUTES set ROUTES=E2 H3
for %%W in (W1 W2 W3) do for %%R in (%ROUTES%) do call :route %%R %%W
echo ALL DONE
goto :eof
:route
set TRY=0
:again
python tools\t_batch_compare.py --n %N% --methods yolo,enav --scenario scenario_%1_%2.yaml --tag W16_%1_%2 --resume --extra "--vlm-warmup-s 600 --clip-device cuda --max-time 900 --odom-noise 0 --window open --open-fast-m 0"
set EL=%errorlevel%
if %EL% LSS 3 goto :eof
set /a TRY+=1
if %TRY% geq 4 goto :eof
timeout /t 600 /nobreak >nul
goto again
