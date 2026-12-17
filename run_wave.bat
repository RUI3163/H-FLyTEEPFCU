@echo off
REM First flight set: all 540 flights = 9 routes x 3 wordings (W1, W2, W3) x 2 methods x 10 flights.
REM   run_wave.bat            all 540 flights
REM   run_wave.bat W2         one wording only (180 flights)
REM   only some routes:       set ROUTES=E2 H3   before running
REM Settings, identical for both methods: open search window, 900 s limit, no injected odometry noise.
REM Results are written to this folder as batch_comparison_W15_<route>_<W>.json/.md.
REM Safe to stop and restart: finished flights are skipped (--resume). Start the simulator first.
cd /d %~dp0
if not defined N set N=10
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
set WAVES=W1 W2 W3
if not "%1"=="" set WAVES=%1
if not defined ROUTES set ROUTES=E1 E2 E3 M1 M2 M3 H1 H2 H3
for %%W in (%WAVES%) do for %%R in (%ROUTES%) do call :route %%R %%W
echo ALL DONE
goto :eof
:route
set TRY=0
:again
python tools\t_batch_compare.py --n %N% --methods yolo,enav --scenario scenario_%1_%2.yaml --tag W15_%1_%2 --resume --extra "--vlm-warmup-s 600 --clip-device cuda --max-time 900 --odom-noise 0 --window open"
set EL=%errorlevel%
if %EL% LSS 3 goto :eof
set /a TRY+=1
if %TRY% geq 4 goto :eof
timeout /t 600 /nobreak >nul
goto again
