@echo off
setlocal enabledelayedexpansion
REM ============================================================================
REM  Standalone ablation-grid launcher  --  RUN THIS WITH STRATA OFF
REM
REM  Uses the full GPU (Strata closed): AdamW, no gradient checkpointing,
REM  batch 8 x grad-accum 2 = effective batch 16 (the paper protocol).
REM  All 8 arms use identical settings, so the padding comparison stays fair.
REM
REM  - Finished arms (result.json exists) are skipped.
REM  - Interrupted arms resume from their last checkpoint automatically.
REM  - Stale checkpoints from a different config are archived, not crashed on.
REM  - A crashed attempt is retried up to 8 times, 30 s apart.
REM ============================================================================
cd /d "C:\Users\mouli\Downloads\AST_UrbanSound8K_Improved"

REM --- sanity check: the fast path needs >= 4 GB free GPU memory ---
set FREE=0
for /f %%M in ('nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2^>nul') do set FREE=%%M
if %FREE% LSS 4000 (
    echo WARNING: only %FREE% MiB of GPU memory is free.
    echo Close Strata and other GPU apps, then run this script again.
    echo Memory-safe alternative ^(if you must run with Strata on^):
    echo   python 04_run_ablation.py --optimizer adafactor --grad-checkpointing --batch-size 4 --grad-accum 4 --skip-existing
    pause
    exit /b 1
)
echo GPU free memory: %FREE% MiB - OK, using the full-GPU fast path.

set ATTEMPT=0
:retry
set /a ATTEMPT+=1
echo.
echo ============================================================
echo  Grid attempt !ATTEMPT!  (finished arms skipped, rest resume)
echo ============================================================
python -u 04_run_ablation.py --optimizer adamw --no-grad-checkpointing --batch-size 8 --grad-accum 2 --skip-existing
if errorlevel 1 (
    if !ATTEMPT! GEQ 8 (
        echo.
        echo Grid failed !ATTEMPT! times - stopping.
        echo If this was an out-of-memory error, use the memory-safe flags above.
        echo Otherwise just run this script again later; it resumes from checkpoints.
        pause
        exit /b 1
    )
    echo.
    echo Attempt !ATTEMPT! failed - retrying in 30 seconds...
    timeout /t 30 /nobreak >nul
    goto retry
)

echo.
echo ============================================================
echo  Grid complete - building paper tables (06)
echo ============================================================
python -u 06_aggregate_results.py --out-root ablation_runs

echo.
echo ============================================================
echo  Measuring latency / VRAM / energy per finished arm (05)
echo ============================================================
for /d %%D in ("ablation_runs\*_seed*") do (
    if exist "%%D\result.json" (
        for /f "tokens=1 delims=_" %%V in ("%%~nD") do (
            echo --- %%D ---
            python -u 05_measure_latency_vram.py --model-dir "%%D\model" --variant %%V --out "%%D\latency_report.json"
        )
    )
)

echo.
echo ============================================================================
echo  DONE. Where to find results:
echo    Paper tables:      ablation_runs\ablation_summary.csv / .json
echo    Per-arm metrics:   ablation_runs\<variant>_seed<seed>\result.json
echo    Hardware numbers:  ablation_runs\<variant>_seed<seed>\latency_report.json
echo ============================================================================
pause
