@echo off
echo ===================================================
echo Redrob Candidate Ranking Execution
echo ===================================================

echo.
echo Installing dependencies...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install requirements.
    exit /b %ERRORLEVEL%
)

echo.
echo Running the ranking engine...
python rank.py --candidates ./candidates.jsonl --out ./PARTICIPANT_ID.csv
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Ranking engine failed.
    exit /b %ERRORLEVEL%
)

echo.
echo Validating the submission...
python validate_submission.py ./PARTICIPANT_ID.csv
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Validation failed.
    exit /b %ERRORLEVEL%
)

echo.
echo ===================================================
echo SUCCESS: Project executed and validated successfully!
echo Output saved to PARTICIPANT_ID.csv
echo ===================================================
pause
