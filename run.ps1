# Medical Records RAG System - PowerShell Runner
Write-Host "Activating virtual environment..." -ForegroundColor Green
& .\venv\Scripts\Activate.ps1
Write-Host "Starting Medical Records RAG System..." -ForegroundColor Green
$env:PYTHONIOENCODING="utf-8"
python src\cli.py $args
