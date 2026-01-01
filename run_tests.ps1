$ErrorActionPreference = "Stop"
Write-Host "Running API Tests..."
& ".\.venv\Scripts\python.exe" test_api.py
