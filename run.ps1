# Run from the project directory: .\run.ps1  or  .\run.ps1 -Port 8530
param([ValidateRange(1024, 65535)][int]$Port = 8528)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        throw 'Create the virtual environment and install requirements.txt first. See README.md.'
    }
    Write-Output "CityMatch AI http://127.0.0.1:$Port"
    & $python -m streamlit run app.py --server.address=127.0.0.1 "--server.port=$Port"
    if ($LASTEXITCODE) { throw "Streamlit stopped. Check port $Port or use .\run.ps1 -Port 8530." }
}
finally {
    Pop-Location
}
