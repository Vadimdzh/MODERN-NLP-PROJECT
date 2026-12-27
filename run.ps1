# Local-only Streamlit launcher. Usage: ./run.ps1
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        throw 'Create the virtual environment and install requirements.txt first. See README.md.'
    }
    Write-Output 'CityMatch AI: http://127.0.0.1:8502'
    & $python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502
    if ($LASTEXITCODE) { throw 'Streamlit exited. Check whether port 8502 is already in use.' }
}
finally {
    Pop-Location
}
