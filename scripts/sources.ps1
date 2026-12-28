# Обновление проверенных числовых полей. Из корня citymatch.
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($module in @('scripts.build_snapshot', 'scripts.build_bna')) {
        & .\.venv\Scripts\python.exe -m $module
        if ($LASTEXITCODE) { throw "Failed to build $module" }
    }
}
finally {
    Pop-Location
}
