# PowerShell 7. Optional refresh of the public evidence for the design.
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '../data'
$raw = Join-Path $root 'raw'
New-Item -ItemType Directory -Force -Path $raw | Out-Null
$places = Import-Csv (Join-Path $root 'places.csv')
$jobs = @()
for ($i=0; $i -lt $places.Count; $i+=5) {
    $rows = $places[$i..([Math]::Min($i+4,$places.Count-1))]
    $geo = ($rows | ForEach-Object {
        if ($_.place_id -notmatch '^[0-9]{7}$') { throw 'Invalid place code' }
        '16000US'+$_.place_id
    }) -join ','
    $jobs += [pscustomobject]@{name="acs$i.json"; url="https://api.censusreporter.org/1.0/data/show/acs2024_5yr?table_ids=B25031,B01003,B08301&geo_ids=$geo"}
}
foreach ($place in ($places | Sort-Object station -Unique)) {
    $id=$place.station
    if ($id -notmatch '^USW[0-9]{8}$') { throw 'Invalid station code' }
    $jobs += [pscustomobject]@{name="$id.csv";url="https://www.ncei.noaa.gov/data/normals-monthly/1991-2020/access/$id.csv"}
}
$jobs += [pscustomobject]@{name="states-10m.json";url="https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json"}
$jobs | ForEach-Object -Parallel {
    $ErrorActionPreference = 'Stop'
    $p = Join-Path $using:raw $_.name
    if (!(Test-Path -LiteralPath $p)) {
        try {
            $r=Invoke-WebRequest -Uri $_.url -TimeoutSec 25 -MaximumRetryCount 1
            if ($r.StatusCode -ne 200) { throw "Status $($r.StatusCode)" }
            [IO.File]::WriteAllBytes($p,$r.RawContentStream.ToArray())
        } catch { Write-Warning "$p $($_.Exception.Message)" }
    }
} -ThrottleLimit 4
foreach ($j in $jobs) {
    if (!(Test-Path -LiteralPath (Join-Path $raw $j.name))) { throw "Missing $($j.name). Run again." }
}
Write-Output "Checked $($jobs.Count) files"
