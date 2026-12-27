# PowerShell 7. Run from the repository root. Cache successful and unavailable ACS results.
$ErrorActionPreference='Stop'
$root='data/raw/community'
New-Item -ItemType Directory -Force $root | Out-Null
if (!(Test-Path "$root/fec.xlsx")) {
    Invoke-WebRequest -Uri 'https://www.fec.gov/documents/5645/2024presgeresults.xlsx' -OutFile "$root/fec.xlsx"
}
function Get-CityMatchACS($url, $path) {
    for ($i=0; $i -lt 3; $i++) {
        Start-Sleep -Seconds 2
        $res=Invoke-WebRequest -SkipHttpErrorCheck -Uri $url -TimeoutSec 45
        if ($res.StatusCode -eq 429) {
            $delay= [int]($res.Headers['Retry-After'] | Select-Object -First 1)
            Start-Sleep -Seconds ([Math]::Max(60,$delay+3))
            continue
        }
        if ($res.StatusCode -eq 400 -and $res.Content -match 'None of the releases') {return $false}
        if ($res.StatusCode -ne 200) {throw "Census Reporter HTTP $($res.StatusCode)"}
        [IO.File]::WriteAllBytes((Join-Path $PWD $path),$res.RawContentStream.ToArray())
        return $true
    }
    throw "Please retry after the Census Reporter rate limit resets."
}
$cities=Import-Csv data/cities.csv
$api='https://api.censusreporter.org/1.0/data/show'
for ($i=0;$i -lt $cities.Count;$i+=10) {
    $path="$root/acs$i.json"
    if (Test-Path $path) {continue}
    $ids=($cities[$i..([Math]::Min($i+9,$cities.Count-1))] | ForEach-Object {'16000US'+$_.place_id}) -join ','
    if (!(Get-CityMatchACS "$api/acs2024_5yr?table_ids=B03002,B04006,B05002&geo_ids=$ids" $path)) {
        throw "Missing demographic batch $i"
    }
}
