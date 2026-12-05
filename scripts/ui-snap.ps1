# Headless UI check for the Kelvra Voice HUD (no visible window).
# Starts the standalone server on a spare port, opens the HUD in headless Edge,
# runs a JavaScript step (optional), saves a PNG, then stops both.
#
#   powershell -File scripts\ui-snap.ps1 -Out C:\temp\shot.png -Js "document.getElementById('btnNavNotetaker').click()"
param(
  [string]$Out = "$env:TEMP\kv-snap.png",
  [string]$Js = "",
  [int]$Port = 8797,
  [int]$Width = 1440,
  [int]$Height = 900,
  [int]$WaitMs = 1500
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "target\release\kelvra-voice.exe"
if (-not (Test-Path $exe)) { throw "Build first: cargo build --release -p voice-server" }

$env:ECHOSCRIBE_PORT = "$Port"
$env:ECHOSCRIBE_HOST = "127.0.0.1"
$env:KELVRA_NATIVE_MIC = "0"
$server = Start-Process -FilePath $exe -WorkingDirectory $root -WindowStyle Hidden -PassThru
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Microsoft\Edge\Application\msedge.exe" }
$profileDir = Join-Path $env:TEMP "kv-snap-profile"
$browser = $null
try {
  for ($i = 0; $i -lt 40; $i++) {
    try { Invoke-WebRequest "http://127.0.0.1:$Port/api/health" -UseBasicParsing -TimeoutSec 1 | Out-Null; break } catch { Start-Sleep -Milliseconds 250 }
  }
  $browser = Start-Process -FilePath $edge -PassThru -ArgumentList @(
    "--headless=new", "--remote-debugging-port=9224", "--user-data-dir=$profileDir",
    "--window-size=$Width,$Height", "--hide-scrollbars", "http://127.0.0.1:$Port/")
  $page = $null
  for ($i = 0; $i -lt 40 -and -not $page; $i++) {
    Start-Sleep -Milliseconds 250
    try { $page = (Invoke-RestMethod "http://127.0.0.1:9224/json") | Where-Object { $_.type -eq "page" } | Select-Object -First 1 } catch {}
  }
  if (-not $page) { throw "headless Edge did not start" }
  $ws = New-Object System.Net.WebSockets.ClientWebSocket
  $ws.ConnectAsync([Uri]$page.webSocketDebuggerUrl, [Threading.CancellationToken]::None).Wait()
  $script:id = 0
  function Call($method, $params) {
    $script:id++
    $msg = @{ id = $script:id; method = $method; params = $params } | ConvertTo-Json -Depth 6 -Compress
    $b = [Text.Encoding]::UTF8.GetBytes($msg)
    $ws.SendAsync([ArraySegment[byte]]::new($b), "Text", $true, [Threading.CancellationToken]::None).Wait()
    while ($true) {
      $all = New-Object System.IO.MemoryStream
      $buf = New-Object byte[] 1048576
      do {
        $r = $ws.ReceiveAsync([ArraySegment[byte]]::new($buf), [Threading.CancellationToken]::None).Result
        $all.Write($buf, 0, $r.Count)
      } while (-not $r.EndOfMessage)
      $o = [Text.Encoding]::UTF8.GetString($all.ToArray()) | ConvertFrom-Json
      if ($o.id -eq $script:id) { return $o }
    }
  }
  Start-Sleep -Milliseconds 1500
  if ($Js) {
    $res = Call "Runtime.evaluate" @{ expression = $Js; returnByValue = $true; awaitPromise = $true }
    if ($res.result.exceptionDetails) { Write-Output ("js error: " + $res.result.exceptionDetails.text) }
    elseif ($null -ne $res.result.result.value) { Write-Output ("js: " + $res.result.result.value) }
  }
  Start-Sleep -Milliseconds $WaitMs
  $shot = Call "Page.captureScreenshot" @{ format = "png" }
  [IO.File]::WriteAllBytes($Out, [Convert]::FromBase64String($shot.result.data))
  Write-Output "saved $Out"
  $ws.Dispose()
}
finally {
  if ($browser) { Stop-Process -Id $browser.Id -Force -ErrorAction SilentlyContinue }
  Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -match "kv-snap-profile" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  if ($server) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
}
