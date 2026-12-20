# Run from any directory. Each invocation owns one pair of loopback listeners.
param(
    [ValidateRange(1024, 65535)][int]$WebPort = 5173,
    [ValidateRange(1024, 65535)][int]$ApiPort = 8000
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$web = Join-Path $root 'web'
$python = Join-Path $root '.venv\Scripts\python.exe'
$node = Get-Command node.exe -ErrorAction SilentlyContinue
if (-not $node) { throw 'Install Node.js 22 as described in README.md.' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Set up .venv as described in README.md.' }
if (-not (Test-Path -LiteralPath (Join-Path $web 'node_modules\vite\bin\vite.js'))) {
    throw 'Run npm.cmd --prefix web ci from the repository root first.'
}
if ($WebPort -eq $ApiPort) { throw 'Choose different WebPort and ApiPort values.' }
foreach ($port in @($WebPort, $ApiPort)) {
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
    $listener.ExclusiveAddressUse = $true
    try { $listener.Start() }
    catch { throw "Loopback port $port is unavailable. Choose another port pair." }
    finally { $listener.Stop() }
}

$logDir = Join-Path $root ('logs\local-app-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $logDir | Out-Null
$previousWeb = $env:PUZZLEPILOT_WEB_PORT
$previousApi = $env:PUZZLEPILOT_API_PORT
$env:PUZZLEPILOT_WEB_PORT = "$WebPort"
$env:PUZZLEPILOT_API_PORT = "$ApiPort"
$frontend = $backend = $null
$url = "http://127.0.0.1:$WebPort"
$api = "http://127.0.0.1:$ApiPort"

function Assert-Running {
    if ($backend.HasExited -or $frontend.HasExited) {
        throw "A local service exited. See the startup logs at $logDir."
    }
}

try {
    $backend = Start-Process -FilePath $python -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -ArgumentList '-m', 'uvicorn', 'puzzle_pilot.api.app:app', '--app-dir', 'src', '--host', '127.0.0.1', '--port', "$ApiPort" `
        -RedirectStandardOutput (Join-Path $logDir 'api.stdout.log') -RedirectStandardError (Join-Path $logDir 'api.stderr.log')
    $frontend = Start-Process -FilePath $node.Source -WorkingDirectory $web -WindowStyle Hidden -PassThru `
        -ArgumentList 'node_modules/vite/bin/vite.js', '--configLoader', 'runner' `
        -RedirectStandardOutput (Join-Path $logDir 'web.stdout.log') -RedirectStandardError (Join-Path $logDir 'web.stderr.log')
    $ready = $false
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    while ($deadline.Elapsed.TotalSeconds -lt 30) {
        Assert-Running
        try {
            $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 1
            if ($health.status -eq 'ok') { $ready = $true; break }
        } catch {
            # Both child processes can still be importing dependencies.
        }
        Start-Sleep -Milliseconds 200
    }
    Assert-Running
    if (-not $ready) { throw "The local app did not become ready. See the logs at $logDir." }
    Write-Host "PuzzlePilot   $url/"
    Write-Host "API           $api/api/health"
    Write-Host "Logs          $logDir"
    Write-Host 'Press Ctrl+C to stop both services.'
    while ($true) {
        Start-Sleep -Milliseconds 500
        Assert-Running
    }
}
finally {
    if ($frontend -and -not $frontend.HasExited) {
        Stop-Process -InputObject $frontend -ErrorAction SilentlyContinue
        $frontend.WaitForExit(2000) | Out-Null
    }
    if ($backend -and -not $backend.HasExited) {
        # Uvicorn logs its actual worker PID. On Windows this can differ from
        # the venv redirector PID returned by Start-Process.
        $backendLog = Join-Path $logDir 'api.stderr.log'
        $serverLine = Select-String -LiteralPath $backendLog -Pattern 'Started server process \[(\d+)\]' |
            Select-Object -First 1
        if ($serverLine) {
            $worker = Get-Process -Id ([int]$serverLine.Matches[0].Groups[1].Value) -ErrorAction SilentlyContinue
            if ($worker -and $worker.ProcessName -eq 'python' -and $worker.StartTime -ge $backend.StartTime) {
                Stop-Process -InputObject $worker -ErrorAction SilentlyContinue
            }
        }
        if (-not $backend.WaitForExit(2000)) {
            Stop-Process -InputObject $backend -ErrorAction SilentlyContinue
        }
    }
    $env:PUZZLEPILOT_WEB_PORT = $previousWeb
    $env:PUZZLEPILOT_API_PORT = $previousApi
}
