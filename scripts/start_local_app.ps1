# Run from any directory. Ctrl+C stops foreground Uvicorn and its companion Vite.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$web = Join-Path $root 'web'
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Set up .venv as described in README.md.' }
if (-not (Test-Path -LiteralPath (Join-Path $web 'node_modules\vite\bin\vite.js'))) {
    throw 'Run npm.cmd --prefix web ci from the repository root first.'
}
$frontend = Start-Process -FilePath 'node.exe' -ArgumentList 'node_modules/vite/bin/vite.js' -WorkingDirectory $web -WindowStyle Hidden -PassThru
try {
    Start-Sleep -Milliseconds 1500
    if ($frontend.HasExited) { throw 'Vite exited. Check port 5173 or run npm.cmd --prefix web run dev for details.' }
    Write-Host 'PuzzlePilot   http://127.0.0.1:5173'
    Write-Host 'API           http://127.0.0.1:8000/api/health'
    Write-Host 'Press Ctrl+C to stop both services.'
    & $python -m uvicorn puzzle_pilot.api.app:app --app-dir (Join-Path $root 'src') --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) { throw "Uvicorn exited with code $LASTEXITCODE." }
}
finally {
    if (-not $frontend.HasExited) { Stop-Process -InputObject $frontend }
}
