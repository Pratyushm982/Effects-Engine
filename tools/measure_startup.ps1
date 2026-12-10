# Time from launching the frozen app to its main window being shown.
#
#   powershell -ExecutionPolicy Bypass -File tools\measure_startup.ps1 [-Runs 3] [-EmptyJitCache]
#
# -EmptyJitCache points the JIT cache at a new temporary folder (a first launch).
param([int]$Runs = 3, [switch]$EmptyJitCache)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'dist\EffectsEngine\EffectsEngine.exe'
if (-not (Test-Path $exe)) { throw "Build first: tools\build_windows.ps1" }

foreach ($i in 1..$Runs) {
    if ($EmptyJitCache) {
        $env:EFFECTS_ENGINE_JIT_CACHE = Join-Path $env:TEMP ("e2_jit_" + [guid]::NewGuid())
    }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process $exe -PassThru
    while ($sw.Elapsed.TotalSeconds -lt 60) {
        $p.Refresh()
        if ($p.MainWindowHandle -ne 0 -and $p.MainWindowTitle) { break }
        Start-Sleep -Milliseconds 50
    }
    $sec = $sw.Elapsed.TotalSeconds
    Write-Host ("run {0}: window after {1:N2} s ('{2}')" -f $i, $sec, $p.MainWindowTitle)
    Start-Sleep -Seconds 2
    [void]$p.CloseMainWindow()
    if (-not $p.WaitForExit(15000)) { $p.Kill() }
    if ($EmptyJitCache) {
        Remove-Item $env:EFFECTS_ENGINE_JIT_CACHE -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item Env:EFFECTS_ENGINE_JIT_CACHE
    }
}
