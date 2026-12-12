# Build the Windows release of Effects Engine (one-folder PyInstaller app, zip, installer).
#
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1 -NoZip -NoInstaller
#
# Output: dist\EffectsEngine\EffectsEngine.exe, dist\EffectsEngine-<version>-win64.zip and
# dist\EffectsEngine-<version>-win64-setup.exe.
# Needs the dev requirements (pyinstaller) in .venv, and Inno Setup 6 for the installer
# (winget install JRSoftware.InnoSetup); without it the installer step is skipped with a warning.
param([switch]$NoZip, [switch]$NoInstaller)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "No .venv: create it and install requirements-dev.txt first." }

function Invoke-Step([string]$what, [scriptblock]$cmd) {
    Write-Host "== $what"
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

$version = (& $py packaging\build_helpers.py version).Trim()
Write-Host "Effects Engine $version"
$t0 = Get-Date

Invoke-Step 'version info' { & $py packaging\build_helpers.py version-info }
Invoke-Step 'PyInstaller' {
    & $py -m PyInstaller --noconfirm --clean --log-level WARN `
        --distpath dist --workpath build packaging\EffectsEngine.spec
}
$app = Join-Path $root 'dist\EffectsEngine'
Invoke-Step 'licences and docs' { & $py packaging\build_helpers.py finish $app }

$size = (Get-ChildItem $app -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("app folder: {0:N1} MB" -f $size)

if (-not $NoZip) {
    $zip = Join-Path $root "dist\EffectsEngine-$version-win64.zip"
    Invoke-Step 'zip' { & $py packaging\build_helpers.py zip $app $zip }
}
if (-not $NoInstaller) {
    $iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
              "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($iscc) {
        Invoke-Step 'installer' { & $iscc /Q "/DAppVersion=$version" packaging\installer.iss }
        $setup = Join-Path $root "dist\EffectsEngine-$version-win64-setup.exe"
        Write-Host ("installer: {0} {1:N1} MB" -f $setup, ((Get-Item $setup).Length / 1MB))
    } else {
        Write-Warning 'Inno Setup 6 not found: no installer built (winget install JRSoftware.InnoSetup).'
    }
}
Write-Host ("done in {0:N0} s: {1}\EffectsEngine.exe" -f ((Get-Date) - $t0).TotalSeconds, $app)
