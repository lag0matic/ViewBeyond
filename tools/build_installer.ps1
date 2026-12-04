param(
    [Parameter(Mandatory)][string] $Version,
    [Parameter(Mandatory)][string] $ExeDirectory,
    [Parameter(Mandatory)][string] $BridgeDirectory,
    [string] $Compiler
)
$ErrorActionPreference = 'Stop'
if ($Version -notmatch '^\d+(\.\d+){1,3}$') { throw 'Use a numeric dotted release version.' }
$project = Split-Path -Parent $PSScriptRoot
if (-not $Compiler) {
    $candidates = @((Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs\Inno Setup 6\ISCC.exe'),
                    (Join-Path "${env:ProgramFiles(x86)}" 'Inno Setup 6\ISCC.exe'))
    $Compiler = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $Compiler) { throw 'Install Inno Setup 6 or pass its ISCC.exe with -Compiler.' }
$stage = Join-Path $project ('outputs\installer-staging\' + [guid]::NewGuid().ToString('N'))
$release = Join-Path $project 'outputs\installers'
Push-Location $project
try {
    python tools/build_share_package.py $stage --stage-only --exe-dir $ExeDirectory --bridge-dir $BridgeDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Clean payload staging failed.' }
    & $Compiler /Qp "/DPayload=$stage" "/DReleaseDir=$release" "/DReleaseVersion=$Version" tools/installer/ViewBeyond.iss
    if ($LASTEXITCODE -ne 0) { throw 'Installer compilation failed.' }
    Get-Item -LiteralPath (Join-Path $release "ViewBeyond-Setup-$Version-x64.exe")
} finally { Pop-Location }
