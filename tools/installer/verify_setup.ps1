param(
    [Parameter(Mandatory)][string] $Installer,
    [Parameter(Mandatory)][string] $TestDirectory
)
# Exercise the release installer in an unused directory on a workstation with a supported driver.
$ErrorActionPreference = 'Stop'
$setup = (Resolve-Path -LiteralPath $Installer).Path
if (Test-Path -LiteralPath $TestDirectory) { throw 'Choose a new test directory.' }
$testRoot = (New-Item -ItemType Directory -Path $TestDirectory).FullName
$app = Join-Path $testRoot 'installed'
$exe = Join-Path $app 'ViewBeyond.exe'

function Invoke-Checked([string] $File, [string] $Arguments, [int] $Expected) {
    $proc = Start-Process -FilePath $File -ArgumentList $Arguments -WindowStyle Hidden -Wait -PassThru
    if ($proc.ExitCode -ne $Expected) { throw "$File exited with $($proc.ExitCode), expected $Expected" }
}
function Install-TestCopy([string] $Pass) {
    $log = Join-Path $testRoot "$Pass.log"
    Invoke-Checked $setup "/CURRENTUSER /PORTABLE=1 /NOICONS /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR=`"$app`" /LOG=`"$log`"" 0
    if (-not (Select-String -LiteralPath $log -SimpleMatch 'ViewBeyond models are ready.')) {
        throw "Model check failed during $Pass. See $log"
    }
}

Install-TestCopy 'install'
$mouth = Join-Path $app 'data/face/profile-bigscreen'
$profile = Join-Path $mouth 'profile.json'
$settings = Get-Content -Raw -LiteralPath $profile | ConvertFrom-Json
$settings.filter.beta = 2.75
[IO.File]::WriteAllText($profile, ($settings | ConvertTo-Json -Depth 12))
$profileHash = (Get-FileHash -LiteralPath $profile).Hash
$stock = Join-Path $mouth 'faceModel.onnx'
$brow = Join-Path $app 'outputs/brow-lower-specific-20261110/candidate.json'
$browHash = (Get-FileHash -LiteralPath $brow).Hash
Rename-Item -LiteralPath $stock -NewName 'fixture-stock.bak'
Rename-Item -LiteralPath $brow -NewName 'fixture-brow.bak'
$report = Join-Path $testRoot 'missing.txt'
$absent = Join-Path $testRoot 'missing-driver'
Invoke-Checked $exe "--driver `"$absent`" --model-report `"$report`"" 2
$warning = Get-Content -Raw -LiteralPath $report
foreach ($part in @('BeyondHID.exe','Stock mouth model','candidate.json')) {
    if (-not $warning.Contains($part)) { throw "Missing warning for $part" }
}
Install-TestCopy 'repair'
if ((Get-FileHash -LiteralPath $profile).Hash -ne $profileHash) { throw 'Repair overwrote user calibration.' }
if ((Get-FileHash -LiteralPath $brow).Hash -ne $browHash) { throw 'Eye model repair failed.' }
$check = Join-Path $testRoot 'models.log'
Invoke-Checked $exe "--check --log `"$check`"" 0
Get-Content -LiteralPath $check
'Fresh install, missing-model report, model repair and profile preservation passed.'
