param(
    [Parameter(Mandatory, ParameterSetName='Package')]
    [string] $Destination,
    [Parameter(Mandatory, ParameterSetName='Build')]
    [switch] $BuildOnly,
    [Parameter(ParameterSetName='Package')]
    [switch] $LocalWorkspace,
    [string] $BridgeDirectory
)

$ErrorActionPreference = 'Stop'
if ($Destination) {
    $destinationPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
}
$project = Split-Path -Parent $PSScriptRoot
$build = Join-Path $project 'outputs/windows-exe-build'
if ($LocalWorkspace -and (Test-Path -LiteralPath $destinationPath)) {
    throw "Choose a new executable directory. This one already exists at $destinationPath"
}
if ($BridgeDirectory) {
    $bridge = (Resolve-Path -LiteralPath $BridgeDirectory).Path
    foreach ($name in @('ViewBeyond.Bridge.exe','ViewBeyond.Bridge.dll','coreclr.dll','hostfxr.dll')) {
        if (-not (Test-Path -LiteralPath (Join-Path $bridge $name) -PathType Leaf)) {
            throw "Missing $name in the supplied self-contained bridge."
        }
    }
}

Push-Location $project
try {
    python -c "from serial.tools import list_ports; import cv2_enumerate_cameras, pefile, onnx, onnxruntime"
    if ($LASTEXITCODE -ne 0) { throw 'Install requirements-app.txt in the build environment before packaging.' }
    $exclude = @('IPython', 'matplotlib', 'scipy', 'pandas', 'transformers', 'torchaudio', 'torchvision', 'tensorboard')
    $options = foreach ($module in $exclude) { '--exclude-module'; $module }
    python -m PyInstaller --noconfirm --onedir --name ViewBeyond --contents-directory . --windowed `
        --icon "$project/ViewBeyond.ico" --paths . --hidden-import serial.tools.list_ports_windows --hidden-import onnx --collect-binaries onnxruntime --additional-hooks-dir "$project/tools/pyinstaller" `
        --distpath "$build/dist" --workpath "$build/build" --specpath $build @options tools/viewbeyond_exe.py
    if ($LASTEXITCODE -ne 0) { throw 'ViewBeyond executable build failed.' }
    if (-not $BridgeDirectory) {
        $bridge = Join-Path $build 'bridge-win-x64'
        dotnet publish bridge/ViewBeyond.Bridge.csproj -c Release -r win-x64 --self-contained true -p:DebugType=None -p:NuGetAudit=false --ignore-failed-sources --nologo -o $bridge
        if ($LASTEXITCODE -ne 0) { throw 'ViewBeyond bridge publish failed.' }
        $assetIndex = Get-Content bridge/obj/project.assets.json -Raw | ConvertFrom-Json
        $frameworks = (Get-Content "$bridge/ViewBeyond.Bridge.runtimeconfig.json" -Raw | ConvertFrom-Json).runtimeOptions.includedFrameworks
        foreach ($framework in $frameworks) {
            $package = "$($framework.name.ToLowerInvariant()).runtime.win-x64/$($framework.version)"
            $packagePath = $assetIndex.packageFolders.PSObject.Properties.Name |
                ForEach-Object { Join-Path $_ $package } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
            if (-not $packagePath) { throw "Could not locate notices for $package." }
            foreach ($notice in @('LICENSE.TXT', 'THIRD-PARTY-NOTICES.TXT')) {
                Copy-Item -LiteralPath (Join-Path $packagePath $notice) -Destination "$bridge/$($framework.name)-$notice"
            }
        }
    }
    if ($BuildOnly) { return }
    if ($LocalWorkspace) {
        Copy-Item -LiteralPath "$build/dist/ViewBeyond" -Destination $destinationPath -Recurse
        $sources = New-Item -ItemType Directory -Path (Join-Path $destinationPath 'viewbeyond')
        # The model provenance checks hash these files next to the frozen modules.
        foreach ($source in @('model.py', 'intent.py', 'intent_centered.py', 'closure.py', 'closure_features.py')) {
            Copy-Item -LiteralPath (Join-Path $project "viewbeyond/$source") -Destination $sources.FullName
        }
        $bridgeParent = New-Item -ItemType Directory -Path (Join-Path $destinationPath 'bridge')
        Copy-Item -LiteralPath $bridge -Destination (Join-Path $bridgeParent.FullName 'windows-x64') -Recurse
    } else {
        python tools/build_share_package.py $destinationPath --exe-dir "$build/dist/ViewBeyond" --bridge-dir $bridge
        if ($LASTEXITCODE -ne 0) { throw 'ViewBeyond package build failed.' }
    }
}
finally {
    Pop-Location
}
