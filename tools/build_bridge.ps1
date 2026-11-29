$ErrorActionPreference = 'Stop'
$bridgeRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $bridgeRoot
dotnet build bridge/ViewBeyond.Bridge.csproj -c Release --ignore-failed-sources --nologo
if ($LASTEXITCODE -ne 0) { throw 'The VRChat bridge build failed.' }
