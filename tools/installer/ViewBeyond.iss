#ifndef Payload
  #error Supply a clean installer payload with /DPayload=...
#endif
#ifndef ReleaseDir
  #error Supply /DReleaseDir=...
#endif
#ifndef ReleaseVersion
  #error Supply /DReleaseVersion=...
#endif

[Setup]
AppId=ViewBeyond.Desktop
AppName=ViewBeyond
AppVersion={#ReleaseVersion}
DefaultDirName={localappdata}\Programs\ViewBeyond
DefaultGroupName=ViewBeyond
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\ViewBeyond.exe
CreateUninstallRegKey=not IsPortable
DisableDirPage=no
WizardStyle=modern
SetupIconFile={#Payload}\ViewBeyond.ico
Compression=lzma2/fast
SolidCompression=yes
OutputDir={#ReleaseDir}
OutputBaseFilename=ViewBeyond-Setup-{#ReleaseVersion}-x64

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Excludes: "\data\face\profile-bigscreen\profile.json,\configs\capture.yaml,\BabbleConfig.json"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Payload}\data\face\profile-bigscreen\profile.json"; DestDir: "{app}\data\face\profile-bigscreen"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#Payload}\configs\capture.yaml"; DestDir: "{app}\configs"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#Payload}\BabbleConfig.json"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall

[Icons]
Name: "{group}\ViewBeyond getting started"; Filename: "{app}\Getting Started.txt"; Check: not IsPortable
Name: "{group}\ViewBeyond"; Filename: "{app}\ViewBeyond.exe"; WorkingDir: "{app}"; Check: not IsPortable
Name: "{group}\ViewBeyond model setup"; Filename: "{app}\ViewBeyond.exe"; Parameters: "--model-setup"; WorkingDir: "{app}"; Check: not IsPortable
Name: "{userdesktop}\ViewBeyond"; Filename: "{app}\ViewBeyond.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: not IsPortable

[Run]
Filename: "{app}\ViewBeyond.exe"; Parameters: "--model-setup"; Description: "Open model setup"; Flags: postinstall nowait skipifsilent; Check: NeedsRepair

[Code]
var
  ModelWarning: String;

function IsPortable: Boolean;
begin
  Result := ExpandConstant('{param:PORTABLE|0}') = '1';
end;

function NeedsRepair: Boolean;
begin
  Result := ModelWarning <> '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code, I: Integer;
  Report: String;
  Lines: TArrayOfString;
begin
  if CurStep <> ssPostInstall then Exit;
  Report := ExpandConstant('{tmp}\viewbeyond-models.txt');
  if not Exec(ExpandConstant('{app}\ViewBeyond.exe'), '--model-report "' + Report + '"',
      ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) then begin
    ModelWarning := 'Could not start the model check. Open ViewBeyond model setup from Start.';
  end else if (Code <> 0) or not FileExists(Report) then begin
    if LoadStringsFromFile(Report, Lines) then
      for I := 0 to GetArrayLength(Lines) - 1 do
        ModelWarning := ModelWarning + Lines[I] + #13#10;
    if ModelWarning = '' then ModelWarning := 'The model check could not finish. Open ViewBeyond model setup from Start.';
  end;
  if NeedsRepair then begin
    Log('ViewBeyond models need attention: ' + ModelWarning);
    if not WizardSilent then MsgBox(ModelWarning, mbInformation, MB_OK);
  end else Log('ViewBeyond models are ready.');
end;
