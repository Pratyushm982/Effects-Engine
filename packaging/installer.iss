; Windows installer for Effects Engine (Inno Setup 6).
;
; Built by tools\build_windows.ps1 after PyInstaller, which passes the version:
;   ISCC.exe /DAppVersion=1.0.0 packaging\installer.iss
; Input: dist\EffectsEngine\ (the one-folder app). Output: dist\EffectsEngine-<version>-win64-setup.exe
;
; The installer asks whether to install for the current user only (no admin
; prompt, the default) or for everyone on the PC (needs admin).

#ifndef AppVersion
  #error Pass the version: ISCC /DAppVersion=x.y.z packaging\installer.iss
#endif

#define AppName "Effects Engine"
#define AppExe "EffectsEngine.exe"

[Setup]
; Never change AppId: Windows uses it to find the installed app for upgrades and uninstall.
AppId={{6F3C2B8E-4A1D-4E7B-9C55-2D8E1F0A7B34}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Pratyushm982
AppPublisherURL=https://github.com/Pratyushm982/photo-edit
AppSupportURL=https://github.com/Pratyushm982/photo-edit/issues
AppUpdatesURL=https://github.com/Pratyushm982/photo-edit/releases
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SourceDir=..
OutputDir=dist
OutputBaseFilename=EffectsEngine-{#AppVersion}-win64-setup
SetupIconFile=ui\resources\e2.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\EffectsEngine\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The compiled-effects cache is rebuilt on the next start; your presets and themes
; in %APPDATA%\EffectsEngine are kept.
Type: filesandordirs; Name: "{localappdata}\EffectsEngine\numba_cache"
