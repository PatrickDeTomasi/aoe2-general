# Installs the AoE2 General inside this folder. No administrator rights, nothing system-wide
# except a desktop shortcut. Safe to run again: it only does what is missing.
param([switch]$Update, [switch]$Quiet, [switch]$Dev)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Progress bars make downloads many times slower.
$Root = Split-Path -Parent $PSScriptRoot
$Repo = 'PatrickDeTomasi/aoe2-general'
$Agent = Join-Path $Root 'aoe2-agent'
$Tools = Join-Path $Root '.tools'
$Uv = Join-Path $Tools 'uv.exe'
$Python = Join-Path $Agent '.venv\Scripts\python.exe'
$UvVersion = '0.9.26'

function Step($text) { Write-Host "`n== $text" -ForegroundColor Yellow }
function Run {
    # Windows PowerShell does not stop on a program's own failure, so check it here.
    $exe = $args[0]
    $rest = @($args | Select-Object -Skip 1)  # @(): a single argument must stay a list, or it is passed letter by letter.
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "This step failed (code $LASTEXITCODE): $(Split-Path -Leaf $exe) $($rest[0..1] -join ' ')" }
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'This needs 64-bit Windows 10 or 11.' }
    if ($Root -like "$env:TEMP*" -and -not $Quiet) {
        throw 'This is running from inside the ZIP file. Right-click the ZIP, choose "Extract All", then run Install.bat in the new folder.'
    }
    $open = Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' or Name='python.exe'" |
        Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Agent, 'OrdinalIgnoreCase') }
    if ($open) { throw 'The General is still open. Close his windows (and the Claude voice call), then try again.' }

    if ($Update) {
        if (Test-Path (Join-Path $Root '.git')) { throw 'This is a git copy: update it with "git pull", then run Install.bat.' }
        Step 'Getting the newest version'
        $work = Join-Path ([IO.Path]::GetTempPath()) "aoe2-general-$([guid]::NewGuid().ToString('N'))"
        New-Item -ItemType Directory $work | Out-Null
        Invoke-WebRequest -UseBasicParsing "https://github.com/$Repo/releases/latest/download/aoe2-general.zip" -OutFile "$work\new.zip"
        Expand-Archive "$work\new.zip" "$work\new"
        # What the army learned here is worth more than the lessons that come with the download.
        $keep = Join-Path $Agent 'apps\agent\knowledge\playbook.md'
        if (Test-Path $keep) { Copy-Item $keep "$work\new\aoe2-general\aoe2-agent\apps\agent\knowledge\playbook.md" -Force }
        Copy-Item "$work\new\aoe2-general\*" $Root -Recurse -Force
        Remove-Item $work -Recurse -Force
        # The new version may install differently, so its own installer finishes the job.
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'setup\install.ps1') @(if ($Quiet) { '-Quiet' })
        exit $LASTEXITCODE
    }

    Write-Host 'Installing the AoE2 General. This takes a few minutes and downloads about 300 MB.'

    Step '1 of 4  Getting the installer tool (uv)'
    if (-not (Test-Path $Uv)) {
        $env:UV_UNMANAGED_INSTALL = $Tools
        Invoke-Expression (Invoke-RestMethod "https://astral.sh/uv/$UvVersion/install.ps1")
        if (-not (Test-Path $Uv)) { throw 'The installer tool could not be downloaded.' }
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python'
    $env:UV_CACHE_DIR = Join-Path $Tools 'cache'  # So that deleting the folder removes everything.

    Step '2 of 4  Getting Python and the parts the army is made of'
    if (-not (Test-Path $Python)) {
        Run $Uv venv --python 3.11 --python-preference only-managed (Join-Path $Agent '.venv')
    }
    $files = @('-r', (Join-Path $PSScriptRoot 'requirements.txt'))
    if ($Dev) { $files += @('-r', (Join-Path $PSScriptRoot 'requirements-dev.txt')) }
    Run $Uv pip install --python $Python --no-deps @files
    $members = 'packages\core', 'packages\data', 'packages\detection', 'packages\evaluation', 'apps\agent'
    if ($Dev) { $members += 'apps\api', 'apps\arena', 'apps\autoresearch', 'apps\detection-server' }
    $editable = $members | ForEach-Object { '-e'; Join-Path $Agent $_ }
    Run $Uv pip install --python $Python --no-deps @editable

    Step '3 of 4  Getting the eyes (the picture recognition)'
    Run $Python (Join-Path $PSScriptRoot 'configure.py')

    Step '4 of 4  Making a desktop shortcut'
    if (-not $Quiet) {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'AoE2 General.lnk'))
        $link.TargetPath = Join-Path $Agent '.venv\Scripts\pythonw.exe'
        $link.Arguments = '"' + (Join-Path $PSScriptRoot 'setup_window.py') + '"'
        $link.WorkingDirectory = $PSScriptRoot
        $link.IconLocation = Join-Path $PSScriptRoot 'general.ico'
        $link.Save()
        Start-Process $link.TargetPath -ArgumentList $link.Arguments -WorkingDirectory $PSScriptRoot
    }
    Write-Host "`nDone. The setup window opens now; next time use 'AoE2 General' on the desktop." -ForegroundColor Green
}
catch {
    Write-Host "`nIt stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'Nothing is broken: you can run it again. If it keeps stopping, copy the text above and ask Claude about it.'
    if (-not $Quiet) { Read-Host 'Press Enter to close' }
    exit 1
}
