# One-time setup: start Obsidian Linker vault sync automatically at Windows login.
# Run:  powershell -ExecutionPolicy Bypass -File install_autostart.ps1

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ConfigPath = Join-Path $ProjectDir "config.json"
$Launcher = Join-Path $ProjectDir "run_background.pyw"
$TaskName = "ObsidianLinker-VaultSync"

if (-not (Test-Path $ConfigPath)) {
    Write-Error "config.json not found. Set your vault path in $ConfigPath"
}

$config = Get-Content $ConfigPath -Raw | ConvertFrom-Json
if (-not $config.vault) {
    Write-Error "config.json must include a 'vault' path."
}

if (-not (Test-Path $config.vault)) {
    Write-Warning "Vault path does not exist yet: $($config.vault)"
}

$python = (Get-Command python -ErrorAction Stop).Source
$pythonw = Join-Path (Split-Path $python) "pythonw.exe"
if (-not (Test-Path $pythonw)) {
    Write-Error "pythonw.exe not found next to python at $python"
}

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$Launcher`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Keeps Obsidian Linker embeddings in sync with vault changes." `
    -RunLevel Limited | Out-Null

Start-ScheduledTask -TaskName $TaskName

Write-Host ""
Write-Host "Autostart installed." -ForegroundColor Green
Write-Host "  Task   : $TaskName"
Write-Host "  Vault  : $($config.vault)"
Write-Host "  Logs   : $(Join-Path $config.vault '.obsidian-linker\vault_sync.log')"
Write-Host ""
Write-Host "The sync daemon starts at login and runs in the background."
Write-Host "To remove: powershell -ExecutionPolicy Bypass -File uninstall_autostart.ps1"
