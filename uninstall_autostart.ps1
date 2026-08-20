# Remove Windows autostart for Obsidian Linker vault sync.
# Run:  powershell -ExecutionPolicy Bypass -File uninstall_autostart.ps1

$TaskName = "ObsidianLinker-VaultSync"
$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed scheduled task: $TaskName" -ForegroundColor Green
} else {
    Write-Host "No scheduled task named $TaskName was found."
}
