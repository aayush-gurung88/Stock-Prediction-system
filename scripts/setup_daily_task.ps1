[CmdletBinding()]
param(
    [string]$TaskName = "ArthaVed Daily Update",
    [string]$RunAt = "20:00"
)

$ErrorActionPreference = "Stop"
$projectDir = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $projectDir "update_arthaved.bat"

if (-not (Test-Path -LiteralPath $runner)) {
    throw "Runner not found: $runner"
}

$at = [datetime]::ParseExact($RunAt, "HH:mm", [Globalization.CultureInfo]::InvariantCulture)
$action = New-ScheduledTaskAction -Execute $env:ComSpec -Argument ('/c ""{0}""' -f $runner) -WorkingDirectory $projectDir
$trigger = New-ScheduledTaskTrigger -Daily -At $at
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 12)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description "Updates ArthaVed NEPSE data and forecasts after market close." -Force | Out-Null

Write-Host "Registered '$TaskName' daily at $RunAt."
Write-Host "The task runs when the signed-in user is available and catches up after a missed start."
Write-Host "Confirm Windows is set to Nepal Time (UTC+05:45); Task Scheduler uses the computer's local time."
