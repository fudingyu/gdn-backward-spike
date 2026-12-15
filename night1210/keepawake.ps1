# Keeps the system awake while a training/eval chain owns its sentinel file.
#
# Why: a sleeping machine silently kills detached training (HANDOFF trap #7: the 11-11 night
# chain died at 01:29 with no error in the log). SetThreadExecutionState is a request held by
# THIS process only - nothing persistent is changed, and it lapses when the process exits.
param([Parameter(Mandatory = $true)][string] $Sentinel)

Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'

# ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x1): no idle sleep, display may sleep
while (Test-Path -LiteralPath $Sentinel) {
    [Win32.Power]::SetThreadExecutionState([uint32] 2147483649) | Out-Null
    Start-Sleep -Seconds 30
}
