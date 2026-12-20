<#
.SYNOPSIS
    Gently trims idle working-set pages on Windows to free physical RAM for SlenderEngine / Slender without closing or freezing apps.
.DESCRIPTION
    Before launching a large resident RAM complement on Windows (especially on 32 GB - 64 GB machines),
    background browsers, Electron apps, and IDE helpers often retain gigabytes of cold pages in their
    active working sets. Windows does not count active working-set pages as available RAM until trimmed.

    This script calls psapi.dll!EmptyWorkingSet on eligible same-user processes using only standard
    non-admin permissions (PROCESS_QUERY_INFORMATION | PROCESS_SET_QUOTA). Trimmed pages move smoothly
    to the Windows standby list (counted immediately as available RAM) and soft-fault back on demand
    when you switch to those apps. No process is suspended, frozen, killed, or closed, and no
    Administrator elevation is required.

    Critical Windows system/display/audio processes, the current shell, and running SlenderEngine /
    Slender processes are always skipped.

.PARAMETER CapBrowsersMiB
    Optional per-process working-set cap in MiB for browser processes (chrome, msedge, firefox, brave,
    opera, vivaldi, arc, chromium, etc.). Default is 0 (off: trim once without setting a cap).
    By default this applies a soft cap (QUOTA_LIMITS_HARDWS_MAX_DISABLE) so browsers remain responsive.

.PARAMETER HardBrowserCap
    When specified together with -CapBrowsersMiB > 0, enforces a hard maximum working-set limit
    (QUOTA_LIMITS_HARDWS_MAX_ENABLE) on browser processes instead of a soft limit.

.PARAMETER MinWorkingSetMiB
    Skip processes whose current working set is below this threshold in MiB. Default is 32 MiB.

.PARAMETER Quiet
    Suppress detailed per-step output and print only the final one-line summary.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\tools\windows\prep_ram.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\tools\windows\prep_ram.ps1 -CapBrowsersMiB 512
#>

[CmdletBinding()]
param (
    [ValidateRange(0, 65536)]
    [int]$CapBrowsersMiB = 0,

    [switch]$HardBrowserCap,

    [ValidateRange(0, 4096)]
    [int]$MinWorkingSetMiB = 32,

    [switch]$Quiet
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "SilentlyContinue"

if (-not ("SlenderRamPrep.NativeMethods" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

namespace SlenderRamPrep {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    public struct MEMORYSTATUSEX {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    public static class NativeMethods {
        public const uint PROCESS_QUERY_INFORMATION = 0x0400;
        public const uint PROCESS_SET_QUOTA         = 0x0100;
        public const uint PROCESS_TRIM_ACCESS       = PROCESS_QUERY_INFORMATION | PROCESS_SET_QUOTA;

        public const uint QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x00000002;
        public const uint QUOTA_LIMITS_HARDWS_MAX_ENABLE  = 0x00000004;
        public const uint QUOTA_LIMITS_HARDWS_MAX_DISABLE = 0x00000008;

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern IntPtr OpenProcess(uint dwDesiredAccess, bool bInheritHandle, int dwProcessId);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool CloseHandle(IntPtr hObject);

        [DllImport("psapi.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool EmptyWorkingSet(IntPtr hProcess);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool SetProcessWorkingSetSizeEx(
            IntPtr hProcess,
            UIntPtr dwMinimumWorkingSetSize,
            UIntPtr dwMaximumWorkingSetSize,
            uint Flags);

        [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

        public static bool TryGetMemoryStatus(out MEMORYSTATUSEX status) {
            status = new MEMORYSTATUSEX();
            status.dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
            return GlobalMemoryStatusEx(ref status);
        }
    }
}
"@
}

function Get-MemorySnapshot {
    $mem = New-Object SlenderRamPrep.MEMORYSTATUSEX
    if ([SlenderRamPrep.NativeMethods]::TryGetMemoryStatus([ref]$mem)) {
        return $mem
    }
    return $null
}

$GiB = 1073741824.0
$MiB = 1048576L
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

$beforeMem = Get-MemorySnapshot
if ($null -eq $beforeMem) {
    Write-Host "[ERROR] GlobalMemoryStatusEx failed; unable to query physical RAM." -ForegroundColor Red
    exit 1
}

$currentPid = $PID
$currentProc = [System.Diagnostics.Process]::GetCurrentProcess()
$currentSessionId = $currentProc.SessionId
$currentProc.Dispose()

# Case-insensitive skip set: current shell, SlenderEngine / Slender, and critical Windows/display/audio processes.
$skipNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($name in @(
    # Inference engine binaries
    "slender", "slender-server", "slender_server", "slenderengine", "slender-engine",
    "llama-server", "llama-cli",
    # Shells / terminals
    "powershell", "pwsh", "cmd", "WindowsTerminal", "conhost", "OpenConsole",
    # Critical Windows / desktop / display / audio / security processes
    "System", "Idle", "Registry", "smss", "csrss", "wininit", "services", "lsass",
    "winlogon", "fontdrvhost", "dwm", "explorer", "sihost", "ShellExperienceHost",
    "StartMenuExperienceHost", "Taskmgr", "audiodg", "Memory Compression",
    "NVDisplay.Container", "nvcontainer", "RadeonSoftware",
    "MsMpEng", "NisSrv", "SecurityHealthService", "vmmem", "vmmemWSL"
)) {
    [void]$skipNames.Add($name)
}

# Browser process names eligible for optional -CapBrowsersMiB working-set capping.
$browserNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($b in @(
    "chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc",
    "waterfox", "librewolf", "zen", "chromium"
)) {
    [void]$browserNames.Add($b)
}

if (-not $Quiet) {
    $capDesc = if ($CapBrowsersMiB -gt 0) {
        $capKind = if ($HardBrowserCap) { "hard" } else { "soft" }
        "browser cap: $CapBrowsersMiB MiB ($capKind)"
    } else {
        "browser cap: off"
    }
    Write-Host ("=== SlenderEngine Windows RAM Prep (zero-admin, non-freezing; {0}) ===" -f $capDesc) -ForegroundColor Cyan
    Write-Host ("Before : {0:N2} GiB available / {1:N2} GiB total physical RAM" -f `
        ($beforeMem.ullAvailPhys / $GiB), ($beforeMem.ullTotalPhys / $GiB))
}

$minWsBytes = [int64]$MinWorkingSetMiB * $MiB
$trimmedCount = 0
$cappedCount = 0
$skippedCount = 0

$procs = [System.Diagnostics.Process]::GetProcesses()
foreach ($proc in $procs) {
    try {
        $pidVal = $proc.Id
        if ($pidVal -le 4 -or $pidVal -eq $currentPid) {
            $skippedCount++
            continue
        }
        if ($proc.SessionId -ne $currentSessionId) {
            $skippedCount++
            continue
        }
        $pname = $proc.ProcessName
        if ([string]::IsNullOrEmpty($pname) -or $skipNames.Contains($pname)) {
            $skippedCount++
            continue
        }
        # Skip any process whose name starts with slender or slenderengine (e.g. versioned binaries)
        if ($pname.StartsWith("slender", [System.StringComparison]::OrdinalIgnoreCase) -or
            $pname.StartsWith("slenderengine", [System.StringComparison]::OrdinalIgnoreCase)) {
            $skippedCount++
            continue
        }

        $isBrowser = $browserNames.Contains($pname)
        $wsBytes = $proc.WorkingSet64
        if ($wsBytes -lt $minWsBytes -and -not ($CapBrowsersMiB -gt 0 -and $isBrowser)) {
            $skippedCount++
            continue
        }

        $hProc = [SlenderRamPrep.NativeMethods]::OpenProcess(
            [SlenderRamPrep.NativeMethods]::PROCESS_TRIM_ACCESS,
            $false,
            $pidVal
        )
        if ($hProc -eq [IntPtr]::Zero) {
            # Protected / elevated / other-user process: silently skip (zero-admin design).
            $skippedCount++
            continue
        }

        try {
            if ([SlenderRamPrep.NativeMethods]::EmptyWorkingSet($hProc)) {
                $trimmedCount++
            }

            if ($CapBrowsersMiB -gt 0 -and $isBrowser) {
                $maxCapBytes = [uint64]$CapBrowsersMiB * [uint64]$MiB
                $minCapMiB = [Math]::Min(16, [Math]::Max(4, [int]([Math]::Floor($CapBrowsersMiB / 8.0))))
                $minCapBytes = [uint64]$minCapMiB * [uint64]$MiB
                if ($minCapBytes -ge $maxCapBytes) {
                    $minCapBytes = [uint64][Math]::Max(4096, [int64]($maxCapBytes / 2))
                }
                $wsFlags = [SlenderRamPrep.NativeMethods]::QUOTA_LIMITS_HARDWS_MIN_DISABLE -bor $(
                    if ($HardBrowserCap) {
                        [SlenderRamPrep.NativeMethods]::QUOTA_LIMITS_HARDWS_MAX_ENABLE
                    } else {
                        [SlenderRamPrep.NativeMethods]::QUOTA_LIMITS_HARDWS_MAX_DISABLE
                    }
                )
                $minPtr = New-Object System.UIntPtr($minCapBytes)
                $maxPtr = New-Object System.UIntPtr($maxCapBytes)
                if ([SlenderRamPrep.NativeMethods]::SetProcessWorkingSetSizeEx($hProc, $minPtr, $maxPtr, $wsFlags)) {
                    $cappedCount++
                }
            }
        }
        finally {
            [void][SlenderRamPrep.NativeMethods]::CloseHandle($hProc)
        }
    }
    catch {
        # Process exited mid-enumeration or denied access; ignore cleanly.
        $skippedCount++
    }
    finally {
        $proc.Dispose()
    }
}

# Brief settle so Windows Memory Manager reflects trimmed standby pages in GlobalMemoryStatusEx.
Start-Sleep -Milliseconds 150
$afterMem = Get-MemorySnapshot
$stopwatch.Stop()

if ($null -eq $afterMem) {
    $afterMem = $beforeMem
}

$beforeGiB = $beforeMem.ullAvailPhys / $GiB
$afterGiB  = $afterMem.ullAvailPhys / $GiB
$totalGiB  = $afterMem.ullTotalPhys / $GiB
$deltaGiB  = $afterGiB - $beforeGiB
$elapsedMs = $stopwatch.ElapsedMilliseconds

$sign = if ($deltaGiB -ge 0) { "+" } else { "" }
$capSummary = if ($CapBrowsersMiB -gt 0) { ", $cappedCount browser process(es) capped at $CapBrowsersMiB MiB" } else { "" }

if (-not $Quiet) {
    Write-Host ("After  : {0:N2} GiB available / {1:N2} GiB total physical RAM ({2}{3:N2} GiB)" -f `
        $afterGiB, $totalGiB, $sign, $deltaGiB) -ForegroundColor Green
    Write-Host ("Summary: trimmed {0} process(es) (skipped {1}{2}) in {3} ms" -f `
        $trimmedCount, $skippedCount, $capSummary, $elapsedMs)
} else {
    Write-Host ("RAM prep: {0:N2} -> {1:N2} GiB available ({2}{3:N2} GiB of {4:N2} GiB); trimmed {5} proc(s){6} in {7} ms" -f `
        $beforeGiB, $afterGiB, $sign, $deltaGiB, $totalGiB, $trimmedCount, $capSummary, $elapsedMs)
}
