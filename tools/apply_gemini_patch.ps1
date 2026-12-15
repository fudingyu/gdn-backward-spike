<#
.SYNOPSIS
  Safely verify, apply, sanity-check, and commit a Gemini .patch from Google Drive ai-sync into local Git.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1
  powershell -ExecutionPolicy Bypass -File tools\apply_gemini_patch.ps1 -PatchPath "G:\我的云端硬盘\ai-sync\gdn-backward\patches\fix.patch" -MergeToMain
#>
param(
    [string]$PatchPath = "",
    [string]$Branch = "",
    [switch]$MergeToMain,
    [switch]$SkipChecks,
    [switch]$KeepPatchInInbox
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PatchInbox = "G:\我的云端硬盘\ai-sync\gdn-backward\patches"

if (-not $PatchPath) {
    $candidates = Get-ChildItem -LiteralPath $PatchInbox -Filter *.patch -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    if (-not $candidates -or $candidates.Count -eq 0) {
        throw "No .patch files found in $PatchInbox"
    }
    $PatchPath = $candidates[0].FullName
    Write-Output "Selected latest patch: $PatchPath"
}

if (-not (Test-Path -LiteralPath $PatchPath)) {
    throw "Patch file not found: $PatchPath"
}

$stem = [System.IO.Path]::GetFileNameWithoutExtension($PatchPath) -replace '[^A-Za-z0-9._-]', '-'
if (-not $Branch) {
    $Branch = "gemini/$stem"
}

$origBranch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
$baseSha = (git -C $RepoRoot rev-parse --short HEAD).Trim()

# 1. Dry-run check before touching branches or files
$useThreeWay = $false
git -C $RepoRoot apply --check $PatchPath 2>$null
if ($LASTEXITCODE -ne 0) {
    git -C $RepoRoot apply --3way --check $PatchPath 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "git apply --check (and --3way --check) failed for $PatchPath. Aborting without changes."
    }
    $useThreeWay = $true
}

# 2. Switch/create target branch
$branchExists = (git -C $RepoRoot branch --list $Branch)
if ($branchExists) {
    git -C $RepoRoot checkout $Branch
} else {
    git -C $RepoRoot checkout -b $Branch
}
if ($LASTEXITCODE -ne 0) { throw "Failed to switch to branch $Branch" }

# 3. Apply patch
if ($useThreeWay) {
    git -C $RepoRoot apply --3way $PatchPath
} else {
    git -C $RepoRoot apply $PatchPath
}
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }

# Collect exact files touched by the patch
$numstat = git -C $RepoRoot -c core.quotepath=false apply --numstat $PatchPath
$touched = @()
foreach ($line in $numstat) {
    $parts = $line -split "`t", 3
    if ($parts.Count -eq 3 -and $parts[2]) {
        $touched += $parts[2].Trim()
    }
}
if ($touched.Count -eq 0) { throw "Patch touched zero files?" }

# 4. Syntax checks on touched .py / .sh files
if (-not $SkipChecks) {
    $pyFiles = $touched | Where-Object { $_ -like "*.py" }
    foreach ($f in $pyFiles) {
        $fp = Join-Path $RepoRoot ($f -replace '/', '\')
        if (Test-Path -LiteralPath $fp) {
            python -m py_compile $fp
            if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $f" }
        }
    }
    $shFiles = $touched | Where-Object { $_ -like "*.sh" }
    foreach ($f in $shFiles) {
        $fp = Join-Path $RepoRoot ($f -replace '/', '\')
        if (Test-Path -LiteralPath $fp) {
            bash -n $fp
            if ($LASTEXITCODE -ne 0) { throw "bash -n failed for $f" }
        }
    }
}

# 5. Stage only patch-touched files and commit
git -C $RepoRoot add -- @touched
if ($LASTEXITCODE -ne 0) { throw "git add failed" }
git -C $RepoRoot commit -m "fix(gemini): apply $stem"
if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
$commitSha = (git -C $RepoRoot rev-parse --short HEAD).Trim()
$mergeSha = ""

# 6. Optionally merge back to main and refresh Drive snapshot
if ($MergeToMain) {
    git -C $RepoRoot checkout main
    if ($LASTEXITCODE -ne 0) { throw "Failed to checkout main" }
    git -C $RepoRoot merge --no-ff $Branch -m "merge: $Branch"
    if ($LASTEXITCODE -ne 0) { throw "git merge --no-ff $Branch failed" }
    $mergeSha = (git -C $RepoRoot rev-parse --short HEAD).Trim()
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "sync_gemini_snapshot.ps1")
} else {
    Write-Output "Committed on branch '$Branch' @ $commitSha (from $origBranch @ $baseSha). If C++/shader files changed, rebuild llama.cpp and run probes/1-epoch regression before merging to main."
}

# 6b. Append audit record to Drive reports/SYNC_HISTORY.md
$ReportsDir = "G:\我的云端硬盘\ai-sync\gdn-backward\reports"
if (-not (Test-Path -LiteralPath $ReportsDir)) { New-Item -ItemType Directory -Path $ReportsDir -Force | Out-Null }
$HistFile = Join-Path $ReportsDir "SYNC_HISTORY.md"
if (-not (Test-Path -LiteralPath $HistFile)) {
    [System.IO.File]::WriteAllText($HistFile, "# gdn-backward-spike Sync & Patch History`n`n", [System.Text.UTF8Encoding]::new($false))
}
$patchName = [System.IO.Path]::GetFileName($PatchPath)
$checkNote = if ($SkipChecks) { "skipped" } else { "syntax_checks=PASS" }
$mergeNote = if ($mergeSha) { " | merged_main=``$mergeSha`` (revert: ``git revert -m 1 $mergeSha``)" } else { " (revert: ``git revert $commitSha``)" }
$entry = "- [$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] **APPLY_PATCH** | patch=``$patchName`` | branch=``$Branch`` | base=``$baseSha`` -> commit=``$commitSha``$mergeNote | checks=$checkNote | files=$($touched -join ', ')`n"
[System.IO.File]::AppendAllText($HistFile, $entry, [System.Text.UTF8Encoding]::new($false))

# 7. Archive processed patch out of inbox
if (-not $KeepPatchInInbox) {
    $appliedDir = Join-Path $PatchInbox "applied"
    if (-not (Test-Path -LiteralPath $appliedDir)) { New-Item -ItemType Directory -Path $appliedDir -Force | Out-Null }
    $dest = Join-Path $appliedDir ([System.IO.Path]::GetFileName($PatchPath))
    Move-Item -LiteralPath $PatchPath -Destination $dest -Force
    Write-Output "Archived patch to: $dest"
}
