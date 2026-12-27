<#
.SYNOPSIS
  Validate and push the 41-plan AI Plan Pricing Benchmarks 2026 release to GitHub.

.DESCRIPTION
  Remote origin (https://github.com/buyaiplans/ai-plan-pricing-benchmarks.git) already
  contains an earlier 19-plan commit (f89c33d8ca5695dab1b8626126c5f3651e46f350).
  This script validates the dataset first, checks remote divergence without force-pushing,
  and pushes safely to origin/main.

  If your local main branch was initialized freshly and has unrelated history with the
  existing 19-plan remote commit, re-run with -MergeRemoteHistory to preserve the remote
  commit history while keeping the verified 41-plan files.
#>
param(
    [switch]$MergeRemoteHistory
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "[1/4] Running validate_dataset.py..." -ForegroundColor Cyan
python validate_dataset.py
if ($LASTEXITCODE -ne 0) {
    throw "Dataset validation failed. Aborting push."
}

Write-Host "[2/4] Verifying git working tree..." -ForegroundColor Cyan
$status = git status --porcelain
if ($status) {
    throw "Working tree has uncommitted changes:`n$status"
}

Write-Host "[3/4] Fetching origin/main..." -ForegroundColor Cyan
git fetch origin main
if ($LASTEXITCODE -ne 0) {
    throw "git fetch origin main failed. Check GitHub authentication or network connectivity."
}

# Check whether remote origin/main is already an ancestor of local HEAD
git merge-base --is-ancestor origin/main HEAD 2>$null
if ($LASTEXITCODE -ne 0) {
    $remoteHead = (git rev-parse --short origin/main 2>$null)
    if (-not $MergeRemoteHistory) {
        Write-Host ""
        Write-Host "NOTE: origin/main ($remoteHead) contains remote commit(s) not yet merged into local HEAD." -ForegroundColor Yellow
        Write-Host "To inspect remote commits:   git log --oneline -n 5 origin/main" -ForegroundColor Yellow
        Write-Host "To preserve history & push:  .\push_41_plans_release.ps1 -MergeRemoteHistory" -ForegroundColor Yellow
        Write-Host "(Or run manually: git merge --allow-unrelated-histories -X ours origin/main; git push origin main)" -ForegroundColor Yellow
        exit 2
    }

    Write-Host "Merging origin/main ($remoteHead) history (keeping verified 41-plan files via -X ours)..." -ForegroundColor Yellow
    git merge --allow-unrelated-histories -X ours origin/main -m "Sync origin/main ($remoteHead) into verified 41-plan release"
    if ($LASTEXITCODE -ne 0) {
        throw "Merge failed. Resolve conflicts manually before pushing."
    }

    Write-Host "Re-running validate_dataset.py after merge..." -ForegroundColor Cyan
    python validate_dataset.py
    if ($LASTEXITCODE -ne 0) {
        throw "Post-merge validation failed. Aborting push."
    }
}

$aheadCount = [int](git rev-list --count origin/main..HEAD 2>$null)
if ($aheadCount -eq 0) {
    Write-Host "[4/4] Local main is already 100% up-to-date with origin/main. Nothing to push." -ForegroundColor Green
    exit 0
}

Write-Host "[4/4] Pushing main ($aheadCount commit(s)) to origin..." -ForegroundColor Cyan
git push origin main
if ($LASTEXITCODE -ne 0) {
    throw "git push origin main failed. Verify GitHub credentials (gh auth login or PAT)."
}

Write-Host "SUCCESS: 41-plan dataset pushed to https://github.com/buyaiplans/ai-plan-pricing-benchmarks" -ForegroundColor Green
