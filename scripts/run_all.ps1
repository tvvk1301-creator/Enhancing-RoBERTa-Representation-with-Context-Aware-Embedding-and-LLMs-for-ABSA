# Full pipeline for Windows PowerShell (same steps as run_all.sh):
#   preprocess -> LLaMA feature cache -> train/evaluate 4 datasets x 5 seeds -> aggregate.
# Safe to stop and restart: finished runs (metrics.json present) and cached LLaMA features are skipped.
#
# Usage (from the project folder, with the venv active):
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Datasets restaurant14 -Seeds 42
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Datasets mams,twitter15 -ReExtract
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -DeleteCheckpoints   # saves disk (1.4 GB per run)
param(
    [string[]]$Datasets = @("restaurant14", "laptop14", "mams", "twitter15"),
    [string[]]$Seeds = @("42", "43", "44", "45", "46"),
    [string]$Tag = "full",
    [switch]$DeleteCheckpoints,
    [switch]$ReExtract          # recompute the LLaMA feature cache even if it exists (needed after splits change)
)

$ErrorActionPreference = "Stop"

# "powershell -File" passes "a,b" as ONE string, so split on commas ourselves
$Datasets = @($Datasets | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Seeds = @($Seeds | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })

function Run-Python {
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Command failed: python $($args -join ' ')" }
}

Run-Python scripts\make_splits.py --all

foreach ($ds in $Datasets) {
    if ($ReExtract -or -not (Test-Path "cache\$($ds)_llama.pt")) {
        Run-Python scripts\extract_llama.py --dataset $ds
    } else {
        Write-Host "LLaMA features for $ds already cached - skipping"
    }
    foreach ($seed in $Seeds) {
        $dir = "runs\$ds\$Tag\seed$seed"
        if (Test-Path "$dir\metrics.json") {
            Write-Host "$ds seed $seed already finished - skipping"
            continue
        }
        Run-Python train.py --dataset $ds --seed $seed --tag $Tag
        if ($DeleteCheckpoints -and (Test-Path "$dir\best.pt")) {
            Remove-Item "$dir\best.pt"
            Write-Host "deleted $dir\best.pt (metrics, logs and predictions are kept)"
        }
    }
}

Run-Python scripts\aggregate.py --runs runs --tag $Tag
Write-Host "Done. Summary table: results_summary.md"
