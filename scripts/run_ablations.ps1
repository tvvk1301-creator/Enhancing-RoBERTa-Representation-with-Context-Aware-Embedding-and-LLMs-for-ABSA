# Ablation runs for the manuscript's ablation table (Windows PowerShell).
# Every variant uses the same splits, seeds, optimiser and epochs as the full model.
# Safe to stop and restart: runs with an existing metrics.json are skipped.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_ablations.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_ablations.ps1 -Datasets restaurant14 -Seeds 42,43,44 -Variants no_llama,roberta_only
#   add -DeleteCheckpoints to remove each best.pt after its run (saves 1.4 GB per run)
#
# One run takes about 25 minutes on an RTX 6000 Ada: 7 variants x 4 datasets x 5 seeds = 140 runs (about 60 h).
param(
    [string[]]$Datasets = @("restaurant14", "laptop14", "mams", "twitter15"),
    [string[]]$Seeds = @("42", "43", "44", "45", "46"),
    [string[]]$Variants = @("no_llama", "no_local", "no_cross", "no_gate", "no_focal", "roberta_only", "simple_fusion"),
    [switch]$DeleteCheckpoints
)

$ErrorActionPreference = "Stop"

# "powershell -File" passes "a,b" as ONE string, so split on commas ourselves
$Datasets = @($Datasets | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Seeds = @($Seeds | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Variants = @($Variants | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })

# tag -> train.py --set overrides
$overrides = @{
    "no_llama"      = @("model.use_llama=false")
    "no_local"      = @("model.use_local=false")
    "no_cross"      = @("model.use_cross=false")
    "no_gate"       = @("model.use_gate=false")
    "no_focal"      = @("train.loss=ce")
    "roberta_only"  = @("model.variant=roberta_only", "model.use_llama=false")
    "simple_fusion" = @("model.variant=simple_fusion")
}

foreach ($ds in $Datasets) {
    foreach ($tag in $Variants) {
        if (-not $overrides.ContainsKey($tag)) { throw "Unknown variant '$tag'. Known: $($overrides.Keys -join ', ')" }
        foreach ($seed in $Seeds) {
            $dir = "runs\$ds\$tag\seed$seed"
            if (Test-Path "$dir\metrics.json") { Write-Host "$ds $tag seed $seed already finished - skipping"; continue }
            & python train.py --dataset $ds --seed $seed --tag $tag --set @($overrides[$tag])
            if ($LASTEXITCODE -ne 0) { throw "train.py failed for $ds $tag seed $seed" }
            if ($DeleteCheckpoints -and (Test-Path "$dir\best.pt")) { Remove-Item "$dir\best.pt" }
        }
    }
}
Write-Host "Done. Now run: python scripts\make_paper_tables.py --runs runs"
