# Two self-improvement rounds, GRPO, held-out eval of every stage.
Set-Location $PSScriptRoot
$env:HF_HUB_OFFLINE = 1; $env:PYTHONUTF8 = 1
$py = ".venv\Scripts\python.exe"
foreach ($s in @(
    @("sft1", "sft.py 1"), @("sft2", "sft.py 2"), @("sft2_eval", "evaluate.py sft adapters/sft2"),
    @("grpo", "grpo.py 150"), @("grpo_eval", "evaluate.py grpo adapters/grpo"), @("base", "evaluate.py base"))) {
    cmd /c "$py $($s[1]) > logs\$($s[0]).log 2>&1"
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
