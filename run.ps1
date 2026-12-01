# Runs the node, restarting it if it exits (as run.sh does elsewhere).
Set-Location $PSScriptRoot
$env:MAGPIE_SUPERVISED = "1"
$env:PYTHONUTF8 = "1"   # files and pipes as UTF-8 (Windows would read them in its code page)
while ($true) { .\.venv\Scripts\python.exe magpie.py; Write-Host "[run] node exited, restarting in 5 s"; Start-Sleep 5 }
