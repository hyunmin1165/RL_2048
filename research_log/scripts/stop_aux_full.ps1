# Stop the R402 full run right now (runner script, training and its evaluations).
# Checkpoints are saved every 500,000 games (weights + TC), so a stopped run can be continued from the last one.
# Usage (PowerShell):  & "C:\codex_workspace\univ\RL\project\research_log\scripts\stop_aux_full.ps1"
$exp = "C:\codex_workspace\univ\RL\project\rl2048\outputs\exp"
New-Item -ItemType File -Force -Path "$exp\plan_queue\STOP_R402" | Out-Null   # runner will not start a new step
$all = Get-CimInstance Win32_Process
$runner = $all | Where-Object { $_.Name -eq 'bash.exe' -and $_.CommandLine -match 'run_aux_full' }
$py = $all | Where-Object { $_.Name -eq 'python.exe' -and ($_.CommandLine -match '--id R402 ' -or $_.CommandLine -match 'R402' -or $_.CommandLine -match 'queue_evals.py --jobs .*R402') }
foreach ($p in $runner) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch {} }
foreach ($p in $py) { taskkill /T /F /PID $p.ProcessId 2>$null | Out-Null }
Start-Sleep -Seconds 2
$left = Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'bash.exe' -and $_.CommandLine -match 'run_aux_full') -or ($_.Name -eq 'python.exe' -and $_.CommandLine -match 'R402') }
$msg = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') STOPPED by stop_aux_full.ps1 (runner $($runner.Count), python $($py.Count) killed; left $($left.Count))"
Add-Content -Path "$exp\plan_queue\R402_status.log" -Value $msg -Encoding utf8
$msg
