# A/B inside ONE process: toggle CPU affinity every 30 s (default <-> 0x555 = one logical CPU per core)
# so that run-to-run differences (memory placement etc.) cancel out. Speed per segment is read from the
# last train_log.csv row at each switch. Same load as bench_mt.sh (continue R300, TC, 6 threads).
param([string]$Id = "T917", [int]$Segments = 10, [int]$SegSeconds = 30, [string]$Prio = "Normal")
$scripts = "C:\codex_workspace\univ\RL\project\research_log\scripts"
$py = "C:\codex_workspace\univ\RL\project\rl2048\.venv\Scripts\python.exe"
$O = "..\..\rl2048\outputs\exp"
$common = "nt6.py train --init $O\R300\weights_final.npy --init-tc $O\R300 --games 100000000 --minutes 30 --alpha 0.0025 --tc --mode backward --seed 5 --log-every 200 --eval-games 0 --no-save-weights --threads 6"
$log = "$scripts\$O\logs\$Id.log"
$csvPath = "$scripts\$O\$Id\train_log.csv"
$p = Start-Process -FilePath $py -ArgumentList "$common --id $Id" -WorkingDirectory $scripts -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$p.PriorityClass = $Prio
while (-not (Test-Path $csvPath) -or (Get-Content $csvPath).Count -lt 6) { Start-Sleep -Milliseconds 500 }
function LastRow { $l = (Get-Content $csvPath)[-1].Split(","); return @([double]$l[1], [double]$l[2]) }
$prev = LastRow
$out = @()
for ($k = 0; $k -lt $Segments; $k++) {
    $pinned = ($k % 2 -eq 1)
    $p.ProcessorAffinity = [IntPtr]$(if ($pinned) { 0x555 } else { 0xFFF })
    Start-Sleep -Seconds $SegSeconds
    $cur = LastRow
    $sps = ($cur[0] - $prev[0]) / ($cur[1] - $prev[1])
    $out += [pscustomobject]@{ segment = $k; mode = $(if ($pinned) { "pinned_0x555" } else { "default_0xFFF" }); steps_per_s = [math]::Round($sps) }
    $prev = $cur
}
Stop-Process -Id $p.Id
$out | Format-Table -AutoSize
$out | Export-Csv -NoTypeInformation -Path "$scripts\$O\$Id\pin_ab.csv"
