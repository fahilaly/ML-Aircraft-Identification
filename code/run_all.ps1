# Military two-stage queue. Safe to rerun after a crash or reboot: finished steps are skipped, training resumes from save points.
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
Set-Location D:\ML-UQU\military
New-Item -ItemType Directory -Force logs | Out-Null
$py = 'D:\ML-UQU\gpu80\venv-win\Scripts\python.exe'
function Step($name, $done, $cmd, $tries) {
  if ($done -and (Test-Path $done)) { "skip $name (done)" | Out-File -Append -Encoding ascii logs\queue.log; return $true }
  for ($i = 1; $i -le $tries; $i++) {
    cmd /c "echo === $name attempt $i %DATE% %TIME% >> logs\queue.log & $py -u -W ignore $cmd >> logs\$name.log 2>&1"
    $rc = $LASTEXITCODE
    cmd /c "echo $name EXIT_CODE=$rc %DATE% %TIME% >> logs\queue.log"
    if ($rc -eq 0) { return $true }
    Start-Sleep 20
  }
  return $false
}
$ok = (Step 'prep_find' 'find\data.yaml' 'prep_find.py' 1) -and
      (Step 'prep_namer' 'namer\done.flag' 'prep_namer.py' 1) -and
      (Step 'leak' 'leak.json' 'mil_leak.py' 2) -and
      (Step 'baseline' 'baseline_val.json' 'eval_baseline.py' 2) -and
      (Step 'find' 'runs\find_s960\weights\last_done.flag' 'train_find.py' 4)
if ($ok) { New-Item -Force runs\find_s960\weights\last_done.flag | Out-Null
  $env:CLS_DATA = 'D:/ML-UQU/military/namer'
  $ok = Step 'namer' 'runs\namer_vitb336\final.pt' 'train_namer.py 336 12 namer_vitb336' 4 }
"QUEUE_FINISHED ok=$ok" | Out-File -Append -Encoding ascii logs\queue.log
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
