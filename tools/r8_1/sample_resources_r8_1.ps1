param(
  [string]$ProcessName = "python",
  [int]$DurationSec = 60,
  [double]$IntervalSec = 2.0,
  [string]$OutFile = "resource_samples.csv"
)
# Round 8.1 本地资源采样（只读进程信息，不修改系统/不采集语音）
$cores = [Environment]::ProcessorCount
$start = Get-Date
$end = $start.AddSeconds($DurationSec)
$prev = @{}
$rows = @()
$lastTime = Get-Date
while ((Get-Date) -lt $end) {
  $now = Get-Date
  $elapsed = ($now - $lastTime).TotalSeconds
  $procs = @(Get-Process -Name $ProcessName -ErrorAction SilentlyContinue)
  $cpuDelta = 0.0
  $cur = @{}
  foreach ($p in $procs) {
    $t = $p.TotalProcessorTime.TotalSeconds
    $cur[$p.Id] = $t
    if ($prev.ContainsKey($p.Id)) { $cpuDelta += [Math]::Max(0.0, $t - $prev[$p.Id]) }
  }
  $cpuPct = if ($elapsed -gt 0) { [Math]::Round(($cpuDelta / $elapsed / $cores) * 100.0, 2) } else { 0 }
  $ws = [Math]::Round((($procs | Measure-Object -Property WorkingSet64 -Sum).Sum) / 1MB, 1)
  $priv = [Math]::Round((($procs | Measure-Object -Property PrivateMemorySize64 -Sum).Sum) / 1MB, 1)
  $rows += [PSCustomObject]@{
    timestamp = $now.ToString("o")
    process_count = $procs.Count
    pids = ($procs.Id -join ";")
    cpu_percent_all_cores = $cpuPct
    working_set_mb = if ($ws) { $ws } else { 0 }
    private_mb = if ($priv) { $priv } else { 0 }
  }
  $prev = $cur
  $lastTime = $now
  Start-Sleep -Milliseconds ([int]($IntervalSec * 1000))
}
$dir = Split-Path -Parent $OutFile
if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
$rows | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $OutFile
$cpuVals = @($rows | ForEach-Object { $_.cpu_percent_all_cores })
$memVals = @($rows | ForEach-Object { $_.working_set_mb })
$summary = [PSCustomObject]@{
  process_name = $ProcessName
  duration_sec = $DurationSec
  samples = $rows.Count
  logical_cores = $cores
  cpu_percent_avg = if ($cpuVals.Count) { [Math]::Round(($cpuVals | Measure-Object -Average).Average, 2) } else { 0 }
  cpu_percent_max = if ($cpuVals.Count) { [Math]::Round(($cpuVals | Measure-Object -Maximum).Maximum, 2) } else { 0 }
  working_set_mb_avg = if ($memVals.Count) { [Math]::Round(($memVals | Measure-Object -Average).Average, 1) } else { 0 }
  working_set_mb_max = if ($memVals.Count) { [Math]::Round(($memVals | Measure-Object -Maximum).Maximum, 1) } else { 0 }
  samples_csv = $OutFile
}
$summary | ConvertTo-Json | Set-Content -Encoding UTF8 -Path ([IO.Path]::ChangeExtension($OutFile, ".summary.json"))
$summary | ConvertTo-Json