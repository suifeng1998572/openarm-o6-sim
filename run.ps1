# Windows 版 Makefile 替代：make 没装也能跑。
# 用法：  .\run.ps1 check | view | demo | demo-front | grasp | grasps | image
param([Parameter(Position = 0)][string]$Task = "check")

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $PSScriptRoot

$py = $env:PY
if (-not $py) {
    $venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $py = if (Test-Path $venv) { $venv } else { "python" }
}
if (-not (Get-Command $py -ErrorAction SilentlyContinue)) { throw "找不到 python，请把 PY 环境变量指向解释器" }

switch ($Task) {
    "check"      { & $py scripts\sim.py --check }
    "view"       { & $py scripts\sim.py }
    "demo"       { & $py scripts\sim.py --demo }
    "demo-front" { & $py scripts\demo.py --camera front }
    "grasp"      { & $py scripts\grasp_sim.py --single --record }
    "grasps"     { & $py scripts\grasp_sim.py --trials 8 }
    "image"      { & $py scripts\sim.py --image out\frame.png --camera front }
    default      { Write-Host "unknown task: $Task" -ForegroundColor Red; Write-Host "tasks: check view demo demo-front grasp grasps image" }
}
