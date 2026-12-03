param(
    [string]$LabRoot = 'D:\Codes\Beatloom-AI',
    [string]$Workspace = (Join-Path $PSScriptRoot 'workspace'),
    [int]$Port = 8765,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$python = @(
    (Join-Path $LabRoot '.venv-ai\Scripts\python.exe'),
    (Join-Path $LabRoot 'venv-ai\Scripts\python.exe')
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$python) {
    throw "Beatloom's existing Python environment was not found under $LabRoot. Pass -LabRoot with your original Beatloom-AI folder."
}
$python = (Resolve-Path -LiteralPath $python).Path
$cache = Join-Path $Workspace 'cache'
$env:TEMP = Join-Path $cache 'temp'
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $cache 'torch'
$env:CUDA_CACHE_PATH = Join-Path $cache 'cuda'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$lab = Join-Path $PSScriptRoot 'lab.py'
$labArgs = @($lab, '--workspace', $Workspace, '--port', $Port)
if ($NoBrowser) { $labArgs += '--no-browser' }
& $python @labArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
