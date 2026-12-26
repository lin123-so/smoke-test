param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'stop', 'status', 'restart')]
    [string]$Action = 'start',
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'

$Root    = Split-Path -Parent $PSScriptRoot
$Python  = 'C:\Users\ASUS\.conda\envs\YOLO\python.exe'
$Port    = 8000
$Url     = "http://127.0.0.1:$Port/"
$Server  = Join-Path $Root 'web_server.py'
$DistIdx = Join-Path $Root 'web\dist\index.html'
$OutDir  = Join-Path $Root 'outputs\web'
$OutLog  = Join-Path $OutDir 'server.out.log'
$ErrLog  = Join-Path $OutDir 'server.err.log'
$PidFile = Join-Path $OutDir 'server.pid'

function Get-ServerProcess {
    if (Test-Path $PidFile) {
        $procId = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($procId) {
            $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
            if ($p) { return $p }
        }
    }
    return $null
}

function Stop-Server {
    $p = Get-ServerProcess
    if ($p) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Write-Host "[web] 已停止 (PID $($p.Id))"
    } else {
        Write-Host '[web] 当前没有在运行'
    }
    # 保险：清掉命令行里带 web_server.py 的残留 python 进程
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like '*web_server.py*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Remove-Item $PidFile -ErrorAction SilentlyContinue
}

function Start-Server {
    $p = Get-ServerProcess
    if ($p) {
        Write-Host "[web] 已经在运行 (PID $($p.Id)) -> $Url"
        if (-not $NoBrowser) { Start-Process $Url }
        return
    }
    if (-not (Test-Path $Python)) { Write-Host "[web] 找不到 Python: $Python"; exit 1 }
    if (-not (Test-Path $Server)) { Write-Host "[web] 找不到 web_server.py: $Server"; exit 1 }
    if (-not (Test-Path $DistIdx)) {
        Write-Host '[web] 前端还没构建：请先在 web 目录执行 npm install 和 npm run build'
        exit 1
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    Remove-Item $OutLog, $ErrLog -ErrorAction SilentlyContinue

    $proc = Start-Process -FilePath $Python -ArgumentList @('-u', $Server) -WorkingDirectory $Root `
        -PassThru -WindowStyle Hidden -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog
    Set-Content -Path $PidFile -Value $proc.Id -Encoding ascii

    Write-Host "[web] 正在启动 (PID $($proc.Id))，加载模型大约需要几秒..."
    $ok = $false
    for ($i = 0; $i -lt 150; $i++) {
        Start-Sleep -Milliseconds 1000
        if ($proc.HasExited) { break }
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
            if ($r.ok) { $ok = $true; break }
        } catch { }
    }
    if (-not $ok) {
        Write-Host '[web] 启动失败，下面是错误日志：'
        if (Test-Path $ErrLog) { Get-Content $ErrLog -Tail 25 | ForEach-Object { Write-Host "  $_" } }
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        exit 1
    }
    Write-Host "[web] 启动成功 -> $Url （浏览器应该已经自动打开）"
    if (-not $NoBrowser) { Start-Process $Url }
}

switch ($Action) {
    'start'   { Start-Server }
    'stop'    { Stop-Server }
    'restart' { Stop-Server; Start-Sleep -Milliseconds 600; Start-Server }
    'status'  {
        $p = Get-ServerProcess
        if ($p) { Write-Host "[web] 运行中 (PID $($p.Id)) -> $Url" } else { Write-Host '[web] 未运行' }
    }
}
