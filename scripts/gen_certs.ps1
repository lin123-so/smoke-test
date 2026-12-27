# 生成自签名 HTTPS 证书（certs/server.crt + certs/server.key）
# 用途：让局域网里其他机器用 https://<本机IP>:8443 打开网页时，浏览器允许调用摄像头
#       （getUserMedia 只在 localhost 或 https 下可用）
param([string]$IP = '')

$Root = Split-Path -Parent $PSScriptRoot

if (-not $IP) {
    $cand = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notmatch '^127\.' -and $_.IPAddress -notmatch '^169\.254\.' -and $_.InterfaceAlias -notmatch 'vEthernet|VMware|WSL|Loopback' } |
        Sort-Object InterfaceMetric | Select-Object -First 1
    $IP = $cand.IPAddress
}
if (-not $IP) { Write-Host '没找到局域网 IP，请手动: .\gen_certs.ps1 -IP 192.168.x.x'; exit 1 }

$OpenSSL = 'D:\Git\usr\bin\openssl.exe'
if (-not (Test-Path $OpenSSL)) {
    $cmd = Get-Command openssl -ErrorAction SilentlyContinue
    if ($cmd) { $OpenSSL = $cmd.Source } else { Write-Host '找不到 openssl（装 Git for Windows 或 OpenSSL）'; exit 1 }
}

New-Item -ItemType Directory -Force -Path "$Root\certs" | Out-Null
& $OpenSSL req -x509 -newkey rsa:2048 -nodes -keyout "$Root\certs\server.key" -out "$Root\certs\server.crt" -days 825 -subj "/CN=$IP" -addext "subjectAltName=IP:$IP,IP:127.0.0.1,DNS:localhost"
Write-Host "证书已生成: $Root\certs\server.crt  (IP=$IP)"
Write-Host "重启服务后: 本机 http://127.0.0.1:8000 ; 其他机器 https://$IP:8443"