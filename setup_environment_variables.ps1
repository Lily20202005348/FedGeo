# FedGeo项目环境变量永久配置脚本
# 以管理员权限运行此脚本

Write-Host "配置FedGeo项目环境变量..." -ForegroundColor Yellow

# 定义路径
$minicondaPath = "C:\Users\13254\miniconda3"
$scriptsPath = "$minicondaPath\Scripts"
$condabinPath = "$minicondaPath\condabin"
$libraryBinPath = "$minicondaPath\Library\bin"

# 检查是否以管理员权限运行
$isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole] "Administrator")

if (-not $isAdmin) {
    Write-Host "警告: 此脚本需要管理员权限来修改系统环境变量" -ForegroundColor Red
    Write-Host "请右键点击PowerShell，选择'以管理员身份运行'" -ForegroundColor Yellow
    Write-Host "或者手动添加以下路径到系统环境变量PATH:" -ForegroundColor Cyan
    Write-Host "  $scriptsPath" -ForegroundColor White
    Write-Host "  $condabinPath" -ForegroundColor White
    Write-Host "  $libraryBinPath" -ForegroundColor White
    exit 1
}

# 获取当前系统PATH
$currentSystemPath = [Environment]::GetEnvironmentVariable("PATH", "Machine")

# 检查路径是否已经在系统PATH中
if ($currentSystemPath -notlike "*$scriptsPath*") {
    # 添加到系统PATH
    $newSystemPath = "$scriptsPath;$condabinPath;$libraryBinPath;$currentSystemPath"
    [Environment]::SetEnvironmentVariable("PATH", $newSystemPath, "Machine")
    Write-Host "已添加miniconda3路径到系统环境变量PATH" -ForegroundColor Green
} else {
    Write-Host "miniconda3路径已在系统环境变量PATH中" -ForegroundColor Blue
}

# 同时添加到当前用户PATH
$currentUserPath = [Environment]::GetEnvironmentVariable("PATH", "User")
if ($currentUserPath -notlike "*$scriptsPath*") {
    $newUserPath = "$scriptsPath;$condabinPath;$libraryBinPath;$currentUserPath"
    [Environment]::SetEnvironmentVariable("PATH", $newUserPath, "User")
    Write-Host "已添加miniconda3路径到用户环境变量PATH" -ForegroundColor Green
} else {
    Write-Host "miniconda3路径已在用户环境变量PATH中" -ForegroundColor Blue
}

Write-Host "`n环境变量配置完成！" -ForegroundColor Green
Write-Host "请重新启动PowerShell或重启计算机以使更改生效" -ForegroundColor Cyan
Write-Host "重启后，您可以直接使用 conda 和 python 命令" -ForegroundColor Cyan

