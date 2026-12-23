@echo off
chcp 65001 >nul
setlocal
set FILE=schooldb-q4_k_m.gguf

echo ============================================
echo 合并分卷并校验
echo ============================================
if exist %FILE% del %FILE%
copy /b %FILE%.part-* %FILE% >nul
if not exist %FILE% (
    echo [失败] 合并失败，请确认分卷文件与本脚本在同一目录
    pause & exit /b 1
)
echo 合并完成

for /f "tokens=1" %%h in (%FILE%.sha256) do set EXPECT=%%h
for /f "tokens=* skip=1" %%h in ('certutil -hashfile %FILE% SHA256 ^| findstr /v ":"') do set ACTUAL=%%h
set ACTUAL=%ACTUAL: =%
echo 期望 SHA256: %EXPECT%
echo 实际 SHA256: %ACTUAL%
if /i "%EXPECT%"=="%ACTUAL%" (echo [通过] 校验一致) else (echo [警告] 校验不一致，文件可能损坏)

echo.
echo 合并与校验完成，接下来运行 启动服务.bat
pause
