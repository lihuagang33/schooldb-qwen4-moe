@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "FILE=schooldb-q4_k_m.gguf"
set "EXPECT=e857c95e81edeb43be50cb8748b56975275f78675fd15ccbcd766480be92fe61"
set "PARTS=34"

echo ============================================
echo   SchoolDB 模型校验（分卷检查 / 合并 / SHA256）
echo ============================================
echo 当前目录: %CD%
echo.

if exist "%FILE%" (
    set "FSZ="
    for %%f in ("%FILE%") do set "FSZ=%%~zf"
    if "!FSZ!"=="35508817280" (
        echo [跳过合并] 已存在 %FILE%，大小正确
        goto verify
    )
    echo [提示] 已有 %FILE% 但大小异常 [!FSZ! 字节]，重新合并
    del "%FILE%"
)

set "COUNT=0"
set "BAD="
for %%f in ("%FILE%.part-*") do (
    set /a COUNT+=1
    set "SZ=%%~zf"
    set "EXP_SZ=1073741824"
    if /i "%%~xf"==".part-033" set "EXP_SZ=75337088"
    if not "!SZ!"=="!EXP_SZ!" (
        echo [失败] 分卷大小异常: %%~nxf
        echo        实际 [!SZ!] 字节，应为 !EXP_SZ! 字节（该卷没下完整）
        set "BAD=1"
    )
)

if "%COUNT%"=="0" (
    echo [失败] 当前目录既没有 %FILE%，也没有 .part-* 分卷
    echo        请确认把 dist/ 里的文件全部下载到了本目录
    pause & exit /b 1
)

echo 分卷数量: %COUNT% / %PARTS%

if not "%COUNT%"=="%PARTS%" (
    echo [失败] 分卷数量不对，有文件没下全
    echo        请重新下载缺失的分卷再运行本脚本
    pause & exit /b 1
)
if defined BAD (
    pause & exit /b 1
)
echo [通过] 分卷数量与各卷大小都对
echo.

set "ANS="
set /p "ANS=是否现在合并分卷？输入 Y 回车合并，直接回车退出: "
if /i not "%ANS:~0,1%"=="Y" exit /b 0

echo.
echo 正在合并分卷（约 1-2 分钟，请勿关闭窗口）...
if exist "%FILE%" del "%FILE%"
copy /b %FILE%.part-* %FILE% >nul
if not exist "%FILE%" (
    echo [失败] 合并失败，请确认分卷文件与本脚本在同一目录
    pause & exit /b 1
)
echo 合并完成。
echo.

:verify
if exist "%FILE%.sha256" (
    for /f "tokens=1" %%h in (%FILE%.sha256) do set "EXPECT=%%h"
)

echo 正在计算 SHA256（33GB 约需 2-5 分钟，请耐心等待）...
set "ACT="
for /f "delims=" %%h in ('certutil -hashfile "%FILE%" SHA256 ^| findstr /v ":"') do (
    set "LINE=%%h"
    set "LINE=!LINE: =!"
    if not defined ACT if not "!LINE:~63,1!"=="" set "ACT=!LINE!"
)

echo.
echo 期望: %EXPECT%
echo 实际: %ACT%
echo.

if /i "%ACT%"=="%EXPECT%" (
    echo [通过] 校验一致，模型文件完整
    echo.
    echo 下一步: 双击 启动服务.bat
    pause
    exit /b 0
)

echo [失败] 校验不一致，文件可能损坏
echo        处理: 删掉 %FILE%，重新下载分卷后再次运行本脚本
pause
exit /b 1
