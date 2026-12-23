@echo off
chcp 65001 >nul
setlocal
set MODEL=schooldb-q4_k_m.gguf
set SERVER=llama-server.exe
set NGL=0
set THREADS=8

if not exist %MODEL% (
    echo [失败] 未找到 %MODEL%，请先运行 合并模型.bat
    pause & exit /b 1
)
where %SERVER% >nul 2>&1
if errorlevel 1 (
    echo [失败] 未找到 llama-server.exe
    echo        请从 llama.cpp 的 Release 页面下载 win 版压缩包
    echo        把 llama-server.exe 及其 dll 放到本目录，或加入 PATH
    pause & exit /b 1
)

echo ============================================
echo 1/2 启动推理后端 llama-server（端口 8080）
echo ============================================
echo 显存 8G 建议先纯 CPU 跑（NGL=0）。想试 GPU 加速可把 NGL 改成 4 或 8 再对比速度。
start "llama-server" %SERVER% -m %MODEL% --host 127.0.0.1 --port 8080 -c 4096 -ngl %NGL% -t %THREADS% --parallel 1

echo 等待模型加载（首次约 1-3 分钟）...
timeout /t 30 >nul

echo.
echo ============================================
echo 2/2 启动 API 服务（端口 8000）
echo ============================================
if not exist 07_api_server.py (
    echo [失败] 未找到 07_api_server.py
    pause & exit /b 1
)
python 07_api_server.py --backend_url http://127.0.0.1:8080 --port 8000

pause
