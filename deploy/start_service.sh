#!/bin/bash
# 启动推理后端 llama-server + API 服务（Linux/Mac）
set -e
cd "$(dirname "$0")"
MODEL=schooldb-q4_k_m.gguf
NGL=${NGL:-0}
THREADS=${THREADS:-8}

[ -f "$MODEL" ] || { echo "未找到 $MODEL，请先运行 ./合并模型.sh"; exit 1; }
command -v llama-server >/dev/null 2>&1 || { echo "未找到 llama-server，请先编译或安装 llama.cpp"; exit 1; }

echo "启动 llama-server (端口 8080, NGL=$NGL, threads=$THREADS)..."
llama-server -m "$MODEL" --host 127.0.0.1 --port 8080 -c 4096 -ngl "$NGL" -t "$THREADS" --parallel 1 &
BACKEND_PID=$!
trap 'kill $BACKEND_PID 2>/dev/null' EXIT

echo "等待模型加载..."
for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo "后端就绪"
        break
    fi
    sleep 2
done

python3 07_api_server.py --backend_url http://127.0.0.1:8080 --port 8000
