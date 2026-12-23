#!/usr/bin/env python3
"""
Step 7: 对外 HTTP API 服务（本地部署版）
架构: FastAPI 业务层（学校隔离） → llama-server 后端（GGUF 模型推理）

为什么不再用 Ollama:
  GGUF 的架构标识是 qwen4exp，Ollama 内置的 llama.cpp 通常滞后、不认识该架构。
  llama-server 由同一份 llama.cpp 编译，架构一定匹配。

为什么不走 llama-server 的 chat template:
  训练格式含一个特殊 system 块 "Reasoning effort is set to off."，且 assistant
  开头要预填 <think></think>。交给模板引擎容易出错，因此本服务自己拼原始 prompt，
  直接调 llama-server 的 /completion 接口。

启动:
    # 1) 先起推理后端（见 dist/启动服务.bat）
    llama-server -m schooldb-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096
    # 2) 再起本服务
    python 07_api_server.py --backend_url http://127.0.0.1:8080 --port 8000
"""
import os
import time
import json
import argparse
from typing import Optional, List

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# ============ 配置 ============
BACKEND_URL = 'http://127.0.0.1:8080'
MODEL_NAME = 'schooldb'
STATS_PATH = '/workspace/processed_full/stats.json'  # 可选，无则返回默认值


# ============ Schemas ============
class ChatMessage(BaseModel):
    role: str = Field(..., pattern='^(system|user|assistant)$')
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    school: Optional[str] = Field(None, description='学校名，用于学校隔离')
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0, le=2)
    stream: bool = False


# ============ App ============
app = FastAPI(
    title='SchoolDB AI API',
    description='按学校隔离的招生咨询 AI 助手（llama-server 后端）',
    version='2.0.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


# ============ llama-server 调用 ============
def build_raw_prompt(messages):
    """按训练时的确切格式拼 prompt（含 Reasoning effort 块与空 think 块）"""
    system = ''
    user = ''
    for m in messages:
        if m['role'] == 'system':
            system = m['content']
        elif m['role'] == 'user':
            user = m['content']
    return (
        '<|im_start|>system\n'
        'Reasoning effort is set to off.<|im_end|>\n'
        f'<|im_start|>system\n{system}<|im_end|>\n'
        f'<|im_start|>user\n{user}<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>'
    )


def call_ollama(messages, max_tokens, temperature):
    """调用 llama-server /completion（函数名保留，避免上层改动）"""
    url = f'{BACKEND_URL}/completion'
    payload = {
        'prompt': build_raw_prompt(messages),
        'n_predict': max_tokens,
        'temperature': temperature,
        'top_p': 0.9,
        'repeat_penalty': 1.2,
        'stop': ['<|im_end|>'],
        'stream': False,
    }
    try:
        resp = requests.post(url, json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        raise HTTPException(503, f'llama-server 未启动或不可达: {BACKEND_URL}')
    except requests.exceptions.HTTPError as e:
        raise HTTPException(502, f'llama-server 返回错误: {e.response.text[:300]}')

    text = (data.get('content') or '').strip()
    return {
        'id': f'chatcmpl_{int(time.time() * 1000)}',
        'object': 'chat.completion',
        'created': int(time.time()),
        'model': MODEL_NAME,
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                     'finish_reason': 'stop'}],
        'usage': {
            'prompt_tokens': data.get('tokens_evaluated', 0),
            'completion_tokens': data.get('tokens_predicted', 0),
            'total_tokens': data.get('tokens_evaluated', 0) + data.get('tokens_predicted', 0),
        },
    }


def build_school_messages(req: ChatRequest):
    """注入学校隔离 system prompt + user 学校标记"""
    msgs = [{'role': m.role, 'content': m.content} for m in req.messages]

    if req.school:
        # 注入 system prompt（若无）
        if not any(m['role'] == 'system' for m in msgs):
            # 必须与训练数据的 system prompt 逐字一致，否则回答质量会下降
            system = (
                f"你是「{req.school}」的专属招生咨询助手。"
                f"你熟悉这所学校的专业设置、校园生活、地理位置、交通、周边配套等信息。"
                f"请基于学生的问题，提供准确、友好、具体的回答。如果问题超出本校范围，请礼貌说明。"
            )
            msgs.insert(0, {'role': 'system', 'content': system})

        # user 消息加学校标记（与训练数据格式一致）
        for m in msgs:
            if m['role'] == 'user' and f'[学校: {req.school}]' not in m['content']:
                m['content'] = f"[学校: {req.school}] {m['content']}"

    return msgs


# ============ Endpoints ============
@app.get('/health')
async def health():
    backend_ok = False
    try:
        r = requests.get(f'{BACKEND_URL}/health', timeout=5)
        backend_ok = r.ok
    except Exception:
        pass

    return {
        'status': 'ok' if backend_ok else 'degraded',
        'backend_url': BACKEND_URL,
        'backend_online': backend_ok,
        'model': MODEL_NAME,
    }


@app.post('/v1/school/chat')
async def school_chat(req: ChatRequest):
    """学校隔离专用端点"""
    t0 = time.time()
    msgs = build_school_messages(req)
    result = call_ollama(msgs, req.max_tokens, req.temperature)
    elapsed = time.time() - t0

    content = result['choices'][0]['message']['content']
    return {
        'id': result.get('id', f'chatcmpl_{int(t0*1000)}'),
        'object': 'chat.completion',
        'created': int(t0),
        'model': MODEL_NAME,
        'school': req.school,
        'choices': [{
            'index': 0,
            'message': {'role': 'assistant', 'content': content.strip()},
            'finish_reason': 'stop',
        }],
        'usage': result.get('usage', {}),
        'latency_s': round(elapsed, 2),
    }


@app.post('/v1/chat/completions')
async def chat_completions(req: ChatRequest):
    """OpenAI 兼容端点（不强制学校隔离）"""
    msgs = [{'role': m.role, 'content': m.content} for m in req.messages]
    result = call_ollama(msgs, req.max_tokens, req.temperature)
    return result


@app.get('/school/{name}')
async def school_info(name: str):
    """学校元信息"""
    if os.path.exists(STATS_PATH):
        try:
            with open(STATS_PATH, encoding='utf-8') as f:
                stats = json.load(f)
            schools = dict(stats.get('schools_top50', []))
            return {
                'school': name,
                'qa_pairs_count': schools.get(name, stats.get('per_school_avg', 0)),
                'total_schools_in_training': stats.get('total_schools', 0),
            }
        except Exception:
            pass
    return {'school': name, 'qa_pairs_count': 'unknown', 'source': 'stats unavailable'}


# ============ CLI ============
def main():
    global BACKEND_URL, MODEL_NAME, STATS_PATH

    p = argparse.ArgumentParser()
    p.add_argument('--backend_url', default='http://127.0.0.1:8080',
                   help='llama-server 地址')
    p.add_argument('--model_name', default='schooldb')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--stats_path', default=STATS_PATH)
    args = p.parse_args()

    BACKEND_URL = args.backend_url.rstrip('/')
    MODEL_NAME = args.model_name
    STATS_PATH = args.stats_path

    print('=' * 55)
    print('SchoolDB AI HTTP API（llama-server 后端）')
    print(f'后端: {BACKEND_URL}  模型: {MODEL_NAME}')
    print(f'服务: http://{args.host}:{args.port}')
    print(f'健康检查: GET  http://localhost:{args.port}/health')
    print(f'学校咨询: POST http://localhost:{args.port}/v1/school/chat')
    print('=' * 55)

    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
