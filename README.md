# SchoolDB-Qwen4-MoE

面向高校招生咨询的**垂直领域 MoE 大模型**：在 Qwen4-35B-A3B 上用 LoRA 两阶段微调，合并后量化为 Q4_K_M（33.1GB），配学校隔离推理服务，纯 CPU 可跑。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
![params](https://img.shields.io/badge/params-56.8B%20total%20%7C%20~3B%20active-blue)
![quant](https://img.shields.io/badge/quant-Q4__K__M-green)

## 项目概览

| 项 | 值 |
|---|---|
| 基座 | Qwen4-35B-A3B（MoE，41 层，每层 256 专家 / top-8 激活） |
| 微调 | LoRA v1（500 step）→ v2（续训 1000 step），仅训练 adapter |
| 数据 | 3025 所学校、54,086 条中文招生问答（单校单问，多标注者答案拼接） |
| 量化 | 合并 → bf16 → q8_0 → **Q4_K_M**，33.1GB |
| 校验 | SHA256 `e857c95e81edeb43be50cb8748b56975275f78675fd15ccbcd766480be92fe61` |
| 推理 | llama.cpp `llama-server`（`/completion`），CPU 3.8 tok/s，P50 6.4s |
| 服务 | FastAPI 业务层，`POST /v1/school/chat` 做学校隔离 |

## 关键设计：学校隔离

同一句「宿舍是上床下桌吗？」，不同学校必须给出**各自的事实**，而不是通用套话。实现方式：

1. system prompt 写入校名与角色边界；
2. user 侧加 `[学校: X]` 标记；
3. 训练数据全部按「一校一答」组织，模型学到的是该校的事实分布。

同题异校实验（6 题 × 3 校）：平均答案相似度 **0.259**，区分率 **1.0**。

## 评估结果（ACL/AAAI 范式）

3 seeds × 30 样本 = 90 次生成，CPU 纯推理，T=0.7 / top_p=0.9 / repeat_penalty=1.2。

| 指标 | **v2 Q4_K_M（本次，3 seeds）** | v1 bf16（HF/NPU） | base（HF/NPU） |
|---|---|---|---|
| ROUGE-L | **0.1744 ± 0.0153** | 0.1889 | 0.062 |
| Char-F1 | **0.2674 ± 0.0032** | 0.2844 | 0.1482 |
| BLEU | **0.0635 ± 0.0152** | 0.0429 | 0.0146 |
| School-Fact-Hit | **0.500 ± 0.116** | 0.40 | — |
| Grounding-Precision | **0.1834 ± 0.029** | 0.264 | 0.049 |
| Cross-School-Leak ↓ | **0.000** | 0.000 | 0.000 |
| Latency P50 ↓ | **7.69 ± 0.88 s** | 11.3 s | 67.6 s |
| Throughput ↑ | **3.8 tok/s** | 1.75 tok/s | 1.90 tok/s |

错误分布（n=90）：答在点上 **73.3%**、与本校事实无重合 16.7%、极短回避 10.0%。

MoE 画像：41 层 × 256 专家，top-8 激活（**稀疏度 3.1%**），激活专家参数 ≈1.03B / 专家总参数 ≈33.0B。CPU 推理 RSS **39.2GB**，模型文件 33.1GiB。

完整报告（含 95% bootstrap 置信区间、种子稳定性、错误分类、效率表、局限）：[`docs/eval_report.md`](docs/eval_report.md)；三期对照汇总：[`docs/summary.md`](docs/summary.md)。

## 仓库结构

```
├── deploy/                  # 一键部署（Windows / Linux）
│   ├── 校验模型.bat          # 双击：查分卷 → 合并 → SHA256 校验
│   ├── 启动服务.bat          # 双击：起 llama-server + FastAPI
│   ├── 合并模型.sh / start_service.sh
│   └── 部署说明.txt
├── docs/
│   ├── 本地部署指南.md
│   ├── eval_report.md       # ACL 范式评估报告
│   └── images/
├── scripts/
│   ├── train_lora.py        # LoRA 训练（支持 --init_adapter 断点续训）
│   ├── eval_hf.py           # HF/NPU 侧评估（PPL / ROUGE / BLEU）
│   ├── eval_gguf.py         # GGUF 端到端评估（llama-server）
│   ├── eval_acl.py          # 多 seed + 置信区间 + 错误分类
│   └── api_server.py        # FastAPI 业务层（学校隔离）
└── requirements.txt
```

## 快速开始

模型权重不随仓库分发（33GB），需按 [`docs/本地部署指南.md`](docs/本地部署指南.md) 获取分卷后合并校验。

```bash
# 1) 校验 + 合并分卷
#    Windows: 双击 deploy/校验模型.bat

# 2) 起推理后端
llama-server -m schooldb-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096 -ngl 0 -t 8

# 3) 起业务层
pip install -r requirements.txt
python scripts/api_server.py --backend_url http://127.0.0.1:8080 --port 8000

# 4) 调用
curl -X POST http://127.0.0.1:8000/v1/school/chat \
  -H "Content-Type: application/json" \
  -d '{"school":"东北大学","messages":[{"role":"user","content":"宿舍是上床下桌吗？"}]}'
```

> **prompt 格式是硬约束**：训练时含 `Reasoning effort is set to off.` 系统块与 assistant 预填的空 `<think></think>`，改动会导致输出退化（空行 / `是；是；是…` 循环）。`api_server.py` 的 `build_raw_prompt()` 已固化该格式，勿改。

## 训练复现

```bash
python scripts/train_lora.py \
  --model_path <base> --data_file <train.jsonl> \
  --output_dir lora_v1 --num_steps 500 --batch_size 1
# 续训
python scripts/train_lora.py --init_adapter lora_v1/lora_adapter \
  --output_dir lora_v2 --num_steps 1000 --batch_size 2
```

## 已知限制

- 单模态（纯文本）：该 checkpoint 无视觉/音频编码器，**多模态评估不适用**；
- 单一领域数据，跨域泛化未验证；
- 参考答案为多标注者答案拼接，长度远大于生成答案，ROUGE/BLEU 天然偏低；
- v1（HF/NPU）与 v2（llama.cpp/CPU）属跨实现对照，未做配对显著性检验。

## Roadmap

- [ ] 引入图文数据，扩展为真正的多模态版本（当前不支持）
- [ ] FP8 / AWQ 量化对照，补 GPU 延迟基线
- [ ] 学校事实知识库检索增强，降低 ungrounded 比例
- [ ] 多轮对话评测集

## License

MIT，见 [LICENSE](LICENSE)。模型权重继承 Qwen 系列原始许可，使用前请自行确认。
