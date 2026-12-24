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

## 下载模型权重（Release v0.1.0）

模型权重不随 Git 仓库提交。Q4_K_M GGUF（33.1 GiB）已分为 **34 个分卷**，作为附件发布在 [GitHub Release v0.1.0](https://github.com/lihuagang33/schooldb-qwen4-moe/releases/tag/v0.1.0)：

- `schooldb-q4_k_m.gguf.part-000` ～ `part-032`：各 `1,073,741,824` 字节（1 GiB）
- `schooldb-q4_k_m.gguf.part-033`：`75,337,088` 字节
- 34 个分卷合计 **`35,508,817,280`** 字节（33.07 GiB）

请将全部34个分卷下载到**同一目录**，然后按 [`docs/本地部署指南.md`](docs/本地部署指南.md) 合并：Windows 双击 `deploy/校验模型.bat`，Linux/macOS 运行 `deploy/合并模型.sh`。合并并校验完成后得到 `schooldb-q4_k_m.gguf`（`35,508,817,280` 字节）。

**合并后整模型 SHA256（最终校验值）：**

```text
e857c95e81edeb43be50cb8748b56975275f78675fd15ccbcd766480be92fe61
```

Windows：`Get-FileHash .\schooldb-q4_k_m.gguf -Algorithm SHA256`；Linux/macOS：`sha256sum schooldb-q4_k_m.gguf`。仓库本身不包含任何 `*.gguf` / `*.part-*` 文件。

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

## 最新补充评估：Muse Glimmer 1.5 30B 多模态分支与旧 Qwen4 同题对照（2026-12-23）

> 以下为开源后的后续工作，**不修改上方 SchoolDB-Qwen4-MoE（纯文本 Qwen4）已有指标**。旧 Qwen4 checkpoint 没有视觉编码器，不能做多模态评估；新分支为 **Muse Glimmer 1.5 30B + SchoolMM LoRA**，多模态结果只适用于新分支。

**新分支做了什么：** 在 2×Ascend 910 上构建 SchoolMM（3,580 条训练：1,980 多模态 + 1,600 文本回放），完成 v1 LoRA 与第一轮多模态评测；随后用 **v2b** 做纯文本回放补强（原 1,600 + 新 1,600 文本 + 500 多模态回放，冻结视觉塔、lr=3e-5，463 步 / 49.67 分钟），产出 adapter 与合并 BF16 权重。

| 评估（Muse Glimmer 1.5 30B 分支） | v1 | **v2b（推荐）** |
|---|---:|---:|
| held-out 纯文本 240 条 char-F1 | 0.2217 | **0.2554** |
| held-out 纯文本 240 条 ROUGE-L | 0.2106 | **0.2366** |
| 固定 77 条整体 char-F1 | 0.7560 | **0.7648**（merged 0.7663） |
| 固定 77 条闭集准确率 | 97.67% | **97.67%** |
| 多模态 53 条 char-F1 | 0.9975 | **0.9975（逐项不变）** |
| 纯文本 24 条 char-F1 | 0.2226 | **0.2511** |

**与旧 Qwen4-35B 微调结果的同题重评：** 旧 v1 BF16 HF 历史 30 题 char-F1 / ROUGE-L = **0.2844 / 0.1889**；旧 v2 Q4_K_M GGUF ACL 3-seed均值 = **0.2674 / 0.1744**。把 Muse v2b 放到相同旧题上、按旧 Qwen 指标函数重算：

| 题集 | 旧 Qwen4 | Muse v2b native greedy | Muse v2b 旧式采样（单 seed） |
|---|---|---|---:|
| 旧 v1 BF16 的 30 题 | 0.2844 / 0.1889 | **0.2843 / 0.2161** | 0.2433 / 0.1542 |
| 旧 v2 Q4 的 30 题 | 0.2674 / 0.1744 | **0.2702 / 0.2030** | 0.3152 / 0.2232 |

结论：Muse v2b 与旧 Qwen4 微调版纯文本质量大致同一档；抽样/解码/模板/硬件不同，不能宣称稳定胜过 Qwen4，这两组30题也不应直接当作同题排行榜。只有 Muse 分支具备多模态能力。完整方法、聚合指标、局限与旧 Qwen4 口径核查见 [`docs/muse_round2_eval.md`](docs/muse_round2_eval.md)；训练与评估原始数据不公开；真实校园图文数据集调研见 [`docs/campus_dataset_research.md`](docs/campus_dataset_research.md)。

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
