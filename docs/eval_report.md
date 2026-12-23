# SchoolDB-Qwen4-MoE 评估报告（ACL/AAAI 范式）

> 模型：`schooldb-q4_k_m.gguf`（Q4_K_M，Qwen4-35B-A3B + SchoolDB LoRA v2 合并）
> 模态：**仅文本**（该 checkpoint 无视觉/音频编码器，多模态评估不适用）
> 设置：3 seeds × 30 样本 = 90 次生成；T=0.7，top_p=0.9，repeat_penalty=1.2，CPU 纯推理

## 1. 主结果（mean ± std，3 seed）

| 指标 | 结果 | base (HF) | v1 bf16 (HF) |
|---|---|---|---|
| ROUGE-L | 0.1744 ± 0.0153 | 0.0620 | 0.1889 |
| Char-F1 | 0.2674 ± 0.0032 | 0.1482 | 0.2844 |
| BLEU | 0.0635 ± 0.0152 | 0.0146 | 0.0429 |
| Exact-Match | 0.0000 ± 0.0000 | 0.0000 | 0.0000 |
| School-Fact-Hit | 0.5000 ± 0.1155 | — | — |
| Grounding-Precision | 0.1834 ± 0.0290 | — | — |
| Cross-School-Leak ↓ | 0.0000 ± 0.0000 | — | — |
| Latency P50 (s) ↓ | 7.69 ± 0.8801 | 67.56 | 11.28 |
| Latency P95 (s) ↓ | 15.63 ± 2.4368 | 68.40 | 27.21 |
| Throughput (tok/s) ↑ | 3.80 ± 0.2506 | 1.90 | 1.75 |

## 2. 置信区间（Bootstrap 95%，n=90）

| 指标 | 均值 | 95% CI |
|---|---|---|
| rouge_l | 0.1744 | [0.1517, 0.1978] |
| char_f1 | 0.2674 | [0.2370, 0.2970] |
| school_fact_hit_rate | 0.5000 | [0.4000, 0.6000] |
| grounding_precision | 0.1834 | [0.1520, 0.2167] |

## 3. 错误分类

| 类型 | 数量 | 占比 | 说明 |
|---|---|---|---|
| ok | 66 | 73.3% | 答在点上 |
| ungrounded | 15 | 16.7% | 与本校事实几乎无重合 |
| evasive | 9 | 10.0% | 极短且回避（不知道/没有） |

## 4. MoE 结构与效率

| 项 | 值 |
|---|---|
| 层数 | 41 |
| 每层专家数 | 256 |
| 每 token 激活专家 | 8 |
| 路由稀疏度 | 3.1% |
| hidden / expert-FFN | 2048 / 512 |
| 激活专家参数量 | ≈1.03B |
| 专家总参数量 | ≈33.02B |
| 训练上下文长度 | 1048576 |

| 效率 | 值 |
|---|---|
| 量化文件 | 35.51 GB |
| 运行内存 RSS | 39.17 GB |
| 吞吐 | 3.8 tok/s |
| P50 延迟 | 7.6927 s |
| 本次总请求 | 90 次 / 0.0 s |

## 5. 局限（ACL 评审必写）

- 单一领域数据（高校招生问答），跨域泛化未验证；
- 参考答案为多位标注者回答拼接，长度远大于生成答案，ROUGE/BLEU 天然偏低；
- 仅 CPU 推理，未报告 GPU/NPU 加速下的延迟；
- v1 bf16 与 v2 Q4_K_M 的对照来自不同运行环境（HF/NPU vs llama.cpp/CPU），属于跨实现对照，未做配对显著性检验；
- 本 checkpoint 为纯文本，多模态能力不在评估范围内。

## 6. 图表

![metrics](images/01_metrics_ci.png)
![latency](images/02_latency_cdf.png)
![errors](images/03_error_taxonomy.png)
![seeds](images/04_seed_stability.png)
![moe](images/05_moe_sparsity.png)