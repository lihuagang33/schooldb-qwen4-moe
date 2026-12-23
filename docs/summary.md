# 评估汇总（base / v1 bf16 / v2 Q4_K_M）

| 指标 | Base (HF) | v1 bf16 (HF) | v2 Q4_K_M (GGUF, ACL 3-seed) |
|---|---|---|---|
| ROUGE-L | 0.0620 | 0.1889 | 0.1744 |
| Char-F1 | 0.1482 | 0.2844 | 0.2674 |
| BLEU | 0.0146 | 0.0429 | 0.0635 |
| School-Fact-Hit | — | — | 0.5000 |
| Grounding | — | — | 0.1834 |
| Leak ↓ | — | — | 0.0000 |
| Latency P50 ↓ | 67.56 | 11.28 | 7.69 |

> v2 列为 3 seed × 30 样本的均值；base / v1 为历史单轮 30 样本结果，
> 且运行环境不同（HF/NPU vs llama.cpp/CPU），属跨实现对照。

![overview](images/00_overview.png)