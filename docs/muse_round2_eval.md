# SchoolMM 第二轮交付报告：纯文本回放补强 + 真实校园图文数据集调研

**日期：** 2026-12-23（Asia/Shanghai）  
**平台：** 2×Ascend 910（各 64GB HBM）· Muse Glimmer 1.5 30B 基座 · CANN 9.1.0 · torch_npu 2.7.1.post8  
**上一轮：** SchoolDB-Qwen4-MoE 与第一轮 SchoolMM-LoRA 交付报告（工程内归档；Qwen4 的既有指标见本仓库 [README](../README.md) 与 [eval_report.md](eval_report.md)）

## 0. 结论摘要

1. **任务1取得可复现的改善**：从 v1 继续训练，做了 v2a（4,800 条新文本 + 500 多模态）和纠正回放配比的 v2b（原 1,600 + 新 1,600 + 500 多模态，更低学习率），冻结视觉塔 LoRA，只更新语言侧。**最终推荐 v2b adapter / merged_v2b_replay**。
   - 在 **240 条 held-out 文本**上：char-F1 **0.2217 → 0.2554（+15.2%相对）**，ROUGE-L **0.2106 → 0.2366**，预测平均长度 **13.6 → 23.7 字**（参考平均 29.3 字）。
   - 在同 77 条固定集上：**多模态 53 条逐项不变**（char-F1 0.9975、闭集准确率 42/43=97.67%），纯文本 24 条 char-F1 **0.2226 → 0.2511**，整体 char-F1 **0.7560 → 0.7648**（合并权重 0.7663）。
   - 但**绝对文本水平仍不高**（char-F1 0.255），会幻觉、会重复；这是回放配比和长度的改善，不是已经解决纯文本事实正确性。详见第 5 节。
2. **任务2完成全网/GitHub 调研**：没有找到可直接用于中国学校招生咨询SFT、许可清晰、真实图片+中文指令都齐全的大规模数据集。最接近的候选均有硬伤，本轮**没有把任何来源存疑的外部真实数据塞进训练**。完整对比表见 [调研报告.md](campus_dataset_research.md)。
3. **最终推荐模型**：`v2b`（文本更均衡）；v1 仍保留（多模态相同、文本更短更快，是低延迟备选）。v2a 是完整对照，证明“只随机抽新文本”不是最优，v2b 的显式旧回放+新文本+低 lr 在 held-out 240 上最好。
4. **追加与旧 Qwen4-35B 微调对照**：旧 Qwen4 是纯文本模型（v1 BF16 历史30题 char-F1 0.2844/ROUGE-L 0.1889；v2 Q4_K_M GGUF ACL 3-seed均值 0.2674/0.1744）。我把 Muse v2b 放到旧 Qwen 的两套30题上、用旧指标函数重算：**native greedy下与旧 Qwen 纯文本质量基本打平**（见4.5节），而且只有 Muse 具备多模态能力。旧 v1/v2 的30题样本并不相同，解码/量化/硬件也不同，不能把历史数字简单排行。

---

## 1. 任务1：数据与方法

### 1.1 扩大可用纯文本池

从 `/workspace/processed_dataset/train_chatml.jsonl` 用与第一轮完全相同的清洗规则重新处理：

- 可用文本回放：**52,618 条**（原第一轮仅用了 1,600 条）。
- 清洗：去重（学校,问题,答案）、过滤过短/拒绝式无效答案、答案正则去标点去重、最长170字符截断；与 SchoolMM val 保持学校不重叠。
- 文本 token 统计：min 221 / median 248 / max 357；平均总长 **250.8 tokens**。
- 多模态防遗忘回放：从原 1,980 条多模态 train 中按 seed=20261224 抽 600 条，覆盖全部11个任务，重新 token 化存 `cache_stage2/train_mm.pt`（3.3GB）。

### 1.2 两个文本补强实验

| 实验 | 起点 | 文本回放 | 多模态回放 | steps | 学习率 | 用时 | 训练平均loss |
|---|---|---|---:|---:|---:|---:|---:|
| v1（第一轮） | 基座 | 1,600 | 1,980 | 450 | 1e-4 cosine | 4,638.7s / 77.32min | 1.1093 |
| **v2a**（探索：新文本为主） | v1 | 4,800 条随机新文本（与原1,600预计仅~150重叠） | 500 | 663 | 5e-5 cosine | 4,086.6s / 68.12min | 1.8940 |
| **v2b**（纠正：显式旧回放） | v1 | **全部原1,600 + 1,600 条新不重叠文本 = 3,200** | 500 | 463 | **3e-5 cosine** | 2,979.5s / 49.67min | 1.7421 |

共同配置：1 epoch，batch=2×grad_accum=4（有效batch8），BF16，梯度检查点，AdamW，warmup≈3% planned steps；**从 v1 adapter 加载全部 LoRA 权重正常**（`missing_keys`里没有LoRA键，只有基座非适配权重）。v2a/v2b 设 `--freeze-vision`，**冻结视觉塔全部7,372,800可训练参数**，仅语言 LoRA 104,792,064 参数可训练（0.351%）；因此多模态视觉表征保持 v1 不变。  
v2 峰值显存：v2a allocated NPU0 31.61GB / NPU1 35.47GB；v2b allocated NPU0 31.62GB / NPU1 35.49GB。无OOM/NaN。

> 设计要点：第一轮文本回放只有1,600条，而且和4,800条新随机文本相比，原回放几乎被稀释掉；v2b 明确把原1,600全部放回并加入1,600新样本，既保留已有文本行为又扩大覆盖，同时降低学习率避免风格被冲坏。v2a 仅用于对照，不建议作为最终模型。

### 1.3 v2a 的小样本插曲与澄清

在官方77条子集的24条文本上，v2a 一开始从 v1 的0.2226 **降到0.1945**；但扩大到完整 **held-out 240条**后 v2a=**0.2396** > v1=0.2217。说明24条的下降主要是小样本波动，不能据此把v2a说成整体失败。v2b 在240条上=**0.2554**，高于v2a，因此最终选v2b。所有模型的最终比较以240条与77条两套一致口径为准。

---

## 2. 任务1：评测结果

评测条件保持不变：greedy，`max_new_tokens=96`，`reasoning_effort=low`；所有指标为本任务自建启发式 char-F1 / ROUGE-L / 闭集关键字规则（非LLM裁判）。文本参考来自留出学校真实汇总，学校与训练零交集；因此这是**held-out泛化**而非背诵测试。

### 2.1 固定77条官方子集：Base / v1 / v2a / v2b / merged

| 模型 | 闭集准确率 (43条) | 整体char-F1 (77) | ROUGE-L | 平均耗时s | 平均新生成tokens |
|---|---:|---:|---:|---:|---:|
| Base 未微调 | 37.21% (16/43) | 0.1237 | 0.1205 | 14.338 | 92.5 |
| v1 第一轮 adapter | 97.67% (42/43) | 0.7560 | 0.7508 | 2.703 | 12.0 |
| v2a 新文本主导 adapter | 97.67% (42/43) | 0.7472 | 0.7443 | 3.087 | 13.5 |
| **v2b 显式回放 adapter** | **97.67% (42/43)** | **0.7648** | **0.7611** | 3.385 | 15.3 |
| **v2b merged BF16** | **97.67% (42/43)** | **0.7663** | **0.7624** | 2.564 | 14.4 |

- 多模态 53 条（v1/v2a/v2b/merged 均相同）：char-F1 **0.9975**、ROUGE-L 0.9975、闭集准确率 97.67%；v1→v2b 多模态没有任何下降。Base为0.1797（96-token预算下很多未给出最终答案）。
- 纯文本官方24条：v1 **0.2226 / ROUGE 0.2060 / 14.7 tok / 3.094s** → v2b **0.2511 / 0.2392 / 25.3 tok / 5.287s**；v2a为0.1945/0.1852/19.8 tok。
- 合并后的v2b在77条上：text24 char-F1=**0.2559**、ROUGE=0.2432、tokens22.6、time3.604s；闭集不变。**相对v1，整体用了更长的答案换来了文本覆盖提升**（15.3 vs 12.0 tok；3.385 vs 2.703s），这是有意的取舍，不是免费提升。

### 2.2 完整 held-out 文本 240条（主要任务1指标）

| 模型 | char-F1 | ROUGE-L | contains | 平均耗时s | 平均新生成tokens | 平均预测字数 | 参考平均字数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.2217 | 0.2106 | 0.0167 | 3.078 | 14.6 | 13.6 | 29.3 |
| v2a | 0.2396 | 0.2229 | 0.0125 | 4.737 | 21.8 | 22.5 | 29.3 |
| **v2b** | **0.2554** | **0.2366** | **0.0250** | 4.660 | 22.3 | 23.7 | 29.3 |

- **v2b 相对 v1**：char-F1 +0.0337（绝对）/ **+15.2%相对**；ROUGE-L +0.0260；逐条配对比：**99条提升、51条下降、90条持平**（240条）。
- v2a 相对 v1：+0.0179 char-F1（+8.1%）；93提升/76下降/71持平。两者都超出v1，但v2b均值更高。
- v2b平均输出从13.6字增到23.7字，明显更接近原多意见回复29.3字；但绝对char-F1只有0.2554，**纯文本还远未达到可用的事实正确率**。没有RAG时模型只能凭预训练知识猜留出学校的具体经验，这是上限的重要来源。

### 2.3 旧回放 / 新回放保留探针（48条）

- old24：来自第一轮那1,600条训练文本的子集（v1、v2b都见过；v2a随机新文本几乎未见过）；
- fresh24：v2b新增的1,600条新文本子集（v1没见过；v2b见过）；
- **这是保留/覆盖诊断，不是held-out泛化**；old与fresh难度不同，不能跨组比，只能同一组内比模型。

| 模型 | old24 char-F1 | fresh24 char-F1 | 48条整体 char-F1 | 平均tokens(48) |
|---|---:|---:|---:|---:|
| v1 | 0.1710 | 0.2543 | 0.2127 | 16.3 |
| v2a | **0.2240** | **0.2880** | **0.2560** | 21.0 |
| v2b | 0.1967 | 0.2722 | 0.2344 | 19.9 |

v2a在这组“训练覆盖型”探针上反而最高；v2b高于v1但低于v2a。结合held-out240的结果，说明两类能力有取舍：**v2a对训练池覆盖更宽；v2b对未见问题的泛化更好**。最终推荐v2b，但若后续更重视已收集QA的回复覆盖，可把v2a作为备选 adapter（远端仍保留）。

### 2.4 残余退化模式统计（不公开原始样例）

**残余退化模式：** 全240条里出现“同一条输出含完全重复分句”的样本数：v1=18/240（7.5%），v2a=54/240（22.5%），v2b=27/240（11.25%）；v2b有2条触到96-token上限。v2b较v2a明显减少重复，但仍比v1多，不能宣称文本质量已完全恢复。

---

## 3. 合并权重与部署一致性

最终推荐 **v2b adapter** 合并为 BF16：

- 合并：`/workspace/schoolmm/outputs/merged_v2b_replay/`，**16个safetensors分片、1436个tensor、index唯一键1436、无缺失文件**；总计约59.58GB（`du` 56G，含tokenizer等总计59,581,798,930字节）。CPU合并用时 **260.2s**（4.34min），merge_info生成于 `2026-12-23 12:30:11 UTC`。
- SHA256：adapter_model `4ef308c5642f1770ac7d569c0609f4cd600e3ec48f2c6cb06c3ec2ac295ce20f`；index `6228a018755df6b4733ffa4a1588fc0fe3544d7f9889b2ff26d9ed0f10986e08`；merge_info `98882989e472d57f6677dea1fb377b8efa48aabb4fec34e7a0efaa46ccd34272`。
- **合并与adapter并非完全逐字相同（如实报告）**：
  - 同一官方77条：**75/77 parsed输出相同**；**全部多模态53/53相同**；差异只在2条长文本（BF16数值舍入改变了 greedy 后续token），其中一条adapter会重复到96-token上限，而merged提前在第32 token停止，质量反而更短。合并版文本24 char-F1 0.2559（adapter0.2511），整体0.7663（adapter0.7648），闭集准确率同为97.67%；merge后平均延迟更低（整体2.564s vs adapter3.385s；text24 3.604 vs5.287s，后者可能受重复停止差异和单次运行波动影响）。
  - 另13条smoke：12/13 parsed和tokens一致；**11/11多模态一致**；1条文本是adapter重复到96、merged32token停止。
  - 因此不能引用第一轮“13/13完全一致”到v2；此轮结论是**多模态完全一致、文本指标相当且合并版不差、绝大多数输出相同，少数长文本有BF16舍入差异**。生产上建议使用merged并监控重复输出。

---

## 4. 任务2：真实校园图文数据集调研结论

**检索（2026-12-23）：** GitHub Search API 多组关键词（campus dataset/image caption/captioning/multimodal/VQA/visual instruction/校园图文/高校图文等）＋ GitHub 仓库 tree/README 核验＋ Hugging Face Datasets API 搜索与元数据＋网页/论文检索。GitHub匿名搜索中途出现频次限流，未做需登录的 Code Search；结论是“截至可复现检索未发现符合要求的成熟数据集”，不是声称全网绝对不存在。

| 候选 | 是什么 | 许可/实测问题 | 能否用于本轮SFT |
|---|---|---|---|
| [Lost on Campus](https://github.com/dyfcalid/Lost-on-Campus)（4★, NeurIPS2026；HF 45.5GB卡片/当前文件约18.2GB） | 15个美国大学室外3DGS场景、50K+帧、6000英文导航空间诊断QA | 数据集卡CC-BY-4.0；代码仓库未标SPDX；**不发布普通原图**，需3DGS渲染(CUDA栈) | **否**：昇腾不能直接跑；域是空间导航非招生咨询；未来可作评测参考 |
| [nfu_building](https://huggingface.co/datasets/yuu1026/nfu_building)（HF only） | 10,901张台湾虎尾科技大学建筑图，繁体中文caption/description，594MB parquet | **实测只有19个不同caption、19个不同description**（一栋楼一条重复1,083次）；许可标 `llama3.2`，来源/授权存疑 | **否**：先解决版权；即便授权，描述多样性/缩略图(样例144×256)也弱 |
| [Hausung visual instruction](https://huggingface.co/datasets/kfkas/hausung_visual_instruction_dataset)（HF only） | 379条英文汉城大学校园QA | parquet 29KB；**image字段只是`data\\1 (1).JPG`路径字符串，图片未发布**；无license | **否**：没有图 |
| [ankurdangwar/ImageCaptions](https://github.com/ankurdangwar/ImageCaptions)（0★） | 自称校园双语caption项目 | 仓库仅`Captions.txt`+notebook，**无图片**，无license | **否** |
| [KunalLatkar/Image-Captioning-System](https://github.com/KunalLatkar/Image-Captioning-System)（0★） | 自称college campus自建数据训练 | 仓库仅notebook+README，**无数据/图**，无license | **否** |
| [GeoText-1652](https://github.com/MultimodalGeo/GeoText-1652)（122★, ECCV2024；HF license CC-BY-4.0） | 真实大学校园/建筑，无人机/卫星/地面，英文global caption+bbox-text，100K–1M图 | 真实且许可相对清晰，但任务为无人机地理定位/空间关系匹配 | **可用但领域不符**，本轮不混入；未来如需真实校园grounding可抽小比例 |
| [University-1652](https://github.com/layumi/University1652-Baseline)（711★, ACM MM2020） | 1652位置多视角校园建筑定位检索 | HF数据卡 **fair-noncommercial-research-license**；无自由文本问答 | **否**（非商用限制+任务不符） |
| [ITLP-Campus](https://github.com/OPR-Project/OpenPlaceRecognition)（74★） | 真实校园室内外RGB/LiDAR/语义mask/场景文本，place recognition | HF数据卡CC-BY-4.0，但大型传感器序列，非问答 | **否**（成本高任务不符） |
| [Edu-Eval](https://github.com/271213/Edu-Eval)（2★） | 3000+真实教育场景/75900样本教育多模态基准 | **CC BY-NC-ND 4.0**，禁止改编/衍生训练 | **否**（许可+非专门校园生活） |
| M2CS / VISTA-Campus / MCD等 | 多LiDAR/相机校园SLAM数据集 | 传感器/感知，无图文指令问答；多为机器人用途 | **否** |

**决定：** 本轮第二轮训练只用许可清晰的 SchoolMM/现有学校问答，未用上述外部数据。下一步最优先是**用户授权的真实校园照片 + 官方招生简章/PDF/截图**，或联系`nfu_building`作者与学校确认授权；Wikimedia Commons可按单文件CC-BY/CC-BY-SA筛选但需逐条署名/相同方式共享。详细检索记录、链接、实测输出在 [调研报告](campus_dataset_research.md)。

---

## 4.5 追加要求：与之前 Qwen4-35B 基座微调结果的对比评测

### 4.5.1 旧 Qwen4 的原始记录（只重用了旧评测报告，没有重跑旧模型）

旧产物在 `/workspace/eval_report/eval_report.json`（v1 BF16）、`/workspace/eval_report_gguf/eval_report.json`（v2 GGUF单轮）与 `/workspace/eval_acl/eval_acl.json`（v2 ACL 3-seed汇总）；汇总指标与重评结果保留在本文件中，逐条评测数据不公开。

| 旧 Qwen4 模型 | 口径 | char-F1 | ROUGE-L | BLEU | 备注 |
|---|---|---:|---:|---:|---|
| **v1 BF16 HF**（Qwen4-35B-A3B + SchoolDB LoRA v1 merged，HF/NPU） | 30题历史单轮；T=0.7，top_p=0.9，repeat_penalty=1.2，max128 | **0.2844** | **0.1889** | 0.0429 | char-F1/ROUGE取旧`05_evaluate.py`；P50≈11.28s；仅文本 |
| **v2 Q4_K_M GGUF**（Qwen4-35B-A3B + LoRA v2，llama.cpp/CPU，ACL 3 seeds） | 30题×3seeds=90次；T=0.7，top_p=0.9，repeat_penalty=1.2，n_predict160 | **0.2674 ± 0.0032** | **0.1744 ± 0.0153** | 0.0635 ± 0.0152 | P50≈7.69s；仅文本；量化/CPU，不等同BF16同卡 |

**旧口径的重要核查：**

- 旧 v1 BF16 的30题 = `random.seed(42); random.sample(processed_subset/val.jsonl, 30)`；我已精确重建并核对旧报告保存的前10条school/reference完全一致。
- 旧 v2 GGUF/ACL 的30题来自 `eval_acl.json` 的 seed42 rows。它与 v1 的30题**只有1题完全重合（同校同题同参考；学校名重合15/30）**；旧摘要把v1和v2并列属于历史记录，不能当作同题榜。
- 旧 char-F1 是去空白后按字符Counter的F1；旧 ROUGE-L 是原始字符difflib LCS。它和本报告主表“去标点空白后的char-F1”不是同一个归一化，因此以下对照**专门重算旧指标**，不把旧数字与0.2554直接混比。

### 4.5.2 同题重评：Muse v2b 在旧 Qwen4 的两套30题上

Muse v2b 用自己的原生prompt格式（`TEXT_SYSTEM` + 学校前缀，`reasoning_effort=low`），分别跑：

- **native greedy**：`max_new_tokens=96`，与本轮主评测一致；
- **old-style sampling**：`T=0.7, top_p=0.9, repetition_penalty=1.2, max_new_tokens=128, seed42`，尽量贴近旧v1 BF16采样协议，但仍是Muse自己的模板与BF16-NPU实现。

下表所有分数都用**旧Qwen指标函数**重新计算：

| 对照数据集 | 旧Qwen4记录 charF1 / ROUGE | Muse v2b native greedy charF1 / ROUGE | Muse v2b old-style sampling（单seed42）charF1 / ROUGE |
|---|---|---|---|
| **旧v1 BF16 的30题** | **0.2844 / 0.1889** | **0.2843 / 0.2161**（平均31.7tok，7.255s） | **0.2433 / 0.1542**（35.5tok，9.202s） |
| **旧v2 Q4的30题** | **0.2674 / 0.1744**（3seed均值） | **0.2702 / 0.2030**（24.0tok，5.462s） | **0.3152 / 0.2232**（32.6tok，8.463s） |

**结论（谨慎）：**

1. 按各自原生greedy，Muse v2b 在旧v1题集 char-F1几乎完全持平（−0.0001），ROUGE-L高0.0272；在旧v2题集 char-F1高0.0028，ROUGE-L高0.0286。**纯文本质量与旧Qwen4微调版大致同一档，没有出现Muse明显落后；也没有足够证据说显著超过。**
2. 用旧式采样时结果波动很大：Muse在旧v1题集反而低（0.2433 vs 0.2844），在旧v2题集高（0.3152 vs 0.2674）。这是单seed对照、n=30且模型prompt/采样随机性不同，**不能据此宣称Muse稳定胜过Qwen4**。native greedy的Muse在旧v2题集逐条对旧seed42：16胜12负2平，平均差+0.0017。
3. 旧 Qwen4 的两版权重是**纯文本**（无视觉/音频编码器），多模态任务对它不适用；Muse v2b第二轮的强项是同时保持多模态53条0.9975/97.67%。若最终部署需要纯文本精度，建议将旧Qwen4微调版作为**纯文本对照专家**继续做同机同prompt同解码的严谨评测，不要单凭这些跨协议数字替换；若要融合，可考虑按输入模态路由（多模态走Muse，纯文本路由到Qwen4或两者经RAG/重排）。
4. 旧记录的延迟（Qwen v1 HF/NPU 13.47s mean，v2 Q4 CPU 7.69s P50）与本轮 Muse NPU数值不属于同环境同模板的受控性能对比，这里不拿来做速度排名。 

所有结果汇总指标见本文件的「旧 Qwen4 同题对照」小节；逐条原始输出与旧报告仅保存在本地/云端私有归档，未纳入本仓库。

---

## 5. 限制、风险与下一步

1. **文本得分仍低**：heldout char-F1 0.2554，只能算相对v1改善，不是生产可用事实准确率。留出学校不在训练集，大多数具体经验模型无从知道；建议下一轮上RAG（先从经授权问答/官网检索证据）或在真实数据上训练，不能把本结果当作纯文本已解决。
2. **重复/长度控制**：v2b比v2a少很多重复，但仍27/240含完全重复分句、2条到96上限，且比v1多。可加 repetition penalty、长度/去重后处理或DPO；上线需监控退化。
3. **多模态保持但未泛化到真实照片**：多模态分数是自建卡片/表格/合成图表验证；没有真实校园照片，不能宣称真实场景有效。 
4. **评测为启发式**：char-F1/ROUGE/关键字，自助建77条与240条，两次结果基本一致但非公共榜；base文本240未测（96预算下base常无最终答案，不等于真实文本能力0）。
5. **合并数值差异**：merged v2b与adapter在2/77条长文本因BF16舍入不同，不保证逐字一致。推荐用merged时以实测指标为准。
6. **下一步建议**：①采集授权真实校园图文，做第三轮多模态；②给纯文本加RAG、事实校验与重复抑制；③在公开OCR/文档/教育榜单补测；④如果你希望保持原文本风格，可选v2a（覆盖探针更高）而非v2b（heldout更高）。

---

## 6. 产物、路径与复现

**最终推荐（v2b）：**
- LoRA：`/workspace/schoolmm/outputs/lora_v2b_replay/final_adapter/`（455MB，adapter_model 429MB）。本地归档副本 SHA256与远端一致 `4ef308c5…e20f`；所有模型权重均不随 Git 仓库分发。
- 合并 BF16：`/workspace/schoolmm/outputs/merged_v2b_replay/`。
- 训练数据：`/workspace/schoolmm/data/train_text_stage2b.jsonl`（3,200）、`train_text_large.jsonl`（52,618可用池）、`cache_stage2b/`。
- 训练日志：`/workspace/schoolmm/logs/train_v2b_full.log`；合并日志`merge_v2b_full.log`；评测日志`logs/eval_v2b_official.log`、`eval_v2b_text_all240.log`、`eval_merged_v2b_official.log`等。
- 对照模型：v1 adapter `/workspace/schoolmm/outputs/lora_v1/final_adapter/`（hash f40a…09a4）；v2a adapter `/workspace/schoolmm/outputs/lora_v2_text/final_adapter/`（hash 06c609…1a65）。

**证据归档：** 训练与评估原始数据、逐条预测、样例及工作簿不公开，仅保存在本地与云端私有工程归档；本文件只保留聚合指标与方法说明。实验日志包含非公开开发环境路径，未纳入 Git。真实校园数据调研副本见 [campus_dataset_research.md](campus_dataset_research.md)。

**复现（云端脚本在 `/workspace/schoolmm/scripts/`；Muse 分支的训练/评测脚本属于独立工程归档，未纳入本 Qwen4 仓库）：**
```bash
# v2b cache（如已存在可直接用）
python /workspace/schoolmm/scripts/build_stage2_text_cache.py   # 生成52,618文本池+600mm缓存
python /workspace/schoolmm/scripts/build_stage2b_cache.py       # 原1600+新1600，复用train_mm.pt
# v2b 训练（从v1 adapter继续，冻结vision）
python /workspace/schoolmm/scripts/train_schoolmm.py --cache /workspace/schoolmm/cache_stage2b \
  --out /workspace/schoolmm/outputs/lora_v2b_replay --mm-count 500 --text-count 3200 \
  --lora-r 16 --lora-alpha 32 --batch 2 --grad-accum 4 --epochs 1 --logging-steps 5 \
  --save-steps 100 --lr 3e-5 --max-memory-gib 32 --load-adapter /workspace/schoolmm/outputs/lora_v1/final_adapter --freeze-vision
# 同条件评测（base/v1/v2a/v2b同参数）
python /workspace/schoolmm/scripts/eval_schoolmm.py --model /workspace/models/Muse-Glimmer-1.5-30B \
  --adapter /workspace/schoolmm/outputs/lora_v2b_replay/final_adapter \
  --out-dir /workspace/schoolmm/outputs/eval/v2b_official --mm-per-task 5 --text-count 24 --max-new-tokens 96 --seed 20261223
python /workspace/schoolmm/scripts/eval_schoolmm.py --model /workspace/models/Muse-Glimmer-1.5-30B \
  --adapter /workspace/schoolmm/outputs/lora_v2b_replay/final_adapter --cache /workspace/schoolmm/cache \
  --out-dir /workspace/schoolmm/outputs/eval/v2b_text_all240 --skip-mm --text-count 240 --max-new-tokens 96 --seed 20261223
# 合并
python /workspace/schoolmm/scripts/merge_muse_adapter.py --base /workspace/models/Muse-Glimmer-1.5-30B \
  --adapter /workspace/schoolmm/outputs/lora_v2b_replay/final_adapter --out /workspace/schoolmm/outputs/merged_v2b_replay
```
加载v2b请使用 merged_v2b_replay 或 base + v2b final_adapter（不要误挂v1）。与第一轮相同，`max_memory={0:'32GiB',1:'32GiB','cpu':'8GiB'}`让模型分到两张卡。

## 7. 清理/资源记录

- 本轮只操作 `/workspace/schoolmm` 自己的产物；**未删除任何用户旧 GGUF/Qwen4 文件**。
- 为合并v2b，删除我们第一轮产生的 `merged_v1`（已由v2b取代，v1 adapter仍保留可重建）及v2b/v2a可删中间checkpoint；合并后 `/workspace` 可用 **30GB**（300G总量，91%已用）。
- 当前 `/workspace/schoolmm/outputs/` 保留 v1 adapter、v2a final_adapter、v2b final_adapter、merged_v2b_replay，以及评测目录；v2b training checkpoints已清，磁盘优先留给最终权重。
- 最终只读核验：无训练/评测/合并进程、两张NPU均无运行进程；`/workspace` 可用30GB；旧 `gguf_out` 由用户自己管理，未由我删除或改动（用户已自行删到约6.1GB）；`model_full` 37GB未动。


## Appendix: existing Qwen4 evaluation figures

The following four historical Qwen4 figures are already stored in docs/images and are surfaced here unchanged:

![quality](images/01_quality.png)
![school isolation](images/02_school_isolation.png)
![latency](images/03_latency.png)
![AB isolation](images/04_ab_isolation.png)
