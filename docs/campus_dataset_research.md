# 真实校园图文数据集调研（GitHub 重点，截至 2026-12-23）

## 结论先行

**没有找到可直接用于“中国学校招生/校园咨询”第二轮监督微调、许可清晰、图片与文字都真正随仓库分发的大规模中文真实校园图文指令数据集。**

- **GitHub 上**检索到的主要是：①机器人/自动驾驶/3DGS 校园采集数据（无图文问答）；②无人机/卫星校园地理定位数据（有图文但任务完全不同）；③个人图像描述课程项目（无图片、无许可证、仅几百条或只有 notebook）。
- **Hugging Face 上**找到两个“看起来像”的校园图文集，但实测都有硬伤：`nfu_building` 有1.09万张真实校园建筑图但只有 **19 条去重描述**、许可标成 `llama3.2`（来源/授权存疑）；`kfkas/hausung_visual_instruction_dataset` 的 `image` 列只是 Windows 路径字符串，**图片根本未随数据集发布**。
- **因此本轮不把上述数据强行混入训练**：用许可清晰的 SchoolMM 合成/现有数据做纯文本补强；真实校园部分建议走(1)自行采集/拍校园照片并同意授权、(2)取得学校官网/招生简章授权、(3)联系数据作者确认许可，再建第三轮。

---

## 重点候选对比表

| 名称 / 来源 | GitHub 是否存在 | 数据形态与规模 | 真实校园？ / 语言 | 许可 / 可再用性 | 对本任务的适配结论 |
|---|---|---|---|---|---|
| **Lost on Campus** · [GitHub dyfcalid/Lost-on-Campus](https://github.com/dyfcalid/Lost-on-Campus) · [HF](https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus) | 是，4★，NeurIPS 2026 | 15 个美国大学室外校园 3DGS 重建场景、50K+ 校准帧、6,000 道诊断性 VQA；HF仓库文件约18.2GB（压缩3DGS场景包；页面另显示约45.5GB总量，口径不同） | 真实校园（单一美国大学，室外） / 英文；**仓库只有相机位姿、点云、3DGS模型，没有直接可用的普通原图** | 数据集卡 CC-BY-4.0；GitHub 代码仓库未标 SPDX 许可；隐私说明：原始采集不发布、人脸/车牌模糊 | **不适合本轮SFT**：需先做3DGS渲染（README为CUDA扩展栈，不兼容当前昇腾直接跑）；QA是导航/空间推理，不是校园咨询；可作为未来空间推理评测参考 |
| **nfu_building** · [HF yuu1026/nfu_building](https://huggingface.co/datasets/yuu1026/nfu_building)（未找到GitHub源码仓库） | 否（HF only） | 10,901行，parquet 622MB；image(JPEG字节)+image_name+image_caption+description；台湾虎尾科技大学校园建筑，繁体中文；实测样例缩略图144×256；**去重后仅19个caption、19个description，最多一条重复1083次** | 真实校园建筑照片 / 繁体中文；描述是整栋楼重复说明，不是多图不重复的图文对 | `license: llama3.2`（明显不是常规数据许可，疑为元数据错误）；来源大概率学校公开网页，**缺明确再分发/训练授权** | **有潜力但不能用**：先联系作者/学校确认版权与许可；即使授权，19条描述+缩略图对30B模型的图文对齐增益有限；图片为建筑外观，不含宿舍/食堂/招生图表 |
| **Hausung Visual Instruction** · [HF kfkas/hausung_visual_instruction_dataset](https://huggingface.co/datasets/kfkas/hausung_visual_instruction_dataset)（未找到GitHub仓库） | 否（HF only） | 379条英文Q&A，parquet仅29KB；image字段是字符串 `data\1 (1).JPG` 之类的Windows相对路径；**图片不在数据集里**；tag仅modality:text | 问答关于韩国汉城大学真实校园地点，但图片需另外获取 | 未声明license；图片缺失 | **不可用**：没有图像无法做多模态；数量也小 |
| **ImageCaptions** · [GitHub ankurdangwar/ImageCaptions](https://github.com/ankurdangwar/ImageCaptions) | 是，0★，1.9MB | 只有`Captions.txt`(约193KB)和一个notebook；树里无任何图片文件；描述称campus images bilingual captions | 自称校园图说明，但无图片 | 无license；无数据卡 | **不可用**：无图片、无许可、仅个人项目 |
| **Image-Captioning-System** · [GitHub KunalLatkar/Image-Captioning-System](https://github.com/KunalLatkar/Image-Captioning-System) | 是，0★，1.8MB | 仓库仅有notebook和README；描述称自建college campus数据集训练CNN+LSTM，但**未随仓库发布图片/标注文件** | 自称真实校园 | 无license | **不可用**：不可复现、无数据 |
| **GeoText-1652** · [GitHub MultimodalGeo/GeoText-1652](https://github.com/MultimodalGeo/GeoText-1652) · [HF GeoText/GeoText-1652](https://huggingface.co/datasets/GeoText/GeoText-1652) | 是，122★，ECCV 2024 | HF规模标签100K<n<1M图像；含global description + bbox-text pairs；跨33 train/39 test大学，无人机、卫星和地面视角；下载通过Google Drive/HF | 真实大学校园及周边（多视角遥感） / 英文 | HF数据集卡 `cc-by-4.0`（代码仓库无SPDX）；原始论文数据条款需再读 | **可用但领域不符**：自然语言引导无人机定位/空间关系匹配，不是校园生活问答；英文/航拍占比较高；如果做通用真实校园视觉grounding可抽很小一部分，但本轮不优先 |
| **University-1652** · [GitHub layumi/University1652-Baseline](https://github.com/layumi/University1652-Baseline) · [HF layumi/university-1652](https://huggingface.co/datasets/layumi/university-1652) | 是，711★，ACM MM2020 | 1652个大学建筑位置的多视角ground/drone/satellite图像；定位/检索，不是自由文本VQA | 真实校园建筑 / 英文、类别/位置标签 | 仓库代码MIT；**HF数据卡 fair-noncommercial-research-license（非商用研究许可）** | **不采用**：非商用限制+任务不符+无丰富文字指令 |
| **ITLP-Campus** · [GitHub OPR-Project/OpenPlaceRecognition](https://github.com/OPR-Project/OpenPlaceRecognition) · [HF Indoor](https://huggingface.co/datasets/OPR-Project/ITLP-Campus-Indoor) / [Outdoor](https://huggingface.co/datasets/OPR-Project/ITLP-Campus-Outdoor) | 是，74★（代码Apache-2.0） | indoor文件约13k、outdoor约32k；同步RGB/ LiDAR/语义mask和场景文本描述，用于place recognition | 真实校园室内外 / 英文描述 | HF数据卡标 cc-by-4.0；但体积大、含传感器序列；代码许可≠数据许可需分别确认 | **不采用**：机器人定位场景，不是图文问答；读取/清洗成本高；可作未来多模态定位候选 |
| **M2CS** · [GitHub Zhaohuanfeng/M2CS](https://github.com/Zhaohuanfeng/M2CS) | 是 | 多异构LiDAR/立体相机校园动态SLAM与运动目标感知数据 | 真实校园道路 / 传感器，无问答 | 以仓库/论文为准（未核到明确可用于训练的自由许可） | **不采用**：非图文指令数据，格式无法直接用 |
| **Edu-Eval** · [GitHub 271213/Edu-Eval](https://github.com/271213/Edu-Eval) | 是，2★ | 3,000+真实教育场景、75,900标注样本的教育多模态基准（非专门校园建筑/生活） | 教育场景，**不一定是校园照片** | **CC BY-NC-ND 4.0**（禁止改编/衍生训练） | **不采用**：NC-ND排除了作为训练数据；任务/域不同 |
| **Wikimedia Commons / 官方招生材料**（非单一数据集） | — | 可按 `Category:Universities and colleges in China` 等+CC-BY/CC-BY-SA筛选真实校园照片；或获学校授权用官网/招生简章 | 真实、若筛选可中文 | 逐文件CC许可（需署名/相同方式共享）；官方材料需授权 | **推荐第三轮来源**：自行采集/官方授权最稳，可构造“校园导览问答/照片说明/官方招生图表”；注意肖像、车牌、版权 |

---

## 检索范围与证据

- **GitHub Search API**（2026-12-23）实际执行了多组仓库检索：`campus dataset image text`(2条)、`campus image caption`(9条)、`campus visual question answering dataset`(0)、`campus multimodal dataset`(1)、`campus VLM benchmark`(1)、`campus captioning dataset`(2)、`campus image description dataset`(1)、`campus VQA`(0)、`campus visual instruction tuning`(后因未认证搜索限流)等，并逐一对命中仓库查询 contents/tree/README。**没有命中大型中文校园图文指令数据集**；命中的多为0★个人项目、机器人采集、无人机定位或无关仓库。
- **Hugging Face Datasets API** 搜索 `campus`、`campus vqa`、`campus caption`、`campus scenes`、`university images`、`college images`、`校园`、`校园图文`、`教育 多模态` 等；并核验候选的数据卡、标签、文件列表、大小、真实字段。
- **网页/论文检索**：GitHub 仓库页面、HF dataset card、NeurIPS/ECCV/ACM论文页、文章等；关键词含“真实校园 图文 数据集”“Campus VLM benchmark”“campus visual question answering dataset GitHub”等。
- 对 `kfkas/hausung_visual_instruction_dataset` 实际下载并读取 parquet：379行，image列为路径字符串；
- 对 `yuu1026/nfu_building` 实际下载594MiB parquet并统计：10,901行，caption/description各19个不同值，样例实读图144×256；
- `Lost on Campus` HF卡与GitHub README实读：15场景、50K+帧、6000诊断QA、3DGS重建资产、CC-BY-4.0。

> GitHub 未认证 API 有搜索频次限制（探索中遇到403 rate limit），因此以上为“截至当前可复现检索”的结果，不宣称是宇宙全部；未进行需要登录的 GitHub Code Search。大型闭源/未公开数据集不在“开源可下载”范围。

## 第二轮微调采用的数据决定

1. **纯文本补强（任务1）**：从 `/workspace/processed_dataset/train_chatml.jsonl` 重新清洗出 **52,618条可用文本回放**（清洗规则同 SchoolMM）。先做了 v2a 探索（随机4,800新文本+500多模态），随后纠正为最终 v2b：**原第一轮1,600条文本全部保留 + 新1,600条不重叠文本 + 500条多模态回放**，从v1 adapter继续训练、冻结视觉塔LoRA、lr=3e-5。v2b在held-out文本240上char-F1 0.2217→0.2554，同时多模态53条保持0.9975。其余文本池可在后续继续续训。
2. **真实校园数据（任务2）**：本轮检出的候选均**不满足“许可清晰+真实+可直接训练”三项同时成立**，因此不把 `nfu_building`/`Hausung`/`Lost on Campus` 等纳入训练，避免版权/质量风险。下一轮建议用户提供/授权真实校园照片与官方招生资料，或联系数据作者获得书面许可后使用。
3. 学术上可用的真实校园多模态数据里，`GeoText-1652`（CC-BY-4.0）是最合规的候选，但为英文无人机/卫星定位，若未来需要“真实校园通用视觉grounding”可抽小比例，本轮不混入以免偏离校园咨询。

## 参考链接（可复核）

- Lost on Campus GitHub：<https://github.com/dyfcalid/Lost-on-Campus>；HF：<https://huggingface.co/datasets/lost-on-campus-project/lost-on-campus>
- nfu_building：<https://huggingface.co/datasets/yuu1026/nfu_building>
- Hausung：<https://huggingface.co/datasets/kfkas/hausung_visual_instruction_dataset>
- ImageCaptions：<https://github.com/ankurdangwar/ImageCaptions>
- Image-Captioning-System：<https://github.com/KunalLatkar/Image-Captioning-System>
- GeoText-1652：<https://github.com/MultimodalGeo/GeoText-1652>；<https://huggingface.co/datasets/GeoText/GeoText-1652>
- University-1652：<https://github.com/layumi/University1652-Baseline>；<https://huggingface.co/datasets/layumi/university-1652>
- OpenPlaceRecognition / ITLP：<https://github.com/OPR-Project/OpenPlaceRecognition>；<https://huggingface.co/datasets/OPR-Project/ITLP-Campus-Outdoor>
- M2CS：<https://github.com/Zhaohuanfeng/M2CS>
- Edu-Eval：<https://github.com/271213/Edu-Eval>
