# ASE v1.4.1 · Auto-scenes-extraction

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)
![License](https://img.shields.io/badge/License-Apache%202.0-green)
![Search](https://img.shields.io/badge/Scene%20Search-CLIP%20%2B%20VideoJev-orange)
![FP](https://img.shields.io/badge/Precision-FP16%20Full--Link-blueviolet)

[下载 ASE Lite · Windows x64](https://github.com/TuanAMV/Auto-scenes-extraction/releases/download/v1.4.1/ASE-Lite-Windows-x64.zip) · [版本说明与校验值](https://github.com/TuanAMV/Auto-scenes-extraction/releases/tag/v1.4.1)

首次使用请下载 `ASE-Lite-Windows-x64.zip`，不要选 GitHub 自动生成的 Source code。解压到新的可写目录，双击 `启动模型检查.bat`，选择功能后点「下载或修复」。需要打开漫画界面时先装「基础图像与索引」。

Download the Windows x64 Lite ZIP, not the source archives. Extract to a new writable directory and run `启动模型检查.bat` to install the components you need.

## Runtime Versions

- Python: `3.11.2`
- torch: `2.11.0+cu128` (on demand)
- transformers: `5.14.1` (on demand)

---

## 中文版

### 项目简介

ASE 支持本地视频和漫画检索。视频可以按场景建索引，再按文本搜索并导出片段。用 Manga Studio 可以直接在整本漫画里找画面，也可以先拆格，再提取台词、编辑图片或导出分层 PSD。

### Manga Studio

双击 `启动漫画工作台.bat`，打开 `http://127.0.0.1:7865/manga-studio`，选择漫画图片文件夹。工作台会识别整页原图和已拆分的单格。

- **找画面。** 可给整页或单格建索引，把命中结果加入候选片单。Haruka 适合按标签筛选，CLIP 适合快速初筛。要在多格整页中找某个动作或局部细节，EVIE 和 OmniEVIE 通常比 CLIP 更准，建索引和查询也更慢。用文字描述查找可选 EVIE，用参考图或图文组合查找可选 OmniEVIE。
- **拆格与提取台词。** RT-DETR 从整页裁出分格和文字框。YOLO 可为单格里的对话气泡生成遮罩，Hayai OCR 可识别文字框，按阅读顺序将每页台词写入 `script.json`。
- **修图与导出分层。** Qwen 支持去效果线、遮罩修补、扩图和参考图上色。单图和批量上色直接采用模型输出，恢复原图尺寸和透明度。Ming Image 0.2 Design Layer 可自动分层或按描述拆成 2–12 层，支持透明 PNG、ZIP、原像素 PSD 和模型补全 PSD。

双击独立的 `启动模型检查.bat` 可按功能校验或下载模型与运行组件。只做拆格时，安装 RT-DETR 即可；视频抽帧和导出还需要 FFmpeg。各模型的用途和显存需求见[漫画工作台使用说明](logic_explanation/manga-studio.html)。

### 视频检索与自动提纯

- **视频向量化**：按场景抽帧并生成 Lance 向量索引（全链路 FP16）
- **文本检索**：单句自然语言查询，CLIP/FG-CLIP2 双模型支持
- **新标签模式（自动提纯）**：从 `logic_keywords.json` 自动生成 ~12,500 条 prompt，4 大类交叉搜索，交集过滤确保质量
- **VideoJev 标签验证与剥离**：用 VideoJev-4B 验证 CLIP 初筛标签，剔除假阳性，提升准确度
- **视频导出**：ffmpeg precision cut / copy 双模式导出命中片段

### 视频处理流程

```
视频输入 → 场景向量索引 (Lance, FP16)
    │
    ├→ text_search: 单句查询 → CLIP 召回 → (可选重排/去重) → 预览/导出
    │
    └→ 新标签模式: Prompt 缓存 → 4 类交叉搜索 → 交集过滤
                    → VideoJev 标签验证/剥离 → (景别分析) → 视频导出
```

### 入口文件

| 入口 | 用途 | 启动 |
|------|------|------|
| `manga_studio_app.py` | 漫画拆格、检索与图像工作流 | `启动漫画工作台.bat` |
| `pipeline_app.py` | 新标签模式 Web 界面（建索引 + 自动提纯搜索） | `启动自动提纯.bat` |
| `text_search.py` | 语义检索 Web 服务（交互式单句文搜） | `启动语义搜视频.bat` |
| `A_coreUtils/model_check_app.py` | 独立模型校验与镜像下载 | `启动模型检查.bat` |

程序实现位于 `A_coreUtils/`，网页资源位于 `templates/static/`。Qwen 和 Ming 共用固定的 ComfyUI 0.49.3 推理引擎，使用 ASE 自带的 Python 子进程离线运行，无需另开 ComfyUI 界面或服务，不自动更新。

### 逻辑文档 (HTML, 可直接浏览器打开)

[打开逻辑手册目录](logic_explanation/index.html) · [漫画工作台使用说明、模型差别和显存](logic_explanation/manga-studio.html) · [Ming 角色拆件、错层校正与木偶部件导出](logic_explanation/manga-studio.html#layers)

**ASE 精简版（Windows x64）**：只需将 `ASE-Lite-Windows-x64.zip` 解压到可写的空目录。已含主程序、嵌入式 Python 和下载工具，首次使用需要联网或备好缓存。已有完整环境请继续使用原来的启动脚本，精简包另放新目录。

双击 `启动模型检查.bat`，勾选要用的模型或组件，确认预计下载量，点「下载或修复」。精简版自动勾选关联依赖。只开漫画工作台选「基础图像与索引」（约 88 MiB）；要拆格选 RT-DETR，要分层选 Ming；视频检索选「视频提纯与语义搜索」和 FG-CLIP2 或 OpenAI CLIP。完成后重启对应工具。详见[精简版首次安装](logic_explanation/manga-studio.html#lite)。

「完整校验」比对 SHA-256。断网、停止或重启后，保留 `.part` 文件，重新勾选项目并点「下载或修复」。优先尝试支持断点续传的镜像；若来源均不支持，重下当前文件。已校验通过的文件会跳过。展开 Python 组件可查看每个包的下载地址和校验值，手动下载时保留文件名，放入 `models/.downloads/python/` 后点「下载或修复」。依赖安装到 `python/Lib/ase/`。安装完成后可清理已安装的 `.whl` 缓存，之后修复可能需要重新下载。不要删除 `python/Lib/ase/.ase/` 的安装记录。

- **首次使用或从旧版升级**：Qwen 图像工作流和 Ming 分层都要勾选「ComfyUI 0.49.3 · Qwen / Ming 共用引擎」（约 99.4 MiB）。引擎和两个 Windows 组件装在 `models/ComfyUI-0.49.3/`，只需安装一次。
- **Qwen**：沿用已有的 Qwen Image 2.1 权重和所选功能的 LoRA。上色不再把原稿墨线叠回模型结果。
- **Ming 分层**：另选「Ming Image 0.2 Design Layer · 图像分层」（约 29.87 GiB），替代旧版 See-through LayerDiff3D 和 Marigold。旧权重无需再次下载，已有分层结果仍可预览和下载。

| 文档 | 说明 |
|------|------|
| `logic_explanation/新标签模式执行流程图.html` | 新标签模式完整执行流程图 |
| `logic_explanation/自动提纯逻辑.html` | 自动提纯详细逻辑 |
| `logic_explanation/视频向量化逻辑.html` | 视频向量化全流程 |
| `logic_explanation/text_search执行逻辑.html` | text_search 执行逻辑 |
| `logic_explanation/logic_keywords.html` | logic_keywords.json 设计原理与结构 |

### `logic_keywords.json` 的作用

- **三级标签树**：大类（主体/动作/场景/情绪）→ 子类（生物/生物行为/物体/物理运动...）→ 孙类（男人/running/城市/horror...）
- **中英映射**：每个标签 `"中文": "english"`，自动生成中/英文 prompt
- **自动提纯模板**：每个大类有专用 prompt 模板，占位符从标签树动态解析
- **输出命名格式**：`{情绪}_{场景}_{主体}_{动作}_{起始帧}_{视频解析名}`
- **必有标签**：`["主体", "动作", "场景", "情绪"]` — 场景必须同时命中这 4 类才输出
- **VideoJev 验证 prompt**：每个大类有独立的中/英文验证句式
- **缓存失效**：文件变更自动触发 prompt 向量缓存重建

### 视频工具入口

| 子系统 | 入口 | 前端页面 | 用途 |
|------|------|------|------|
| 新标签模式流水线 | `pipeline_app.py` | `Pipeline_control.html` | 视频建索引 + 批量自动搜索导出 |
| 语义搜视频 | `text_search.py` | `Frame_text_search.html` | 交互式单句文搜视频，支持预览/导出 |

两者共享 `A_coreUtils/` 下的核心模块（嵌入模型、Lance 索引读写、视频处理、VideoJev 验证等），但运行时互相独立。

### 视频向量化流程

1. FFmpeg 按 `sample_interval` 间隔抽帧，**短边缩放**到 `output_resolution`（默认 256，1920×1080 → 456×256）
2. 双缓冲并行架构：I/O 线程池加载 + GPU 批量推理（`batch_size=512`）并行执行
3. **全链路 FP16**：模型推理 → Lance 存储 → 搜索加载，全程半精度，磁盘/显存减半
4. 计算相邻帧向量的余弦相似度，低于 `cosine_similarity_threshold` 处切分场景边界
5. 短场景（< `min_scene_length` 帧）合并到相邻最相似场景
6. 每个场景提取首/中/尾三帧特征，L2 归一化后写入 Lance 索引
7. 支持增量处理（`resume_processing`）：跳过已索引视频

支持的嵌入模型：CLIP（`openai-clip-vit-large-patch14`）、FG-CLIP2（`qihoo360-fg-clip2-base`），自动检测模型类型。

| 模型 | 短边缩放后 | 预处理 | 模型看到 |
|------|-----------|--------|---------|
| CLIP | 456×256 | Resize(224) → CenterCrop(224) | 224×224 中心区域 |
| FG-CLIP2 | 456×256 | Siglip2ImageProcessorFast 动态分块 | 456×256 完整画面 (28×16 patch) |

### 新标签模式（自动提纯）

**核心流程**：

1. **Prompt 生成**：从 `logic_keywords.json` 读取 4 大类模板，每类独立生成 prompt（约 12,500 条），非笛卡尔积
2. **Prompt 向量缓存**：CLIP/FG-CLIP2 编码 → FP16 向量 → Lance 缓存，MD5 哈希校验自动失效重建
3. **GPU 矩阵搜索**：`logit_scale(100) × prompts @ scenes.T` → 余弦相似度矩阵（按场景和 prompt 分批计算）
4. **每类取最高分**：按 category 分组，scene 的每类保留相似度最高的 prompt 及其标签
5. **交集过滤**：场景必须同时命中 4 个必有标签（主体/动作/场景/情绪），缺少任一类则丢弃
6. **VideoJev 标签验证与剥离**：
   - 抽帧 → VideoJev-4B 逐类判定标签 True/False
   - 匹配数 ≥ `min_matches` → 保留场景，**剥除判定为 False 的标签**（删除 `xxx_cn/_en`，重建 result_name，写回 LMDB）
   - 不足 → 删除场景
   - 可选美学评分复用同一帧的视觉特征，只为通过复核的场景打分。关闭时不提交美学问题。
7. **后处理**：向量去重（`vector_dedup_threshold`）→ 相邻合并（`adjacent_merge_frames`）→ 景别分析（`use_shot_analysis`）
8. **视频导出**：ffmpeg precision cut / copy 模式，命名格式从 `输出视频命名格式` 读取

**性能参数**：

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `fgclip2` 阈值 | 10 | FG-CLIP2 阈值需低于 CLIP（余弦相似度天然偏低） |
| `jev_rerank_min_matches` | 4 | VideoJev 最低匹配类别数 |
| `use_chinese` | False | 仅 FG-CLIP2 可用 |

### text_search 语义检索

独立的交互式文搜视频服务：

- 单句自然语言查询，多索引联合检索（要求同一嵌入模型）
- 可选 Jev-rerank 在命中帧上复核。通过阈值后按 CLIP 原分加上 50 倍的肯定答案概率排序。美学评分单独勾选和显示。
- 可选跨视频去重：OP/ED 优先保留规则 + 矩阵余弦相似度去重
- 帧预览（`/get_preview`）、片段预览（`/get_clip`）、批量导出（`/export_clips`）
- 模型热切换：切换模型时自动释放旧模型显存
- `start_frame_offset` / `end_frame_offset` 控制输出片段起止帧偏移

### 视频工具快速开始

1. 将所需模型放到 `models/` 目录下：
   - 嵌入模型（至少一个）：`openai-clip-vit-large-patch14` 或 `qihoo360-fg-clip2-base`
   - VideoJev 复核与美学评分模型：`models/MCG-NJU--VideoJev-4B/snapshots/master`
   - 景别分析模型：`aslakey_shot_scale`
   - 精简版选择视频组件时会关联 FFmpeg，安装到 `models/ffmpeg/bin/`。以上模型均可在「模型检查与下载」页选择。
2. 将待处理视频放入 `videos/` 目录（或在 Web UI 中指定路径）
3. 运行：
   - `启动自动提纯.bat` → 打开流水线界面，先建索引再执行新标签模式搜索
   - `启动语义搜视频.bat` → 打开语义检索界面，输入描述语句交互式搜索
4. 在 Web UI 中配置参数并执行任务
5. 导出结果默认保存到 `output/` 目录

> 两个 bat 脚本使用项目内嵌入式 Python（`python/python.exe`），无需额外安装 Python 环境。复制整个发布目录后可直接运行。自动提纯默认打开 http://127.0.0.1:5007 ，语义搜索为 http://127.0.0.1:5006 。两者仅监听本机。

---

## English

### Overview

ASE lets you search local videos and manga. Index video scenes, search by description and export matching clips. In Manga Studio, you can search a whole book, extract panels and dialogue, edit artwork and export layered PSD files.

### Manga Studio for local comics

Run `启动漫画工作台.bat`, open `http://127.0.0.1:7865/manga-studio` and select a folder of manga pages or previously extracted panels.

- **Find a scene.** Search pages or panels and collect matches in a shortlist. Use Haruka for tags and CLIP for a quick first pass. EVIE and OmniEVIE usually find details on busy, multi-panel pages more accurately than CLIP, but take longer to index and search. Use EVIE with a text description or OmniEVIE with a reference image and optional text.
- **Extract panels and dialogue.** RT-DETR crops panels and text regions from each page. YOLO creates speech balloon masks for individual panels. Hayai OCR reads the text crops and writes each page’s dialogue to `script.json` in reading order.
- **Edit and export artwork.** Qwen can remove motion lines, repair masked areas, extend a panel or color it from a reference image. Single and batch colorization use the model output without overlaying the original ink. Ming Image 0.2 Design Layer replaces the old two-model layer pipeline. It produces 2–12 transparent layers with optional descriptions, ZIP export and both source-pixel and generated PSD files.

Run `启动模型检查.bat` to verify or download the models and runtime components for your task. Panel detection needs only RT-DETR; video extraction and export also need FFmpeg. See the [Manga Studio guide (Chinese)](logic_explanation/manga-studio.html) for model choices and VRAM requirements.

### Video Search and Auto-purify

- Scene vector indexing from videos (full-link FP16)
- Text-to-scene retrieval (CLIP / FG-CLIP2)
- New Label Mode (auto-purify): ~12,500 auto-generated prompts, 4-category cross-search with intersection filtering
- VideoJev label verification & stripping: VLM validates CLIP labels, removes false positives
- Clip export with frame-range control

### Main Entry Points

| Entry | Purpose | Launch |
|------|------|------|
| `manga_studio_app.py` | Manga panel extraction, retrieval and image editing | `启动漫画工作台.bat` |
| `A_coreUtils/model_check_app.py` | Verify and download manga models and runtime components | `启动模型检查.bat` |
| `pipeline_app.py` | New Label Mode pipeline (indexing + auto search & export) | `启动自动提纯.bat` |
| `text_search.py` | Semantic search service (interactive text-to-video) | `启动语义搜视频.bat` |

For **ASE Lite**, extract `ASE-Lite-Windows-x64.zip` into a new writable folder, run `启动模型检查.bat`, select your features and click `下载或修复`. The app selects shared dependencies automatically. Close other ASE tools before installing and relaunch them afterwards. No system Python is required.

For Qwen or Ming, run `启动模型检查.bat` and select the shared **ComfyUI 0.49.3** runtime (99.4 MiB) plus the required weights. The runtime includes two pinned Windows binary packages and runs offline in a child process, with no ComfyUI server, GUI or automatic updates. Existing Qwen weights remain usable. For layers, select **Ming Image 0.2 Design Layer** (29.87 GiB).

### Deep-Dive Docs (HTML, open in browser)

[Open the handbook index](logic_explanation/index.html) · [Ming layer plans, role correction and puppet export (Chinese)](logic_explanation/manga-studio.html#layers)

| Document | Description |
|------|------|
| `logic_explanation/新标签模式执行流程图.html` | New Label Mode full flowchart |
| `logic_explanation/自动提纯逻辑.html` | Auto-purify detailed logic |
| `logic_explanation/视频向量化逻辑.html` | Video vectorization pipeline |
| `logic_explanation/text_search执行逻辑.html` | text_search execution logic |
| `logic_explanation/logic_keywords.html` | logic_keywords.json design |

---

## Acknowledgements

Thanks to all contributors to this project.

Core contributors:

- @彩绘的图案丶 [Bilibili](https://space.bilibili.com/4854520) | [YouTube](https://www.youtube.com/@TuanAMV)

Special thanks:

- @QQ346713889

Primary upstream projects used:

- CLIP: https://github.com/openai/CLIP
- VideoJev: https://huggingface.co/ZhuYuhan/VideoJev-4B
- FG-CLIP: https://github.com/360CVGroup/FG-CLIP
- FFmpeg: https://github.com/FFmpeg/FFmpeg
- aslakey/shot_scale: https://huggingface.co/aslakey/shot_scale

## License

Project source code is licensed under Apache License 2.0. See `licenses/LICENSE`.

## Third-Party Components

This repository includes third-party software, model files, and binaries with their own licenses and terms.

See:

- `licenses/THIRD_PARTY_LICENSES.md`
- `licenses/NOTICE`

Important:

- `models/ffmpeg` is a GPLv3 build. If you redistribute this project with that binary, GPL obligations apply to the redistributed package.
- Model directories under `models/` may have separate terms from the project source code license. Review each model directory before redistribution.
