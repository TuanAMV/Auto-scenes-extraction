# Manga Studio

本地漫画文件夹的多模态工作台：选择漫画文件夹或 Frame 输出文件夹后自动识别类型、读取清单，再做标签 / 文本 / 图片向量化、搜索和候选片单；支持 Frame 拆分、气泡遮罩和磁盘管理。

- **自动识别**：普通漫画文件夹作为“原图（整页漫画）”；带 `frames_manifest.json` 的 Frame 输出文件夹自动作为“Frame 拆分（裁出的格子）”。不再需要手动选择图片类型。
- 全部模型只使用 GPU，不提供 CPU 回退。

## 启动

双击发布根目录的 `启动漫画工作台.bat`，打开 <http://127.0.0.1:7865/manga-studio>。双击根目录的 `启动模型检查.bat` 打开独立的模型检查与下载工具。安装、显存与模型用途见[逻辑手册](../../logic_explanation/manga-studio.html)。

Qwen 和 Ming 使用同一套固定版 ComfyUI 0.49.3。首次安装或升级时在模型检查页勾选共用引擎和所需模型，点击「下载或修复」。推理子进程使用 ASE 自带 Python，离线加载 `models/ComfyUI-0.49.3/engine/`，不启动 ComfyUI 服务，不自动更新。

## 页面

- **参考图上色**：单图和批量均直接使用模型输出，恢复原图尺寸和透明度。
- **[Ming 分层](http://127.0.0.1:7865/manga-studio#layers)**：支持本地上传、搜索候选或工作流成图。默认 4 层，描述从前景写到背景，也可留空。支持下载原像素 PSD、模型补全 PSD、透明 PNG 和图层 ZIP。
- **[角色拆件](../../logic_explanation/manga-studio.html#layers)**（[导出与木偶交接](../../logic_explanation/manga-studio.html#handoff)）：选「五官细分」「发丝细分」或「全身拆件」，按图修改每行的 `角色代码 | 描述`，前景在前。只有描述会传给 Ming。在「模型补全」按缩略图校正角色，点「按所选角色生成部件」即可用原任务重新打包，无需推理。空层会列出；左右按画面标记，脸部中线处没有空隙的部件保留整层。「继续细拆」将所选透明图层作为下一次分层输入。
- **木偶部件 ZIP / 部件 PSD**：使用模型输出尺寸，保留透明边缘和对齐位置。ZIP 内 `parts.json` 按前景到背景列出贴图、角色、左右和 `[x,y,宽,高]`。在 ASE 木偶动画工作台点「Ming 拆图 → 导入漫画工作室部件 ZIP」，或调用 `import_parts(path)`。原像素 PSD 和模型补全 PSD 仍按输入原图尺寸导出。

- **Frame / Mask**：RT-DETRv4-X 只在“原图”上逐页检测 frame，按原图分组写出裁切图并注册为新的“Frame 拆分”图片类型；可同时检测 text，相关 crop 按 SHA1 去重。YOLO26s-seg 只处理 Frame 拆分结果，检测 balloon 并生成黑白/彩色遮罩 PNG + manifest。
- **向量化**：Haruka 标签、CLIP、EVIE、OmniEVIE；可展开参数面板设置 Haruka Provider/阈值、CLIP Batch/读图线程、EVIE/Omni 图像长边/维度。任务在独立进程运行，页面提供进度/日志/停止。
- **搜索**：先选择“漫画向量父文件夹”，自动检查 `<父文件夹>/<模型>` 索引并启用存在的模型；再按 Danbooru 标签（AND/OR）、文本、图片、图片+文本查询。Haruka 标签、CLIP 文本/图片二选一、EVIE 仅文本、OmniEVIE 文本/图片/图文；多源结果按权重融合（默认 RRF），可加入候选片单。
- **剧本提纯**：只读取 Frame 拆分输出的 `crops/<漫画文件夹名>/text/text_manifest.json` 和 text 裁切图；用 Hayai OCR（TensorRT FP16）逐块识别，按文字框比例和语言自动判断竖排右→左 / 横排左→右，输出每张原图对应文本和条数的 `script.json`。
- **存储**：磁盘统计、临时/任务日志/缓存清理、文件夹记录管理。

## 目录约定

```
output/manga_studio/
├── workspaces/<workspace_id>/       # 清单和索引状态
├── crops/<漫画文件夹名>/
│   ├── frames/                      # Frame 拆分输出 + frames_manifest.json
│   ├── text/                        # text 裁切输出 + text_manifest.json
│   ├── masks/                       # YOLO 遮罩输出 + mask manifest
│   └── script/                      # 剧本提纯 script.json
├── jobs/                            # 任务日志/状态
├── baskets/                         # 候选片单
└── exports/
indexes/<漫画文件夹名>/<模型>/      # 向量：vectors.lance；Haruka 标签：tags.json；source.json 记录来源
preset/manga_studio/                 # 参数预设
temp/manga_studio/
└── tmp/                             # 页面“清理临时文件”清空此目录
templates/tensorrt_cache/            # TensorRT engine 缓存（含 hayai_ocr）
```

- Frame / text / mask 三类裁切资产统一放在 `output/manga_studio/crops/<漫画文件夹名>/`，分别使用 `frames`、`text`、`masks` 子目录；默认父目录名就是输入的漫画文件夹名。
- 向量化写入 `indexes/<漫画文件夹名>/<模型>/vectors.lance`；Haruka 标签写 `tags.json`；`source.json` 记录对应数据集。Frame 拆分索引使用 `<漫画文件夹名>__frames`，避免覆盖原图索引。
- 搜索结果和候选抽屉直接显示原图；原图读取失败会显示错误。
- TensorRT engine 缓存位于 `templates/tensorrt_cache/`（Hayai OCR 在 `hayai_ocr/`），默认保留以加速下次运行。
- 剧本 JSON：`output/manga_studio/crops/<漫画文件夹名>/script/script.json`；每个原图含 `text_count`、`plain_text` 和按阅读顺序排列的 `texts`（`language` 为 ja/zh/ko/en/unknown）。

## 说明

- Haruka 是标签模型，标签命名与 Danbooru 一致；按类别阈值聚合。
- 快速初筛可用 CLIP。对于同时包含多个格子、角色和动作的整页漫画，EVIE 和 OmniEVIE 的检索精度通常更高，建索引和查询也更耗时。按文字描述找页面可用 EVIE，按参考图或图文组合找页面可用 OmniEVIE。
- EVIE/OmniEVIE 默认截断到 512 维；一次只加载一个检索模型，显存不足时串行运行。
- CLIP 的文本和图片查询互斥：同一次搜索只能保留一种，关闭 CLIP 后才能同时使用另一种。
- Frame 拆分只能在原图执行；YOLO Mask 只能在 Frame 拆分结果执行。
- 剧本提纯输入只接受 `output/manga_studio/crops/<漫画文件夹名>/text/` 下的 text 输出，不允许直接指定整页图片或任意文件夹。
