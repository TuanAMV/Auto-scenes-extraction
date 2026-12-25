# 2026-12-23 · ASE 漫画工作台图像推理迁移

基于 `275fecf`。Qwen 与 Ming 共用固定的 ComfyUI 0.49.3，原随包的 ComfyUI 0.46.0 和 See-through 实现退役。模型检查按需安装引擎源码、comfy-aimdo 0.6.2 和 comfy-kitchen 0.2.44，保留下载包用于离线修复。ASE 自带 Python 只在图像推理子进程加载这些组件。上色直接采用模型输出，恢复输入尺寸和透明度。Ming Image 0.2 Design Layer 替换 LayerDiff3D 和 Marigold；旧结果仍可读。

已验证（Windows 版内置 Python 3.11.2，Torch 2.11 cu128，RTX 5090 D）：

- 「启动模型检查」安装 104,250,861 字节的引擎组件；引擎、Ming、Qwen 和相关适配器共 8 组通过完整校验。`python\python.exe -B -m unittest discover -s tests -v` 通过 4 项，包含缓存修复、上色、透明度、PSD 回读。
- 工作台原图 942 × 1014、Turbo 8、长边 640、种子 42。单图 `520fd922bafd45179c2cc1894f3d0a28` 和批量 `cafc4f9286594484a48dc658fd2b9716` 的导出均与恢复尺寸后的模型输出逐像素一致。
- Ming `00d2fdcec6ef40a5a2d40dd1246099a8`：376 × 940，512 档、两层、种子 12；引擎耗时 43.62 秒，PyTorch 峰值 21.61 GiB。读取 ZIP、中文图层名和两份 PSD，原像素版回合成与输入相同。未测 1024 档和 12 层的组合。
- 本机证据位于 `output/manga_studio/image_workflows/runs/`、`output/manga_studio/layers/runs/`。无头 Edge 检查了模型校验、描述行数验证、旧版 18 层下载和新版预览切换。


## 2026-12-25 · 角色分层同步

已验证：`7865` 漫画工作室的分层页使用五官、发丝、全身预设。角色标记独立于模型提示词，增加原生尺寸的左右部件、透明 ZIP、PSD、单层细拆入口与无需推理的角色校正。动画包 v1 按前景优先，`L/R` 对应画面左右。既有普通分层、原像素回合成与旧结果下载保留。

`test_layer_export.py` 两项通过：偏心眼睛、半透明边缘、连续图层、改签重新打包和 PSD 复读。无头 Chrome 经页面提交同一星澜原画，512 档、12 层、seed 42，耗时 76.28 s，峰值 21.64 GiB。首层为空，第二、三、四层实际是刘海、眉、整眼；按缩略图改签，重载、分层预览、细拆选图、下载再导入成功。两端 15 个部件包解压内容一致（SHA256 `ba78e42bc3e650ff17948c9062171d36ae47aeedcc3ed9657971d373d2f78bca`）。页面记录在 Cut_DetectScene 的 `out/manga-ming/parts-7865.png`；临时上传和推理任务已清理。分层质量依赖原图与提示词，发丝、全身仅验表单与绑定逻辑，未实跑这两套模型方案。


## 2026-12-25 · 逻辑手册接入

从首页和模块说明接入[漫画工作台第 9 节](../logic_explanation/manga-studio.html#layers)，补充方案选择、角色代码表、错层校正、单层细拆和部件 ZIP 交接。

已验证：Playwright 无头 Chrome 在 1440 / 390 px 检查 file:// 目录、锚点和页面宽度，键盘展开代码表。从手册进入 7865 分层页，核对预设 4 / 12 / 10 / 12 层。26 个代码与本项目 parts.py 的 ROLES 一致，四行示例通过 role_plan。核对本地文件、README 与实现及测试链接。

## 2026-12-25 · ASE 命名统一

已验证：漫画工作台 README 和逻辑手册的导出指引统一使用 ASE 木偶动画名称，从手册目录进入分层页后核对交接说明。
