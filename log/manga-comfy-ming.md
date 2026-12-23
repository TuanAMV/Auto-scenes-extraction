# 2026-12-23 · ASE 漫画工作台图像推理迁移

基于 `275fecf`。Qwen 与 Ming 共用固定的 ComfyUI 0.49.3，原随包的 ComfyUI 0.46.0 和 See-through 实现退役。模型检查按需安装引擎源码、comfy-aimdo 0.6.2 和 comfy-kitchen 0.2.44，保留下载包用于离线修复。ASE 自带 Python 只在图像推理子进程加载这些组件。上色直接采用模型输出，恢复输入尺寸和透明度。Ming Image 0.2 Design Layer 替换 LayerDiff3D 和 Marigold；旧结果仍可读。

已验证（Windows 版内置 Python 3.11.2，Torch 2.11 cu128，RTX 5090 D）：

- 「启动模型检查」安装 104,250,861 字节的引擎组件；引擎、Ming、Qwen 和相关适配器共 8 组通过完整校验。`python\python.exe -B -m unittest discover -s tests -v` 通过 4 项，包含缓存修复、上色、透明度、PSD 回读。
- 工作台原图 942 × 1014、Turbo 8、长边 640、种子 42。单图 `520fd922bafd45179c2cc1894f3d0a28` 和批量 `cafc4f9286594484a48dc658fd2b9716` 的导出均与恢复尺寸后的模型输出逐像素一致。
- Ming `00d2fdcec6ef40a5a2d40dd1246099a8`：376 × 940，512 档、两层、种子 12；引擎耗时 43.62 秒，PyTorch 峰值 21.61 GiB。读取 ZIP、中文图层名和两份 PSD，原像素版回合成与输入相同。未测 1024 档和 12 层的组合。
- 本机证据位于 `output/manga_studio/image_workflows/runs/`、`output/manga_studio/layers/runs/`。无头 Edge 检查了模型校验、描述行数验证、旧版 18 层下载和新版预览切换。
