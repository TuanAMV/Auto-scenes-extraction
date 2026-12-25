# ASE 精简包 · 2026-12-25

基于 `09d9ea6` 开始制作，Windows x64，嵌入式 Python 3.11.2。[交付清单和下载地址](../deliverables/ase-lite/README.md)。原 `python.zip` 和完整环境仍保留在本地。

在仓库根目录用完整版解释器运行 `python\python.exe -B -X utf8 tools\build_lite.py`，构建工具按清单打包，排除本地权重、下载缓存、用户输出和按需安装的依赖。只有更换基准依赖版本时才先执行 `python\python.exe -B -X utf8 tools\lock_runtime.py`，审查新的下载来源、文件大小、SHA-256、安装记录摘要和分组，再构建、验收。下载和解压逻辑见 [runtime.py](../A_coreUtils/runtime.py) 与 [runtime_wheels.py](../A_coreUtils/runtime_wheels.py)。

- 走真实网页安装基础组件，修改同大小的文件后完整校验能发现异常，缓存修复成功。重新从最终 ZIP 解压到含中文与空格的新目录，离线安装基础组件、读取 28 项清单、选视频和 Ming 关联项、启动漫画工作台成功。
- 7 组 105 个 wheel 通过联网和复用本机缓存安装，完整校验全部通过。CUDA 可用，四个工具页面响应正常，实际加载 ComfyUI 的 Ming 和 Qwen 节点。视频使用 FG-CLIP2 上游实现做 CUDA FP16 文本推理，输出两条不同的 768 维单位向量。已校验本机 CLIP、FG-CLIP2、VideoJev、景别模型；已验证旧版 FG-CLIP2 不被覆盖。未从公网重复下载全部模型或跑全量推理。
- `python\python.exe -B -X utf8 -m unittest discover -s tests -v` 共 9 项通过。检查了 390 px 的手册布局与内部链接。按 `.gitattributes` 保持 BAT 为 CRLF，`git -c core.whitespace=cr-at-eol diff --check` 通过。
- 清理 `temp/ase-验收 1225` 和 `temp/runtime-wheels` 的本次可再生副本共 33,427 个文件，15,551,459,533 字节。预演清单保存在同级开发工程 `Cut_DetectScene/out/ase-lite/test-install-20261225.csv`，页面截图为 `Cut_DetectScene/out/ase-lite/model-check.png`。

## v1.4.1 发布验收

`tests/test_download_resume.py` 用真实 HTTP 服务模拟截断连接、镜像忽略 Range、返回 416、返回错误偏移或损坏文件。先复现 416 无法恢复和首个镜像丢弃断点，再修改 `model_download.py`。先尝试可续传来源，无可用来源时改为完整请求，仍严格检查分段位置、总长度与 SHA-256。发布仓库共 13 项测试通过。

FFmpeg 的 `latest` 归档字节已变化，改用上游 `autobuild-2026-11-30-12-45` 的固定 9.1 构建。归档与上游 `checksums.sha256` 一致，11 个解压文件的摘要沿用原清单。检查 194 个下载目标（包括 105 个 Python wheel）：193 个至少有一个来源响应正确的 HTTP 206 字节范围，ComfyUI 源码 ZIP 返回 200，需整文件重下。来源探测只验证可达性和范围响应，未全量下载所有模型。

用 `tools/build_lite.py` 重新打包，3,020 项 CRC 和程序源文件对照通过。从中文含空格的空目录启动嵌入式 Python，确认不能导入系统 NumPy。通过模型检查网页开始下载，在 NumPy 下载 655,360 字节后停止，退出服务再启动，观察到从同一偏移续传。6 个基础包安装完毕后，同大小改坏 NumPy 文件，完整校验从 1/1 变成 0/1，缓存修复后回到 1/1。FFmpeg 重新下载、解压和完整校验通过，实际编码 H.264 并用 ffprobe 读回。漫画页与发丝细分可用。检查截图和本机验证脚本在同级开发项目 `out/ase-lite/`。

在该解压目录复用 92 个已按清单验证的 wheel，其余通过网络获取。7 组 Python 依赖（105 个 wheel）、FFmpeg 与 ComfyUI 共 9/9 组通过完整校验。嵌入式环境实际运行 CUDA 张量操作，加载 ComfyUI 0.49.3 的 Ming 与 Qwen 节点；自动提纯和语义检索的首页均返回 HTTP 200。未重跑全量模型推理。Windows x64 发布 ZIP 的 SHA-256 与交付清单一致。

按上一版 v1.4.0 更正本次版本号。补充呆毛与下垂刘海同层的拆分，测试覆盖回钩重叠、左右镜像、软边回合成及相连发束不误切，发布仓库共 15 项通过。重建后校验 3,020 项 CRC，逐项比较仅 README、漫画工作台手册和 `A_coreUtils/layers/parts.py` 有变化。再次从中文含空格的新目录启动包内 Python 3.11.2，读取 7 组依赖成功。
