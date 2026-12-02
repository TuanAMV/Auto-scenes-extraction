"""Run native-resolution anime denoising and 2x animation super-resolution locally."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
from ..manga_studio.model_registry import model_dir

BASE = model_dir("sr")
OUTPUT_LIMIT = 48_000_000


def process(image, scale=2, noise=0, method="anime"):
    if scale not in (1, 2) or noise not in (0, 1, 2) or (scale == 1 and noise == 0):
        raise ValueError("请选择 2× 超分或一个降噪强度。")
    if image.width * image.height * scale**2 > OUTPUT_LIMIT:
        raise ValueError("导出图超过 4800 万像素，请缩小输入或选择原尺寸降噪。")
    if method != "anime":
        raise ValueError("请选择有效的增强方式。")
    if noise:
        from .denoise import profiled

        image = profiled(image, noise / 2)
    if scale == 1:
        return image.copy()
    alpha = image.getchannel("A") if "A" in image.getbands() else None
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        inp = work / "source.png"
        image.convert("RGB").save(inp)
        stages = []
        if scale == 2:
            stages.append(
                (
                    "realesrgan",
                    "realesrgan-ncnn-vulkan.exe",
                    ["-m", "models", "-n", "realesr-animevideov3", "-s", "2"],
                )
            )
        for engine, name, flags in stages:
            exe = BASE / name
            if not exe.is_file():
                raise RuntimeError(
                    "请先运行 python -m A_coreUtils.image_workflows.install_sr 安装增强模型。"
                )
            out = work / (engine + ".png")
            result = subprocess.run(
                [str(exe), "-i", str(inp), "-o", str(out), "-t", "192", *flags],
                cwd=exe.parent,
                capture_output=True,
                timeout=240,
            )
            if result.returncode or not out.is_file():
                raise RuntimeError(
                    engine
                    + " 执行失败："
                    + result.stderr.decode(errors="replace")[-500:]
                )
            inp = out
        with Image.open(inp) as restored:
            final = restored.convert("RGB")
        if final.size != (image.width * scale, image.height * scale):
            raise RuntimeError("增强模型输出尺寸异常。")
        if alpha is not None:
            final.putalpha(
                alpha
                if alpha.size == final.size
                else alpha.resize(final.size, Image.Resampling.BICUBIC)
            )
        return final


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scale", type=int, choices=(1, 2), default=2)
    p.add_argument("--noise", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--method", choices=("anime",), default="anime")
    args = p.parse_args()
    with Image.open(args.image) as source:
        frame = ImageOps.exif_transpose(source)
        if "transparency" in frame.info:
            frame = frame.convert("RGBA")
        result = process(frame, args.scale, args.noise, args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
