"""One offline inference job per process. No PromptServer, manager or custom nodes."""

import gc
import json
import math
import sys
import time
import traceback
import zipfile
from pathlib import Path

from A_coreUtils.comfy_studio import activate, gpu_slot
from A_coreUtils.manga_studio.model_registry import inventory, paths


def write_json(path, data):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows can deny a rename briefly while the status endpoint reads the old file.
    for attempt in range(5):
        try:
            part.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.025)


def release():
    from comfy import model_management as mm

    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(force=True)


def layer(job, out, report):
    import numpy as np
    import torch
    from comfy import sample, sd, utils
    from comfy_extras.nodes_ming import TextEncodeMingImageEdit
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux
    from comfy_extras.nodes_qwen import EmptyQwenImageLayeredLatentImage
    from nodes import ConditioningZeroOut
    from PIL import Image

    _, files = paths("ming_layer")
    dit, encoder, decoder = map(str, files)
    count, seed, size = job["layers"], job["seed"], job["size"]
    with Image.open(out / "input.png") as image:
        scale = size / math.sqrt(image.width * image.height)
        width, height = (max(16, round(x * scale / 16) * 16) for x in image.size)
        resized = image.convert("RGBA").resize(
            (width, height), Image.Resampling.LANCZOS
        )
    source = torch.from_numpy(np.array(resized)).unsqueeze(0).float() / 255
    report("编码图像与分层要求", 10)
    vae = sd.VAE(sd=utils.load_torch_file(decoder))
    clip = sd.load_clip(
        [encoder],
        clip_type=sd.CLIPType.LUMINA2,
        model_options={"initial_device": torch.device("cpu")},
    )
    (positive,) = TextEncodeMingImageEdit.execute(
        clip, job["prompt"], {"image_1": source}, vae
    ).result
    (negative,) = ConditioningZeroOut().zero_out(positive)
    del clip
    release()
    report("载入分层模型", 30)
    model = sd.load_diffusion_model(dit, model_options={"dtype": torch.bfloat16})
    (model,) = ModelSamplingFlux().patch(model, 1.15, 0.5, width, height)
    latent = EmptyQwenImageLayeredLatentImage.execute(width, height, count).result[0][
        "samples"
    ]
    samples = sample.sample(
        model,
        sample.prepare_noise(latent, seed),
        12,
        2.0,
        "euler",
        "simple",
        positive,
        negative,
        latent,
        seed=seed,
        callback=lambda i, *_: report(
            f"分离图层 · {i + 1} / 12", 34 + 40 * (i + 1) / 12
        ),
    )
    del model, positive, negative
    release()
    names = ["composite.png"] + [f"layer_{i:02}.png" for i in range(1, count + 1)]
    if samples.shape[2] != len(names):
        raise ValueError(f"图层数量异常：{samples.shape}")
    for i, name in enumerate(names):
        report(f"解码透明图层 · {i + 1} / {len(names)}", 75 + 11 * i / len(names))
        rgba = vae.decode(samples[:, :, i : i + 1]).reshape(-1, height, width, 4)
        if len(rgba) != 1 or not torch.isfinite(rgba).all():
            raise ValueError(f"图层 {i} 解码异常")
        pixels = (rgba[0].float().clamp(0, 1) * 255).round().byte().cpu().numpy()
        Image.fromarray(pixels).save(out / name)
    with zipfile.ZipFile(out / "layers.zip", "w") as bundle:
        for name in names:
            bundle.write(out / name, name)
    return {"files": names + ["layers.zip"], "width": width, "height": height}


def run(out):
    activate()
    start = time.monotonic()
    job = json.loads((out / "request.json").read_text("utf-8"))

    def report(stage, percent=4):
        print(stage, flush=True)
        write_json(out / "progress.json", {"stage": stage, "percent": percent})

    if job["kind"] != "layer":
        raise ValueError("此工作进程只支持 Ming 分层。")
    if not inventory("ming_layer")["ready"]:
        raise RuntimeError("本地权重未齐或大小不符，请完成下载")
    report("初始化推理引擎")
    import comfyui_version
    import torch
    from comfy import sd, utils  # noqa: F401

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("未找到支持 BF16 的 CUDA 设备")
    utils.PROGRESS_BAR_ENABLED = False
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(job["seed"])
    with torch.inference_mode():
        result = layer(job, out, report)
    torch.cuda.synchronize()
    result.update(
        elapsed=round(time.monotonic() - start, 2),
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        engine=comfyui_version.__version__,
        gpu=torch.cuda.get_device_name(),
        seed=job["seed"],
        kind=job["kind"],
    )
    write_json(out / "result.json", result)


def main():
    directory = Path(sys.argv[1]).resolve()
    try:
        with gpu_slot():
            run(directory)
    except Exception as exc:  # noqa: BLE001 - report the worker failure, then exit nonzero
        traceback.print_exc()
        write_json(
            directory / "error.json",
            {"error": f"{type(exc).__name__}: {str(exc)[:500]}"},
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
