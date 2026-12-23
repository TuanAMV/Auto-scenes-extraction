"""Native Qwen 2.1 encoding, conditioning and sampling for manga repair."""

import time
import numpy as np
from PIL import Image
import torch
from A_coreUtils.comfy_studio import activate

activate()

from comfy import sd, sample, utils
import folder_paths
from comfy_extras.nodes_model_patch import (
    ModelPatchLoader,
    QwenImageDiffsynthControlnet,
)
from comfy_extras.nodes_qwen import QwenImage21Cache, TextEncodeQwenImage21
from .models import base_files, model_file, SPEED_FILES

# Published ManualSigmas from the two editing workflows in examples/qwen21_workflow.
SIGMAS = {
    "turbo8": [
        1,
        0.978453,
        0.95418,
        0.926626,
        0.89508,
        0.845148,
        0.704534,
        0.414568,
        0,
    ],
    "pruna6": [1, 0.961054, 0.918949, 0.769302, 0.545554, 0.222292, 0],
}


def tensor(image):
    return torch.from_numpy(np.array(image)).float().div_(255).unsqueeze(0)


def with_lora(model, path, weight=1.0):
    weights = utils.load_torch_file(str(path), safe_load=True)
    before = sum(map(len, model.patches.values()))
    patched, _ = sd.load_lora_for_models(model, None, weights, weight, 0.0)
    count = sum(map(len, patched.patches.values())) - before
    if not count:
        raise RuntimeError(f"No weights matched {path.name}")
    return patched, {"file": path.name, "weight": weight, "matched": count}


class QwenSampler:
    def __init__(self, speed):
        vae, dit, clip, control = base_files()
        self.vae = sd.VAE(sd=utils.load_torch_file(str(vae)))
        self.clip = sd.load_clip([str(clip)], clip_type=sd.CLIPType.QWEN_IMAGE)
        self.model = sd.load_diffusion_model(str(dit))
        self.speed = speed
        self.adapters = []
        if speed in SPEED_FILES:
            self.model, info = with_lora(self.model, model_file(speed))
            self.adapters.append(info)
        self.control_file = control
        self.control = None
        self.stages = []

    def draw(
        self,
        stage,
        guide,
        prompt,
        negative,
        seed,
        steps,
        mask=None,
        reference=None,
        ref_edge=0,
        kv="auto",
        palette_reference=None,
    ):
        start = time.perf_counter()
        model = self.model
        adapters = self.adapters.copy()
        images = {"image_1": tensor(reference)} if reference is not None else {}
        if palette_reference is not None:
            if stage != "color" or reference is None or mask is not None:
                raise ValueError(
                    "Color editing needs a target and a separate color reference"
                )
            images["image_2"] = tensor(palette_reference)
        pos, neg, _ = TextEncodeQwenImage21.execute(
            self.clip, prompt, negative, self.vae, ref_edge, images
        ).result
        if stage == "color":
            if palette_reference is None:
                raise ValueError("Missing color reference")
        elif stage in {"cutout", "denoise", "remove_lines"}:
            if reference is None:
                raise ValueError(
                    "Reference editing needs its source image as reference"
                )
        elif mask is None and stage != "generate":
            model, info = with_lora(model, model_file("outpaint"))
            adapters.append(info)
            if kv != "auto":
                device = "off" if kv == "off" else "auto"
                dtype = "int8" if kv == "int8" else "default"
                (model,) = QwenImage21Cache.execute(model, device, dtype).result
        elif mask is not None:
            if self.control is None:
                folder_paths.add_model_folder_path(
                    "model_patches", str(self.control_file.parent)
                )
                (self.control,) = ModelPatchLoader().load_model_patch(
                    self.control_file.name
                )
            (model,) = QwenImageDiffsynthControlnet().diffsynth_controlnet(
                model,
                self.control,
                self.vae,
                inpaint_image=tensor(guide),
                mask=tensor(mask),
                strength=1.0,
            )
        w, h = guide.size
        cfg = 1.5 if negative.strip() else 1.0
        schedule = SIGMAS.get(self.speed)
        if schedule is not None:
            steps = len(schedule) - 1
        latent = torch.zeros(1, 64, h // 16, w // 16)
        noise = sample.prepare_noise(latent, seed)
        torch.cuda.synchronize()
        sampling = time.perf_counter()
        result = sample.sample(
            model,
            noise,
            steps,
            cfg,
            "euler",
            "simple",
            pos,
            neg,
            latent,
            seed=seed,
            sigmas=torch.tensor(schedule, device=model.load_device)
            if schedule
            else None,
        )
        torch.cuda.synchronize()
        sample_time = time.perf_counter() - sampling
        decoded = self.vae.decode(result)[0].float().cpu()
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite Qwen decode")
        raw = Image.fromarray((decoded.clamp(0, 1) * 255).round().byte().numpy())
        self.stages.append(
            dict(
                stage=stage,
                prompt=prompt,
                negative=negative,
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler="euler",
                schedule=schedule or "simple",
                canvas=[w, h],
                reference=reference is not None,
                reference_count=len(images),
                reference_resolution=ref_edge if reference is not None else None,
                loras=adapters,
                kv_cache=kv,
                control="Fun Union inpaint" if mask is not None else None,
                sample_seconds=round(sample_time, 3),
                stage_seconds=round(time.perf_counter() - start, 3),
            )
        )
        return raw


def padded(im):
    w, h = im.size
    pads = [(0, (-h) % 32), (0, (-w) % 32)] + ([(0, 0)] if im.mode == "RGB" else [])
    return Image.fromarray(np.pad(np.asarray(im), pads, mode="edge"))


def opaque(im):
    rgba = im.convert("RGBA")
    paper = Image.new("RGB", im.size, "white")
    paper.paste(rgba, mask=rgba.getchannel("A"))
    return paper
