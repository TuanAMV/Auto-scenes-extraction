# Vendored See-through common modules

Source: https://github.com/shitagaki-lab/see-through
Upstream commit: fc4440db7c076518e313f378e28b1504e9886a95
License: Apache-2.0 (see `LICENSE`)

Only the inference-side `common/modules/layerdiffuse`, `common/modules/marigold`
and `common/utils` modules needed by `SeeThroughLayerService` are copied here.
Import paths were rewritten from the generic top-level `modules.*` / `utils.*`
names to relative imports so they do not collide with other packages in this
environment. No model or algorithm code was changed. `cluster_inpaint_part`
defaults to OpenCV inpainting instead of requiring the optional LaMa annotator;
pass `inpaint='lama'` if the annotator package is installed.
