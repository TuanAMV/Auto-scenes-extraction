import { clearCanvas, presentCanvas } from "./graph_canvas.js";
import { layerCandidateButton } from "./layer_candidate.js";
import {
  el,
  note,
  action,
  field,
  promptInput,
  select,
  file,
  node,
  row,
  footer,
  link,
  form,
  response,
  comparisonExamples,
} from "./image_controls.js";
const base = "/api/manga/image";
const groups = {
  repair: "图片修复",
  colorize: "上色",
  cutout: "抠图",
  enhance: "超分降噪",
  generate: "自由生图",
  compose: "自由组装",
  batch: "批量处理",
};
const builderGroups = ["generate", "compose", "batch"];
let transfer = null;
const tasks = {
  clean: "遮罩补图",
  head: "补全头顶",
  both: "补图并补全头顶",
  scene: "四向扩图",
  lines: "去速度线 / 聚焦线",
  descreen: "去人物半调网点",
  colorize: "参考图上色",
  cutout: "主体抠图",
  enhance: "超分降噪",
};
const defaults = {
  edge: 896,
  speed: "turbo8",
  seed: 42,
  steps: 40,
  ratio: 32,
  top: 20,
  bottom: 0,
  left: 0,
  right: 0,
  screen_pattern: "periodic",
  screen_size: "medium",
  screen_strength: 0.95,
  method: "profile",
  scale: 1,
  strength: 0.75,
  chroma: 1,
  lora_weight: 1,
  reference: "visible",
  kv: "auto",
  workflow: "split",
  cut_original: true,
  edge_restore: false,
  edge_noise: 0,
  full_bleed: false,
};
const state = {
  group: "repair",
  repairTask: "clean",
  src: null,
  masks: {},
  ref: null,
  options: {},
  kind: "brush",
  brush: 18,
  results: {},
  pending: null,
  inputTicket: 0,
  request: 0,
};
let workspace,
  showJob,
  frameSet,
  library = null;
const frameLists = new Map();
const $ = (id) => document.getElementById(id);
const task = () => (state.group === "repair" ? state.repairTask : state.group);
const opts = () => (state.options[task()] ||= {
  ...defaults, steps: ({scene: 25, cutout: 30})[task()] ?? defaults.steps,
});
const maskKey = () => (task() === "descreen" ? "descreen" : "repair");
const usesMask = () => ["descreen", "clean", "both"].includes(task());
const displayed = new Set();
function option(parent, k, label, items, rebuild = false) {
  displayed.add(k);
  return select(parent, label, items, opts()[k], (v) => {
    opts()[k] = typeof defaults[k] === "number" ? Number(v) : v;
    if (rebuild) render();
  });
}
function number(parent, k, label, min, max, step = 1) {
  displayed.add(k);
  const c = el("input");
  Object.assign(c, { type: "number", min, max, step, value: opts()[k] });
  c.oninput = () => {
    opts()[k] = c.value === "" ? NaN : c.valueAsNumber;
  };
  return field(parent, label, c);
}
function prompt(parent, k, label) {
  displayed.add(k);
  const c = promptInput(task(), k, opts()[k] || "");
  c.oninput = () => (opts()[k] = c.value);
  field(parent, label, c);
}
function toggle(parent, k, label, rebuild = false) {
  displayed.add(k);
  const c = el("input");
  c.type = "checkbox";
  c.checked = opts()[k];
  c.onchange = () => {
    opts()[k] = c.checked;
    if (rebuild) render();
  };
  field(parent, label, c);
}
function canvas(size) {
  const c = el("canvas");
  [c.width, c.height] = size;
  return c;
}
function layer() {
  if (!state.src) return null;
  return (state.masks[maskKey()] ||= canvas(state.src.size));
}
async function readMask(blob, src, tag, useAlpha = false) {
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== src.size[0] || bitmap.height !== src.size[1])
      throw Error("遮罩尺寸必须与原图一致。");
    const c = canvas(src.size),
      ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const pix = ctx.getImageData(0, 0, c.width, c.height);
    for (let i = 0; i < pix.data.length; i += 4) {
      const on = (useAlpha || pix.data[i] >= 128) && pix.data[i + 3] >= 128;
      pix.data[i] = pix.data[i + 1] = pix.data[i + 2] = 255;
      pix.data[i + 3] = on ? 255 : 0;
    }
    ctx.putImageData(pix, 0, 0);
    if (state.src === src) state.masks[tag] = c;
  } finally {
    bitmap.close();
  }
}
function maskBlob() {
  const ink = layer(),
    c = canvas(state.src.size),
    ctx = c.getContext("2d");
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(ink, 0, 0);
  return new Promise((resolve) => c.toBlob(resolve, "image/png"));
}
async function input(values) {
  const ticket = ++state.inputTicket;
  note("正在读取原图和对应遮罩…");
  const src = await (
    await response(
      base + "/input",
      form({ workspace: workspace?.id, ...values }),
    )
  ).json();
  if (ticket !== state.inputTicket) return;
  state.src = src;
  state.masks = {};
  state.results = {};
  state.kind = "brush";
  state.request++;
  for (const o of Object.values(state.options)) {
    o.sample = o.swatch = o.point = null;
  }
  if (src.existing_mask) {
    await readMask(
      await (
        await response(base + "/asset/" + src.key + "/frame_mask.png")
      ).blob(),
      src,
      "repair",
    );
  }
  if (ticket !== state.inputTicket) return;
  render();
  note(
    src.existing_mask
      ? "已载入 Frame 和已有气泡遮罩，可直接补图或修正选区。"
      : "已载入原图。",
  );
}
async function suggest(mode) {
  if (!state.src) throw Error("请先载入原图。");
  const src = state.src,
    tag = maskKey(),
    ticket = ++state.request;
  note("正在生成候选遮罩…");
  const blob = await (
    await response(
      base + "/mask/" + src.key,
      form({
        mode,
      }),
    )
  ).blob();
  if (ticket !== state.request || src !== state.src) return;
  await readMask(blob, src, tag);
  render();
  note("请核对叠加选区，擦掉误选的发丝、文字或衣褶后再运行。");
}
function preview(parent) {
  if (!state.src) return;
  const src = state.src,
    wrap = el("div", null, "iw-canvas"),
    im = el("img");
  im.src = base + "/asset/" + src.key + "/source.png";
  im.alt = "输入原图";
  wrap.append(im);
  parent.append(wrap);
  const ink = usesMask() ? layer() : canvas(src.size);
  ink.className = "ink";
  wrap.append(ink);
  const marks = canvas(src.size);
  marks.className = "marks";
  wrap.append(marks);
  const ctx = ink.getContext("2d"),
    coords = (e) => {
      const b = ink.getBoundingClientRect();
      return [
        Math.max(
          0,
          Math.min(
            ink.width - 1,
            Math.floor(((e.clientX - b.left) * ink.width) / b.width),
          ),
        ),
        Math.max(
          0,
          Math.min(
            ink.height - 1,
            Math.floor(((e.clientY - b.top) * ink.height) / b.height),
          ),
        ),
      ];
    };
  let start, last;
  function guides(rect) {
    const g = marks.getContext("2d");
    g.clearRect(0, 0, marks.width, marks.height);
    g.strokeStyle = "#f47e22";
    g.lineWidth = Math.max(2, marks.width / 250);
    for (const r of [opts().swatch, opts().sample, rect])
      if (r) g.strokeRect(r[0], r[1], r[2] - r[0], r[3] - r[1]);
    if (opts().point) {
      const [x, y] = opts().point;
      g.beginPath();
      g.arc(x, y, g.lineWidth * 2, 0, Math.PI * 2);
      g.stroke();
    }
  }
  function stroke(p, q) {
    ctx.save();
    ctx.globalCompositeOperation =
      state.kind === "erase" ? "destination-out" : "source-over";
    ctx.lineCap = "round";
    ctx.strokeStyle = ctx.fillStyle = "white";
    ctx.lineWidth = state.brush;
    ctx.beginPath();
    ctx.moveTo(...p);
    ctx.lineTo(...q);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(...q, state.brush / 2, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }
  const rect = (p, q) => [
    Math.min(p[0], q[0]),
    Math.min(p[1], q[1]),
    Math.max(p[0], q[0]) + 1,
    Math.max(p[1], q[1]) + 1,
  ];
  ink.onpointerdown = (e) => {
    if (
      ![
        "brush",
        "erase",
        "sample",
        "swatch",
        "point",
        "rectangle",
      ].includes(state.kind)
    )
      return;
    ink.setPointerCapture(e.pointerId);
    start = last = coords(e);
    if (state.kind === "point") {
      opts().point = start;
      guides();
    } else if (["brush", "erase"].includes(state.kind) && usesMask())
      stroke(start, start);
  };
  ink.onpointermove = (e) => {
    if (!start) return;
    const p = coords(e);
    if (["sample", "swatch", "rectangle"].includes(state.kind))
      guides(rect(start, p));
    else if (usesMask() && ["brush", "erase"].includes(state.kind))
      stroke(last, p);
    last = p;
  };
  ink.onpointerup = (e) => {
    if (start && state.kind === "rectangle") {
      const [l, t, r, b] = rect(start, coords(e));
      ctx.fillStyle = "white";
      ctx.fillRect(l, t, r - l, b - t);
      guides();
    } else if (start && ["sample", "swatch"].includes(state.kind)) {
      opts()[state.kind] = rect(start, coords(e));
      guides();
      note("已记录原图选区。");
    }
    start = last = null;
  };
  ink.onpointercancel = () => {
    start = last = null;
  };
  guides();
}
function inputNode() {
  const n = node("输入原图");
  file(n, "本地图片", (f) => input({ file: f }));
  action(row(n), "载入漫画示例", () => input({ example: 1 }));
  const local = (workspace?.datasets || []).filter((x) => x.type === "frames");
  const sets =
    library ??
    local.map((d) => ({
      workspace: workspace.id,
      dataset: d.dataset_id,
      label: d.label,
    }));
  action(row(n), "选择已有 Frame 数据集", async () => {
    library = (await (await response(base + "/frame-sets")).json()).entries;
    if (library.length) await loadFrames(library[0]);
    else {
      render();
      note("当前还没有 Frame 数据集，可以上传图片或先在拆分页生成 Frame。");
    }
  });
  async function loadFrames(d) {
    const k = d.workspace + "/" + d.dataset;
    if (!frameLists.has(k)) {
      const data = await (await response(base + "/frames/" + k)).json();
      frameLists.set(k, data.images);
    }
    frameSet = k;
    render();
  }
  if (sets.length) {
    const id = (d) => d.workspace + "/" + d.dataset;
    const set = sets.find((d) => id(d) === frameSet) || sets[0];
    select(
      n,
      "Frame 数据集",
      Object.fromEntries(sets.map((d) => [id(d), d.label])),
      id(set),
      (v) =>
        loadFrames(sets.find((d) => id(d) === v)).catch((e) => note(e.message)),
    );
    const frames =
      frameLists.get(id(set)) ||
      local.find((d) => d.dataset_id === set.dataset)?.images ||
      [];
    if (frames.length) {
      const sel = select(
        n,
        "分镜",
        Object.fromEntries(frames.map((x) => [x.id, x.rel_path])),
        frames[0].id,
        () => {},
      );
      action(row(n), "读取所选 Frame", () =>
        input({
          workspace: set.workspace,
          dataset: set.dataset,
          frame: sel.value,
        }),
      );
    }
  }
  if (state.src) n.append(el("p", state.src.size.join(" × ") + " px", "hint"));
  if (state.src) {
    const original = el("img", null, "iw-preview");
    original.src = base + "/asset/" + state.src.key + "/source.png";
    original.alt = "原图对照";
    n.append(original);
  }
}
function maskNode() {
  const n = node(
    { descreen: "人物选区", lines: "效果线遮罩" }[task()] || "修补遮罩",
  );
  if (!state.src) {
    n.append(el("p", "先载入原图。", "hint"));
    return;
  }
  if (task() === "descreen") {
    const src = state.src,
      buttons = row(n);
    n.append(
      el(
        "p",
        "涂选有网点的皮肤或衣服。也可以导入人物遮罩，或选中全图。",
        "hint",
      ),
    );
    action(buttons, "选中全图", () => {
      const ctx = layer().getContext("2d");
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, ...src.size);
    });
    const last = state.results.cutout;
    const loadArea = async (url, alpha) => {
      await readMask(
        await (await response(url)).blob(),
        src,
        "descreen",
        alpha,
      );
      if (state.src === src) render();
    };
    if (last?.src === src.key)
      action(buttons, "使用本图抠图遮罩", () =>
        loadArea(base + "/result/" + last.run + "/alpha.png", false),
      );
    if (src.has_alpha)
      action(buttons, "选中原图不透明部分", () =>
        loadArea(base + "/asset/" + src.key + "/source.png", true),
      );
  } else action(row(n), "自动描出气泡", () => suggest("balloon"));
  const tools = row(n);
  select(
    tools,
    "画具",
    {
      ...(task() === "descreen" ? { rectangle: "矩形选区" } : {}),
      brush: "画笔",
      erase: "橡皮",
      ...(["clean", "both"].includes(task())
        ? { swatch: "框选原图布样", point: "点击遮罩内续花位置" }
        : {}),
    },
    state.kind,
    (v) => (state.kind = v),
  );
  const brush = el("input");
  brush.type = "range";
  brush.min = 1;
  brush.max = 120;
  brush.value = state.brush;
  brush.oninput = () => (state.brush = Number(brush.value));
  field(tools, "笔径", brush);
  action(tools, "清空遮罩", () => {
    layer()
      .getContext("2d")
      .clearRect(0, 0, ...state.src.size);
    note("遮罩已清空。");
  });
  if (opts().swatch || opts().point)
    action(tools, "取消布样", () => {
      opts().swatch = opts().point = null;
      render();
    });
  file(n, "导入黑白遮罩", async (f) => {
    await readMask(f, state.src, maskKey());
    render();
  });
  action(row(n), "生成并下载黑白遮罩", async () => {
    const url = URL.createObjectURL(await maskBlob()),
      a = el("a");
    a.href = url;
    a.download = "mask.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  preview(n);
}
function qwenFields(n) {
  option(
    n,
    "speed",
    "采样",
    { turbo8: "Turbo · 8 步", pruna6: "Pruna · 6 步", standard: "标准" },
    true,
  );
  option(n, "edge", "推理长边", {
    0: "原设置",
    640: "640 px",
    896: "896 px",
    1280: "1280 px",
  });
  number(n, "seed", "种子", 0, 4294967295);
  if (opts().speed === "standard")
    number(n, "steps", "采样步数", 1, 60);
  prompt(n, "prompt", "附加提示词");
  if (opts().speed === "standard")
    prompt(n, "negative", "负面提示词");
}
function settings() {
  const n = node(task() === "enhance" ? "降噪与放大" : tasks[task()]);
  if (task() === "descreen") {
    option(n, "screen_pattern", "网点类型", {
      periodic: "规则网点 / 斜排线网",
      grain: "不规则砂目 / 颗粒",
    });
    option(n, "screen_size", "网点尺度", {
      fine: "细",
      medium: "中",
      coarse: "粗",
    });
    number(n, "screen_strength", "去网强度（0–1）", 0, 1, 0.05);
    return;
  }
  if (task() === "enhance") {
    comparisonExamples(n);
    option(
      n,
      "method",
      "降噪方式",
      {
        profile: "平坦区采样",
        qwen: "Qwen 2.1 直接降噪",
        restore: "Qwen 2.1 + Restore LoRA",
        none: "关闭降噪",
      },
      true,
    );
    option(n, "scale", "输出大小", { 1: "原尺寸", 2: "Real-ESRGAN 动画 2×" });
    if (opts().method !== "none")
      number(n, "strength", "降噪强度（0–1）", 0, 1, 0.05);
    if (opts().method === "profile") {
      number(n, "chroma", "色度强度倍数", 0, 2, 0.1);
      const r = row(n);
      action(r, "框选平坦采样区", () => {
        state.kind = "sample";
        note("在下方原图拖出一块无纹理的区域。");
      });
      action(r, "自动采样", () => {
        opts().sample = null;
        state.kind = "none";
        render();
      });
      preview(n);
    }
    if (["qwen", "restore"].includes(opts().method)) {
      if (opts().method === "restore")
        number(n, "lora_weight", "Restore LoRA 权重", 0, 1.5, 0.05);
      qwenFields(n);
    }
    return;
  }
  if (task() === "lines") {
    n.append(el("p", "Qwen 会直接识别整张图中的速度线、聚焦线和文字，不需要绘制遮罩。人物附近的线也可能被识别，建议先少量试跑并检查结果。", "hint"));
    qwenFields(n);
    return;
  }
  if (task() === "colorize") {
    file(n, "角色配色参考图", (f) => {
      state.ref = f;
      render();
    });
    if (state.ref) n.append(el("small", state.ref.name));
  }
  if (task() === "cutout") toggle(n, "cut_original", "透明边缘使用原图颜色");
  if (["clean", "both", "head"].includes(task())) {
    option(
      n,
      "workflow",
      "补画方式",
      { split: "分段补画", joint: "一次生成" },
      true,
    );
    if (task() !== "head")
      option(n, "reference", "参照原图", {
        off: "关闭",
        visible: "参照未遮挡部分",
        original: "参照整张原图",
      });
    if (["head", "both"].includes(task())) {
      number(n, "ratio", "头顶扩展比例（%）", 10, 50);
      n.append(el("small", "按画格宽度计算，另加 4.5% 留白，总扩展至少 32 像素。", "hint"));
      if (opts().workflow === "split")
        option(n, "kv", "扩图 KV 缓存", {
          auto: "自动",
          int8: "INT8",
          off: "关闭",
        });
      prompt(n, "head", "头顶区域附加提示词");
      toggle(n, "full_bleed", "按整张图边界扩展");
    }
    if (["clean", "both"].includes(task()))
      prompt(n, "body", "遮罩区域附加提示词");
  }
  if (task() === "scene") {
    for (const [k, name] of Object.entries({
      top: "上",
      bottom: "下",
      left: "左",
      right: "右",
    }))
      number(n, k, name + "边扩展（%）", 0, 100);
    toggle(n, "edge_restore", "仅对新增区域动画超分", true);
    if (opts().edge_restore)
      option(n, "edge_noise", "扩边超分前降噪", {
        0: "关闭",
        1: "轻度",
        2: "中度",
      });
  }
  qwenFields(n);
}
async function start() {
  if (state.pending) throw Error("已有图像任务在运行。");
  if (!state.src) throw Error("请先载入原图。");
  const src = state.src,
    t = task(),
    o = Object.fromEntries([...displayed].map(k => [k, opts()[k]]));
  o.task = t;
  if (["clean", "both"].includes(t)) Object.assign(o, {swatch: opts().swatch, point: opts().point});
  if (t === "enhance" && o.method === "profile") o.sample = opts().sample;
  if (t === "colorize" && !state.ref) throw Error("请添加角色配色参考图。");
  if (
    Object.values(o).some((v) => typeof v === "number" && !Number.isFinite(v))
  )
    throw Error("请填完整数值参数。");
  if (o.speed !== "standard") o.negative = "";
  const f = form({ key: src.key, options: JSON.stringify(o) });
  if (usesMask()) f.set("mask", await maskBlob(), "mask.png");
  if (t === "colorize") f.set("reference", state.ref);
  const data = await (await response(base + "/run", f)).json();
  const job = { id: data.job.job_id, run: data.run, src: src.key, task: t };
  state.pending = job;
  sessionStorage.setItem("iwPending", JSON.stringify(job));
  showJob(data.job);
  render();
  watch(job);
}
async function watch(job) {
  while (state.pending === job) {
    try {
      const { status } = await (
        await response("/api/manga/jobs/" + job.id)
      ).json();
      if (["complete", "error", "stopped"].includes(status.status)) {
        state.pending = null;
        sessionStorage.removeItem("iwPending");
        if (status.status === "complete") {
          const rec = { ...job, ...status.result };
          state.results[job.task] = rec;
          sessionStorage.setItem("iwLast", JSON.stringify(rec));
        }
        render();
        note(status.status === "complete" ? "处理完成。" : status.message);
        return;
      }
    } catch (e) {
      note(e.message);
    }
    await new Promise((r) => setTimeout(r, 900));
  }
}
function output() {
  const n = node("输出");
  const btn = action(
    row(footer(n)),
    state.pending ? "任务处理中…" : "运行工作流",
    start,
  );
  btn.className = "primary";
  const needsReference = task() === "colorize" && !state.ref;
  btn.disabled = !state.src || needsReference || !!state.pending;
  if (needsReference) btn.title = "请先添加角色配色参考图";
  const record = state.results[task()];
  if (!record || (state.src && record.src !== state.src.key)) return;
  const url = base + "/result/" + record.run + "/";
  const img = el("img", null, "iw-preview iw-output");
  img.alt = "处理结果";
  img.src = url + "result.png";
  n.append(img);
  n.append(
    el(
      "p",
      record.size.join(" × ") + " px · " + record.seconds + " 秒",
      "hint",
    ),
  );
  const r = row(n);
  link(r, "下载 PNG", url + "result.png", "result.png");
  layerCandidateButton(r, record.run);
  if (task() === "cutout")
    link(r, "下载 Alpha", url + "alpha.png", "alpha.png");
  link(r, "运行参数", url + "report.json");
  action(r, "用结果继续处理", async () => {
    const blob = await (await response(url + "result.png")).blob();
    await input({
      file: new File([blob], "result.png", { type: "image/png" }),
    });
  });
}
function render() {
  if (!$("iwNodes")) return;
  displayed.clear();
  clearCanvas();
  $("iwTitle").textContent = groups[state.group];
  const desc = [
    task() === "colorize" ? "输入漫画原图和角色配色参考图" : "输入原图",
    ...(usesMask() ? ["遮罩"] : []),
    tasks[task()],
    "输出",
  ];
  $("iwPath").textContent = desc.join(" → ");
  const side = $("imageSidebar");
  const buttons = el("div", null, "side-buttons");
  const modePicker = el("select");
  modePicker.className = "iw-mode-picker";
  modePicker.setAttribute("aria-label", "切换图像工作流");
  side.replaceChildren(el("h3", "图像工作流"), modePicker, buttons);
  const changeGroup = k => {
    state.group = k;
    state.kind = "brush";
    render();
    note("");
  };
  const icons = { repair:"image-plus", colorize:"palette", cutout:"scissors", enhance:"scaling",
    generate:"sparkles", compose:"workflow", batch:"folders" };
  for (const [k, label] of Object.entries(groups)) {
    modePicker.add(new Option(label, k));
    const b = action(buttons, label, () => changeGroup(k));
    b.style.setProperty("--iw-icon", "url(/static/manga_studio/icons/" + icons[k] + ".svg)");
    b.setAttribute("aria-current", String(state.group === k));
    b.classList.toggle("primary", state.group === k);
  }
  modePicker.value = state.group;
  modePicker.onchange = () => changeGroup(modePicker.value);
  if (builderGroups.includes(state.group)) {
    const group = state.group;
    import("./workflow_builder.js?v=layout1")
      .then((mod) => {
        if ($("iwNodes") && state.group === group) {
          const incoming = transfer;
          transfer = null;
          return mod.mount(group, {
            asset: state.src,
            showJob,
            transfer: incoming,
            switchGroup(next, incoming) {
              transfer = incoming || null;
              state.group = next;
              render();
            },
          });
        }
      })
      .catch((e) => note(e.message));
    return;
  }
  if (state.group === "repair")
    select(
      side,
      "修复流程",
      Object.fromEntries(
        Object.entries(tasks).filter(([k]) => !Object.hasOwn(groups, k)),
      ),
      task(),
      (v) => {
        state.repairTask = v;
        state.kind = "brush";
        render();
        note("");
      },
    );
  inputNode();
  if (usesMask()) maskNode();
  settings();
  output();
  presentCanvas("preset:" + task());
}
export function mount(ws, jobUI, candidateInput = null) {
  $("iwPath").className = "notice";
  if (candidateInput) {
    state.group = candidateInput.single ? "repair" : "batch";
    transfer = candidateInput.single ? null : candidateInput;
  }
  workspace = ws;
  showJob = jobUI;
  if (candidateInput?.single) {
    state.repairTask = "clean";
    input(candidateInput.single).catch((e) => note(e.message));
  }
  if (!Object.keys(state.results).length) {
    const last = JSON.parse(sessionStorage.getItem("iwLast") || "null");
    if (last) state.results[last.task] = last;
  }
  if (!state.pending) {
    const pending = JSON.parse(sessionStorage.getItem("iwPending") || "null");
    if (pending) {
      state.pending = pending;
      watch(pending);
    }
  }
  render();
}
