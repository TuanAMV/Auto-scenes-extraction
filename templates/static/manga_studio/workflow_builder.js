import {
  clearCanvas,
  presentCanvas,
  focusCanvasNode,
  resetCanvasLayout,
  canvasPositions,
} from "./graph_canvas.js";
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
const base = "/api/manga/image/graph";
const portLabels = {
  image: "图像",
  reference: "参考图",
  mask: "遮罩",
  source: "原图",
};
const presets = {
  generate: { title: "提示词 / 参考图生图", nodes: [["generate", {}]] },
  denoise: { title: "平坦区降噪", nodes: [["denoise", { image: "source" }]] },
  upscale: {
    title: "降噪 → 动画超分",
    nodes: [
      ["denoise", { image: "source" }],
      ["upscale", { image: "n1.image" }],
    ],
  },
  screen: {
    title: "抠图选区 → 原图去网",
    nodes: [
      ["cutout", { image: "source" }],
      ["descreen", { image: "source", mask: "n1.mask" }],
    ],
  },
  balloons: {
    title: "气泡检测 → 遮罩修补",
    nodes: [
      ["mask", { image: "source" }],
      ["repair", { image: "source", mask: "n1.mask" }],
    ],
  },
};
let catalog,
  view,
  context,
  graph,
  version = 0,
  pollTimer;
const live = new Map();
let slot, choice, userPresets = [], diskPresets = true;
const groupKey = () => "studio.imageGraph.v2." + view;
const key = () => groupKey() + "." + choice;
const canvasKey = () => "builder:" + view + (choice === "default" ? "" : ":" + choice);
const defaults = () => view === "compose" ? {nodes: [], output: ""} : preset(view === "generate" ? "generate" : "denoise");
const defaultSource = () => ({mode: "folder", path: "", recursive: true});
const viewLabels = {generate: "自由生图", compose: "自由组装", batch: "批量处理"};
function read(store, name, fallback) {
  try { return JSON.parse(store.getItem(name)) ?? fallback; } catch { return fallback; }
}
function enter(id, initial, replace = false) {
  choice = id;
  localStorage.setItem(groupKey() + ".selected", id);
  const draft = !replace && read(localStorage, key(), null);
  graph = draft || initial || defaults();
  for (const n of graph.nodes)
    if (n.type === "denoise" && n.params?.method === "bilateral") n.params.method = "profile";
  if (!live.has(key())) live.set(key(), {
    source: read(sessionStorage, key() + ".source", defaultSource()),
    files: {}, previews: {}, page: 0, busy: false,
    asset: context.asset,
    job: read(sessionStorage, key() + ".job", null),
  });
  slot = live.get(key());
  if (!draft && initial && (initial.positions || replace)) resetCanvasLayout(canvasKey(), initial.positions || {});
  persist();
}
function saveSource() {
  sessionStorage.setItem(key() + ".source", JSON.stringify(slot.source));
}
function blueprint() {
  return {nodes: structuredClone(graph.nodes), output: graph.output, positions: canvasPositions(canvasKey())};
}
async function switchRecipe(id) {
  const ticket = ++version, parent = host(), from = slot;
  let initial;
  try {
    if (!read(localStorage, groupKey() + "." + id, null)) {
      if (id.startsWith("user:")) {
        const r = await response(base + "/presets/" + encodeURIComponent(id.slice(5)));
        initial = (await r.json()).graph;
      } else initial = presets[id] ? preset(id) : defaults();
    }
    if (ticket !== version || parent !== host() || !current() || slot !== from) return;
    enter(id, initial);
    draw();
    schedule();
    note("");
  } catch (e) {
    if (ticket === version && current()) { draw(); note(e.message); }
  }
}
const host = () => document.getElementById("iwNodes");
const current = () =>
  host()?.dataset.builder === view && host()?.querySelector(".graph-input");
const renderError = (e) => note(e.message);
function preset(name) {
  if (name === "upscale" && catalog.denoise.params.scale) {
    return {nodes: [{id: "n1", type: "denoise", inputs: {image: "source"}, params: {scale: "2"}}], output: "n1.image"};
  }
  const rows = presets[name].nodes.map(([type, inputs], i) => ({
    id: "n" + (i + 1),
    type,
    inputs: { ...inputs },
    params: {},
  }));
  return { nodes: rows, output: rows.at(-1).id + ".image" };
}
function persist() {
  localStorage.setItem(key(), JSON.stringify(graph));
}
function resetMode() {
  ++version;
  enter("default", defaults(), true);
  for (const u of Object.values(slot.previews)) URL.revokeObjectURL(u);
  slot.files = {}; slot.previews = {}; slot.source = defaultSource(); slot.asset = null;
  saveSource();
  for (const k of expanded) if (k.startsWith(key() + "-")) expanded.delete(k);
  draw(); schedule();
  note("已恢复「" + viewLabels[view] + "」的默认节点、输入和画布布局。");
}
function sources(type, excluding) {
  const entries = {};
  for (const [id, t] of Object.entries({
    source: "image",
    reference: "image",
    mask: "mask",
  }))
    if (t === type)
      entries[id] = {
        source: view === "batch" ? "批次原图" : "输入原图",
        reference: "上传的参考图",
        mask: "上传的黑白遮罩",
      }[id];
  for (const n of graph.nodes) {
    if (n.id === excluding) continue;
    for (const out of catalog[n.type].outputs)
      if (out === type)
        entries[n.id + "." + out] = nodeTitle(n) + " · " + portLabels[out];
  }
  return entries;
}
function nodeTitle(n) {
  return n.id + " · " + catalog[n.type].label;
}
function add(type) {
  const id =
    "n" + (Math.max(0, ...graph.nodes.map((n) => Number(n.id.slice(1)))) + 1);
  const n = { id, type, inputs: {}, params: {} };
  for (const [port, t] of Object.entries(catalog[type].inputs)) {
    const kind = t.replace("?", ""),
      all = Object.keys(sources(kind));
    if (port === "reference") {
      if (!t.endsWith("?") || slot.files.reference) n.inputs[port] = "reference";
    } else if (!t.endsWith("?") || all.some((k) => k.includes(".")))
      n.inputs[port] = all.at(-1);
    if (port === "image" && !all.some((k) => k.includes(".")))
      n.inputs.image = "source";
  }
  graph.nodes.push(n);
  graph.output = id + "." + catalog[type].outputs[0];
  persist();
  draw();
  focusCanvasNode(id);
}
function remove(n) {
  graph.nodes = graph.nodes.filter((x) => x !== n);
  for (const other of graph.nodes)
    for (const [port, id] of Object.entries(other.inputs))
      if (id.startsWith(n.id + ".")) delete other.inputs[port];
  if (graph.output.startsWith(n.id + ".")) {
    const last = graph.nodes.at(-1);
    graph.output = last ? last.id + "." + catalog[last.type].outputs[0] : "";
  }
  persist();
  draw();
}
function upload(parent, port, title) {
  const {files, previews} = slot;
  const selected = files[port];
  file(parent, title, async (blob) => {
    files[port] = blob;
    if (previews[port]) URL.revokeObjectURL(previews[port]);
    previews[port] = URL.createObjectURL(blob);
    if (view === "generate" && port === "reference") {
      const gen = graph.nodes.find((n) => n.type === "generate");
      if (gen && !gen.inputs.reference) gen.inputs.reference = "reference";
      persist();
    }
    draw();
  });
  if (selected) {
    const line = row(parent);
    line.append(el("span", selected.name, "hint"));
    action(line, "移除", () => {
      delete files[port];
      URL.revokeObjectURL(previews[port]);
      delete previews[port];
      if (view === "generate" && port === "reference") {
        for (const n of graph.nodes)
          if (n.type === "generate" && n.inputs.reference === "reference")
            delete n.inputs.reference;
        persist();
      }
      draw();
    });
    const img = el("img", null, "graph-thumb");
    img.src = previews[port];
    img.alt = title;
    parent.append(img);
  }
}
function outputPorts(parent, endpoints) {
  const line = row(parent);
  line.classList.add("graph-outputs");
  for (const [endpoint, label] of Object.entries(endpoints)) {
    const port = el("button", label + " ↗", "graph-port");
    port.type = "button";
    port.draggable = true;
    port.dataset.endpoint = endpoint;
    port.title = "拖到目标节点的输入来源，或在目标节点下拉框选择";
    port.ondragstart = (e) => {
      e.dataTransfer.setData("application/x-manga-port", endpoint);
      e.dataTransfer.effectAllowed = "link";
    };
    line.append(port);
  }
}
function inputPort(control, name) {
  control.dataset.socket = name;
  const target = control.parentElement;
  target.ondragover = (e) => {
    if (e.dataTransfer.types.includes("application/x-manga-port")) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "link";
      target.classList.add("graph-drop");
    }
  };
  target.ondragleave = () => target.classList.remove("graph-drop");
  target.ondrop = (e) => {
    e.preventDefault();
    target.classList.remove("graph-drop");
    const endpoint = e.dataTransfer.getData("application/x-manga-port");
    if (![...control.options].some((o) => o.value === endpoint)) {
      note("接口类型不匹配，或试图连接节点自身。");
      return;
    }
    control.value = endpoint;
    control.dispatchEvent(new Event("change"));
  };
}
function inputNode() {
  const owner = slot, {source, files} = owner;
  const n = node(view === "batch" ? "批次输入" : "输入素材");
  n.classList.add("graph-input");
  n.dataset.card = "external";
  if (view === "batch") {
    select(
      n,
      "图片来源",
      { folder: "指定文件夹", candidates: "搜索候选" },
      source.mode,
      (v) => {
        source.mode = v;
        saveSource();
        draw();
      },
    );
    if (source.mode === "folder") {
      const c = el("input");
      c.type = "text";
      c.value = source.path || "";
      c.placeholder = "图片文件夹的完整路径";
      field(n, "输入文件夹", c);
      c.oninput = () => {
        source.path = c.value;
        saveSource();
      };
      action(row(n), "选择文件夹", async () => {
        const d = await (
          await response("/pick_directory", new FormData())
        ).json();
        if (d.path && n.isConnected && slot === owner) {
          source.path = d.path;
          saveSource();
          draw();
        }
      });
      const rec = el("input");
      rec.type = "checkbox";
      rec.checked = source.recursive !== false;
      rec.onchange = () => { source.recursive = rec.checked; saveSource(); };
      field(n, "包含子文件夹", rec);
    } else {
      n.append(
        el(
          "p",
          source.selected
            ? "已从候选片单选入 " + source.selected.length + " 张"
            : "当前候选片单中的全部图片",
          "hint",
        ),
      );
      if (source.selected)
        action(row(n), "改用全部候选", () => {
          delete source.selected;
          saveSource();
          draw();
        });
    }
    const count = el("p", null, "hint");
    action(row(n), "查看待处理图片", async () => {
      const d = await json(base + "/inputs", batchSpec());
      count.textContent = "共 " + d.total + " 张 · " + d.examples.join("、");
    });
    n.append(count);
  } else if (
    view !== "generate" ||
    graph.nodes.some((x) => Object.values(x.inputs).includes("source"))
  ) {
    upload(n, "source", "输入原图");
    if (!files.source && slot.asset) {
      const img = el("img", null, "graph-thumb");
      img.src = "/api/manga/image/asset/" + slot.asset.key + "/source.png";
      img.alt = "当前工作台原图";
      n.append(img);
    }
  }
  upload(n, "reference", "参考图（可选）");
  if (
    view !== "generate" ||
    graph.nodes.some((x) => Object.values(x.inputs).includes("mask"))
  )
    upload(n, "mask", "固定黑白遮罩（可选）");
  outputPorts(footer(n), {
    source: view === "batch" ? "批次原图" : "原图",
    reference: "参考图",
    mask: "遮罩",
  });
}
async function json(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (!r.ok) throw Error(d.error || "请求失败");
  return d;
}
function batchSpec() {
  const {source} = slot;
  return {
    ...source,
    basket:
      source.basket || localStorage.getItem("manga_studio_basket") || "default",
  };
}
const expanded = new Set();
const maskHelp = {
  balloon: "将气泡区域选为白色。原始 Frame 优先用已有遮罩，否则自动识别。",
  alpha: "按透明度生成灰度遮罩：不透明处为白，透明处为黑。",
  full: "输出全白遮罩，选择整张图。",
};
const fieldOrder = ["method","mode","pattern","size","scale","strength","chroma","lora_weight",
  "width","height","top","bottom","left","right","prompt","speed","edge","steps","seed","negative"];
function parameters(card, n) {
  const sampling = el("details");
  sampling.className = "param-box graph-sampling";
  const openKey = key() + "-" + n.id + "-" + n.type;
  sampling.open = expanded.has(openKey);
  sampling.append(el("summary", "采样参数"));
  sampling.ontoggle = () => {
    if (!sampling.isConnected) return;
    if (sampling.open) expanded.add(openKey);
    else expanded.delete(openKey);
  };

  const spec = catalog[n.type];
  for (const k of [...new Set([...fieldOrder, ...Object.keys(spec.params)])]) {
    const f = spec.params[k];
    if (!f) continue;
    if (n.type === "denoise") {
      const method = n.params.method ?? spec.params.method.default;
      if (k === "chroma" && method !== "profile" || k === "lora_weight" && method !== "restore" ||
          k === "strength" && method === "none") continue;
      if (["prompt","speed","seed","steps","negative","edge"].includes(k) && !["qwen","restore"].includes(method)) continue;
    }
    const parent = ["seed", "steps", "negative", "speed", "edge"].includes(k)
      ? sampling
      : card;
    const v = n.params[k] ?? f.default;
    if (
      (k === "steps" || k === "negative") &&
      (n.params.speed || "turbo8") !== "standard"
    )
      continue;
    if (n.type === "repair" && n.params.method === "local" && k !== "method")
      continue;
    const change = (value) => {
      n.params[k] = value;
      if (n.type === "denoise" && k === "method" && value === "none") n.params.scale = "2";
      if (k === "speed" && value !== "standard") delete n.params.negative;
      persist();
      if (k === "speed" || k === "method" || k === "mode") draw();
    };
    if (f.choices) {
      const keys = n.type === "denoise" && k === "method" ? ["profile","qwen","restore","none"]
        : n.type === "mask" && k === "mode" ? Object.keys(maskHelp) : Object.keys(f.choices);
      const choices = Object.fromEntries(keys.filter(key => key in f.choices).map(key => [key, f.choices[key]]));
      const control = select(parent, f.label, choices, v, change);
      if (n.type === "mask" && k === "mode") {
        control.title = maskHelp[v];
        for (const o of control.options) o.title = maskHelp[o.value];
      }
      if (n.type === "denoise" && k === "scale" && n.params.method === "none") control.options[0].disabled = true;
    }
    else if (f.min !== undefined) {
      const input = el("input");
      Object.assign(input, {
        type: "number",
        min: f.min,
        max: f.max,
        step: f.step,
        value: v,
      });
      input.oninput = () =>
        change(input.value === "" ? null : input.valueAsNumber);
      field(parent, f.label, input);
    } else {
      const t = promptInput(n.type, k, v);
      t.oninput = () => change(t.value);
      field(parent, f.label, t);
    }
  }
  if (sampling.children.length > 1) card.append(sampling);
  if (n.type === "denoise") comparisonExamples(card);
}
function processNode(n) {
  const box = node(nodeTitle(n));
  box.dataset.card = n.id;
  for (const [port, type] of Object.entries(catalog[n.type].inputs)) {
    const choices = {
      "": type.endsWith("?") ? "不连接" : "请选择输入",
      ...sources(type.replace("?", ""), n.id),
    };
    const sel = select(
      box,
      portLabels[port] + (type.endsWith("?") ? "（可选）" : "") + "来源",
      choices,
      n.inputs[port] || "",
      (v) => {
        if (v) n.inputs[port] = v;
        else delete n.inputs[port];
        persist();
        draw();
      },
    );
    inputPort(sel, port);
  }
  parameters(box, n);
  if (n.type === "mask") {
    box.querySelector("h3").title = "只输出黑白选区。可接到「遮罩修补」，也可将遮罩选为最终输出单独预览。";
  }
  const controls = footer(box);
  outputPorts(
    controls,
    Object.fromEntries(
      catalog[n.type].outputs.map((port) => [
        n.id + "." + port,
        portLabels[port],
      ]),
    ),
  );
  action(row(controls), "移除节点", () => remove(n));
}
function toolsNode(parent) {
  const bar = el("div", null, "graph-toolbar");
  parent.prepend(bar);
  const addNode = el("div", null, "graph-add");
  bar.append(addNode);
  const available = Object.fromEntries(
    Object.entries(catalog).map(([id, x]) => [id, id === "upscale" ? "仅放大 · 动画超分 2×" : x.label]),
  );
  const sel = select(
    addNode,
    "添加处理节点",
    available,
    view === "generate" ? "generate" : "denoise",
    () => {},
  );
  action(addNode, "添加节点", () => add(sel.value));
  const picker = el("select");
  field(bar, "工作流预设", picker);
  picker.add(new Option("当前模式默认流程", "default"));
  if (view === "batch") for (const mode of ["generate", "compose"]) {
    const id = "copy:" + mode;
    if (localStorage.getItem(groupKey() + "." + id)) picker.add(new Option("从" + viewLabels[mode] + "复制", id));
  }
  for (const [label, choices] of [
    ["内置预设", Object.entries(presets).map(([id, p]) => [id, p.title])],
    ["我的预设", userPresets.map(name => ["user:" + name, name])],
  ]) {
    const group = el("optgroup"); group.label = label;
    choices.forEach(([id, title]) => group.append(new Option(title, id)));
    if (choices.length) picker.append(group);
  }
  picker.value = choice;
  picker.onchange = () => switchRecipe(picker.value);
  const more = el("button", "工作流操作", "graph-more");
  more.type = "button";
  more.title = "导入、导出、恢复默认与批处理";
  more.setAttribute("popovertarget", "iwWorkflowActions");
  const actions = el("div", null, "graph-actions-menu");
  actions.id = "iwWorkflowActions";
  actions.setAttribute("popover", "auto");
  bar.append(more, actions);
  const positionMenu = () => {
    const rect = more.getBoundingClientRect();
    const menuWidth = actions.offsetWidth;
    actions.style.left = Math.max(8, Math.min(rect.right - menuWidth, window.innerWidth - menuWidth - 8)) + "px";
    actions.style.top = (rect.bottom + actions.offsetHeight + 8 <= window.innerHeight
      ? rect.bottom + 5 : Math.max(8, rect.top - actions.offsetHeight - 5)) + "px";
  };
  actions.addEventListener("toggle", () => { if (actions.matches(":popover-open")) positionMenu(); });
  actions.addEventListener("click", e => { if (e.target.closest("button")) actions.hidePopover(); });
  const imported = el("input");
  imported.type = "file";
  imported.accept = ".json,application/json";
  imported.hidden = true;
  imported.setAttribute("aria-label", "导入工作流文件");
  actions.append(imported);
  action(actions, "导入工作流", () => imported.click());
  action(actions, "导出工作流", async () => {
    if (!diskPresets) { note("当前服务尚未支持磁盘预设，请重启 Manga Studio 后导出。"); return; }
    const name = window.prompt("保存到「我的预设」，请输入工作流名称", choice.startsWith("user:") ? choice.slice(5) : "")?.trim();
    if (!name) return;
    const recipe = blueprint(), owner = slot;
    const save = overwrite => fetch(base + "/presets", {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({name, graph: recipe, overwrite}),
    });
    let res = await save(false);
    if (res.status === 409) {
      if (!window.confirm("已有同名预设「" + name + "」，覆盖保存？")) return;
      res = await save(true);
    }
    const saved = await res.json();
    if (!res.ok) throw Error(saved.error || "工作流保存失败");
    if (!userPresets.includes(saved.name)) userPresets.push(saved.name);
    userPresets.sort((a,b) => a.localeCompare(b));
    if (owner !== slot || !current()) return;
    // If exporting over a different preset, next selection loads the newly saved file.
    if (choice !== "user:" + saved.name) localStorage.removeItem(groupKey() + ".user:" + saved.name);
    draw();
    note("已保存到 " + saved.path + "，可从「我的预设」选择。");
  });
  action(actions, "恢复默认", resetMode).title = "仅恢复当前模式，保留其他模式的草稿和已导出的预设";
  imported.onchange = async () => {
    try {
      const g = JSON.parse(await imported.files[0].text());
      const restored = (await json(base + (diskPresets ? "/presets/validate" : "/validate"), g)).graph;
      if (!bar.isConnected) return;
      graph = restored;
      resetCanvasLayout(canvasKey(), restored.positions);
      persist();
      draw();
    } catch (e) {
      note(e.message);
    }
  };
  if (view !== "batch")
    action(
      actions,
      view === "generate" ? "按参考图批量生图" : "用这套流程批处理",
      () => {
        const batch = structuredClone(graph);
        if (
          view === "generate" &&
          !batch.nodes.some((n) => Object.values(n.inputs).includes("source"))
        ) {
          const gen = batch.nodes.find((n) => n.type === "generate");
          if (gen) gen.inputs.reference = "source";
        }
        context.switchGroup("batch", {
          recipe: {...batch, positions: canvasPositions(canvasKey())},
          from: view, files: {...slot.files},
        });
      },
    );
}
function outputNode() {
  const {busy, job} = slot;
  const n = node("输出");
  n.dataset.card = "output";
  const choices = { ...sources("image"), ...sources("mask") };
  for (const k of ["source", "reference", "mask"]) delete choices[k];
  const port = select(n, "最终输出", choices, graph.output, (v) => {
    graph.output = v;
    persist();
    draw();
  });
  inputPort(port, "output");
  const controls = footer(n);
  const b = action(
    row(controls),
    view === "batch" ? "开始批量处理" : "运行工作流",
    submit,
  );
  b.className = "primary";
  b.disabled = busy || !!job?.active || !graph.nodes.length;
  if (job)
    link(
      row(n),
      "下载本次工作流",
      base + "/" + job.run + "/recipe",
      "workflow.json",
    );
  const panel = el("div");
  panel.id = "graphResults";
  n.append(panel);
  if (job) results(panel).catch(renderError);
}
async function results(panel) {
  const owner = slot, snapshot = owner.job, p = owner.page;
  const d = await (
    await response(base + "/" + snapshot.run + "/results?page=" + p)
  ).json();
  if (owner !== slot || slot.job !== snapshot || slot.page !== p || !panel.isConnected) return;
  panel.replaceChildren();
  panel.append(
    el(
      "p",
      d.summary
        ? "完成 " +
            d.summary.completed +
            " / " +
            d.total +
            " 张 · 失败 " +
            d.summary.failed +
            " 张 · " +
            d.summary.seconds +
            " 秒"
        : snapshot.active
          ? "任务进行中"
          : "任务已结束，请查看逐图状态",
      "hint",
    ),
  );
  panel.append(el("p", "输出目录　" + d.directory, "graph-directory"));
  const list = el("div", null, "graph-gallery");
  panel.append(list);
  for (const r of d.items) {
    const item = el("article");
    item.append(el("strong", r.label));
    list.append(item);
    if (r.status === "complete") {
      const url = base + "/" + snapshot.run + "/file/" + r.index;
      const a = link(item, "", url);
      const im = el("img");
      im.loading = "lazy";
      im.src = url;
      im.alt = r.label;
      a.append(im);
      item.append(el("small", r.size.join(" × ") + " · " + r.seconds + " 秒"));
      layerCandidateButton(item, snapshot.run, r.index);
      link(item, "下载 PNG", url, r.label.split(/[\\/]/).at(-1) + ".png");
    } else
      item.append(
        el("small", r.error || (snapshot.active ? "等待处理" : "未完成")),
      );
  }
  if (d.total > 24) {
    const nav = row(panel);
    action(nav, "上一页", () => {
      slot.page--;
      results(panel).catch(renderError);
    }).disabled = p === 0;
    nav.append(el("span", p + 1 + " / " + Math.ceil(d.total / 24)));
    action(nav, "下一页", () => {
      slot.page++;
      results(panel).catch(renderError);
    }).disabled = (p + 1) * 24 >= d.total;
  }
}
async function submit() {
  if (slot.busy || slot.job?.active) return;
  const owner = slot, jobKey = key() + ".job", {showJob} = context;
  const g = structuredClone(graph),
    sourceSpec =
      view === "batch"
        ? batchSpec()
        : { mode: "single", asset: slot.asset?.key };
  const data = form({
    input_spec: JSON.stringify(sourceSpec),
    graph: JSON.stringify(g),
  });
  for (const [k, f] of Object.entries(owner.files))
    if (
      g.nodes.some((n) => Object.values(n.inputs).includes(k)) &&
      (k !== "source" || view !== "batch")
    )
      data.set(k, f);
  owner.busy = true;
  draw();
  try {
    const d = await (await response(base + "/run", data)).json();
    owner.job = { id: d.job.job_id, run: d.run, active: true };
    owner.page = 0;
    sessionStorage.setItem(jobKey, JSON.stringify(owner.job));
    showJob(d.job);
    if (slot === owner) schedule();
  } finally {
    owner.busy = false;
    if (slot === owner && current()) draw();
  }
}
function schedule() {
  clearTimeout(pollTimer);
  if (!slot?.job?.active) return;
  const owner = slot, snapshot = owner.job, jobKey = key() + ".job";
  pollTimer = setTimeout(async () => {
    try {
      const d = await (await response("/api/manga/jobs/" + snapshot.id)).json();
      if (owner !== slot || snapshot !== slot.job) return;
      if (["complete", "stopped", "error"].includes(d.status.status)) {
        snapshot.active = false;
        sessionStorage.setItem(jobKey, JSON.stringify(snapshot));
        if (current()) {
          draw();
          note(d.status.message);
        }
      } else if (current()) {
        const panel = document.getElementById("graphResults");
        if (panel) await results(panel);
      }
    } catch (e) {
      if (current()) note(e.message);
    } finally {
      if (slot === owner) schedule();
    }
  }, 1200);
}
function graphEdges(parent) {
  const edges = [];
  const endpoints = new Map(
    [...parent.querySelectorAll("[data-endpoint]")].map((port) => [
      port.dataset.endpoint,
      port,
    ]),
  );
  const cards = new Map(
    [...parent.querySelectorAll("[data-card]")].map((card) => [
      card.dataset.card,
      card,
    ]),
  );
  for (const n of [
    ...graph.nodes,
    { id: "output", inputs: { output: graph.output } },
  ]) {
    for (const socket of cards.get(n.id).querySelectorAll("[data-socket]")) {
      const from = endpoints.get(n.inputs[socket.dataset.socket]);
      if (from) edges.push([from, socket]);
    }
  }
  return edges;
}
function draw() {
  const parent = host();
  if (!parent) return;
  clearCanvas();
  parent.dataset.builder = view;
  document.getElementById("iwPath").textContent = graph.nodes.length + " 个处理节点";
  toolsNode(document.getElementById("iwGraphTools"));
  inputNode();
  graph.nodes.forEach(processNode);
  outputNode();
  presentCanvas(canvasKey(), graphEdges(parent));
}
export async function mount(group, ctx) {
  const ticket = ++version;
  const parent = host();
  const [spec, saved] = await Promise.all([
    catalog || response(base + "/catalog").then(r => r.json()),
    fetch(base + "/presets").then(r => {
      if (r.status === 404) return {names: [], unavailable: true};
      if (!r.ok) throw Error("无法读取工作流预设：" + r.status);
      return r.json();
    }),
  ]);
  if (
    ticket !== version ||
    parent !== host() ||
    !document
      .querySelector('#imageSidebar button[aria-current="true"]')
      ?.textContent?.includes(
        { compose: "自由组装", batch: "批量处理", generate: "自由生图" }[group],
      )
  )
    return;
  context = ctx;
  catalog = spec; userPresets = saved.names; diskPresets = !saved.unavailable;
  if (catalog.remove_lines) catalog.remove_lines.label = "Qwen 去线去字（人物优先）";
  view = group;
  let id = localStorage.getItem(groupKey() + ".selected") || "default";
  if (id.startsWith("user:") && !userPresets.includes(id.slice(5))) id = "default";
  if (ctx.transfer?.recipe) {
    enter("copy:" + ctx.transfer.from, ctx.transfer.recipe, true);
    for (const u of Object.values(slot.previews)) URL.revokeObjectURL(u);
    slot.files = {}; slot.previews = {};
    for (const [port, blob] of Object.entries(ctx.transfer.files)) {
      if (port === "source") continue;
      if (!graph.nodes.some(n => Object.values(n.inputs).includes(port))) continue;
      slot.files[port] = blob;
      slot.previews[port] = URL.createObjectURL(blob);
    }
  } else {
    // The previous editor shared compose and batch storage. Migrate copies, never a shared draft.
    const legacy = id === "default" ? read(localStorage, "studio.imageGraph." + (view === "batch" ? "compose" : view), null) : null;
    enter(id, legacy);
    if (ctx.transfer) {
      slot.source = {...slot.source, ...ctx.transfer}; slot.page = 0;
      saveSource();
    }
  }
  draw();
  schedule();
}
import { layerCandidateButton } from "./layer_candidate.js";
