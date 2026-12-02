const $ = (id) => document.getElementById(id);
let fieldId = 0;
export function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
export function note(text) {
  if ($("iwStatus")) $("iwStatus").textContent = text;
}
export function action(parent, text, fn) {
  const b = el("button", text);
  b.type = "button";
  b.onclick = async () => {
    try {
      await fn();
    } catch (e) {
      note(e.message);
    }
  };
  parent.append(b);
  return b;
}
export function field(parent, label, control) {
  if (control.type === "checkbox") {
    const check = el("label", null, "checkline");
    check.append(control, document.createTextNode(label));
    parent.append(check);
  } else {
    const line = el("div", null, "form-line");
    const caption = el("label", label);
    control.id ||= "iw-field-" + ++fieldId;
    caption.htmlFor = control.id;
    line.append(caption, control);
    parent.append(line);
  }
  return control;
}
const maskHint = "写涂白的选区里要补什么。\n例如，接上被水印挡住的衣褶，延续两侧的网点。";
const outpaintHint = "写新增画幅里要延续的景物。\n例如，向右延伸走廊，让地砖接上原图的透视线。";
const promptHints = {
  clean: "写整次补图都要遵循的画风。\n例如，保留原图线宽、灰度和网点密度。",
  head: "写补画时要保留的整体特征。\n例如，保持人物比例和原图的黑白线稿风格。",
  both: "写补遮挡和补头顶都要遵循的要求。\n例如，两处都沿用原图的线宽和灰度。",
  repair: maskHint,
  scene: outpaintHint,
  outpaint: outpaintHint,
  lines: "例如：去掉向外发散的线，保留眼神、发丝与袖口的斜纹。",
  remove_lines: "例如：去掉向外发散的线，保留眼神、发丝与袖口的斜纹。",
  cutout: "写要抠出的主体和边缘细节。\n例如，保留前景人物、细发丝和肩上的背包。",
  colorize: "写参考图的颜色分别用在哪里。\n例如，头发沿用参考图的金棕色，衬衫保留白色。",
  enhance: "写哪些噪点要去掉，哪些细节要留下。\n例如，去掉白底杂点，保留衣服上的规则网点。",
  generate: "写主体、场景或要对参考图做的改动。\n例如，雨后车站的远景，灯光映在积水里。",
};
const regionHints = {
  body: maskHint,
  head: "写头顶缺失处的轮廓和发丝走向。\n例如，顺着两侧发束补齐头顶，沿用现有发量。",
  negative: "列出希望避免的结果，用逗号分开。\n例如，模糊线条，重复轮廓，多余文字。",
};
export function promptInput(task, key, value) {
  const input = el("textarea");
  input.maxLength = 1200;
  input.value = value;
  input.placeholder = regionHints[key] || promptHints[task] || "";
  return input;
}
export function select(parent, label, items, current, change) {
  const c = el("select");
  for (const [value, name] of Object.entries(items))
    c.add(new Option(name, value));
  c.value = String(current);
  c.onchange = () => change(c.value);
  return field(parent, label, c);
}
export function file(parent, label, callback) {
  const c = el("input");
  c.type = "file";
  c.accept = "image/png,image/jpeg,image/webp,image/bmp,image/tiff";
  c.onchange = async () => {
    if (c.files[0])
      try {
        await callback(c.files[0]);
      } catch (e) {
        note(e.message);
      }
  };
  return field(parent, label, c);
}
export function node(label) {
  const n = el("section", null, "iw-node");
  n.append(el("h3", label));
  $("iwNodes").append(n);
  return n;
}
export function row(parent) {
  const r = el("div", null, "iw-tools");
  parent.append(r);
  return r;
}
export function footer(parent) {
  const f = el("footer", null, "iw-node-footer");
  const controls = el("div", null, "iw-footer-controls");
  f.append(controls);
  parent.append(f);
  return controls;
}
export function link(parent, label, url, name) {
  const a = el("a", label);
  a.href = url;
  if (name) a.download = name;
  else {
    a.target = "_blank";
    a.rel = "noopener";
  }
  parent.append(a);
  return a;
}
export function comparisonExamples(parent) {
  const examples = el("details", null, "param-box");
  examples.append(el("summary", "查看降噪与超分对比图"));
  const base = "/static/manga_studio/examples/";
  const a = link(examples, "", base + "denoise-methods.jpg?v=3");
  const im = el("img");
  im.loading = "lazy";
  im.style.width = "100%";
  im.alt = "原图、带噪输入、平坦区采样、Qwen 直接降噪、Restore LoRA。";
  a.title = im.alt;
  im.src = a.href;
  a.append(im);
  const links = row(examples);
  link(links, "降噪方法对比", a.href);
  link(links, "历史超分细节", base + "upscale-detail.png");
  parent.append(examples);
}
export function form(values) {
  const f = new FormData();
  for (const [k, v] of Object.entries(values)) if (v != null) f.set(k, v);
  return f;
}
export async function response(url, body) {
  const r = await fetch(url, body ? { method: "POST", body } : {});
  if (!r.ok) {
    let err = await r.json().catch(() => ({}));
    throw Error(err.error || "请求失败 " + r.status);
  }
  return r;
}
