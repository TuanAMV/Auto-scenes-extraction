const byId = id => document.getElementById(id);
const selected = new Set();
const required = new Set();
let models = [], job = null, timer, submitting = false;
const gib = bytes => (bytes / 2 ** 30).toFixed(2);
const formatSize = bytes => bytes >= 2 ** 30 ? `${gib(bytes)} GiB` : bytes === 0 ? "0 MiB" :
  `${Math.ceil(bytes / 2 ** 20)} MiB`;
const textNode = (tag, value, style) => {
  const node = document.createElement(tag);
  node.textContent = value;
  if (style) node.className = style;
  return node;
};

async function api(path, options) {
  const res = await fetch("/api/" + path, options);
  const body = await res.json();
  if (!res.ok) throw Error(body.error || res.statusText);
  return body;
}

function notify(message) {
  byId("task-panel").hidden = false;
  byId("message").textContent = message;
}

function updateControls() {
  const busy = submitting || job?.status === "running";
  for (const id of ["verify", "install"]) byId(id).disabled = busy || selected.size === 0;
  byId("refresh").disabled = busy;
  const count = selected.size + required.size;
  byId("all").checked = models.length > 0 && count === models.length;
  byId("all").indeterminate = count > 0 && count < models.length;
  const bytes = models.filter(m => selected.has(m.key) || required.has(m.key))
    .reduce((sum, m) => sum + (m.ready ? 0 : m.remaining ?? m.download_size ?? m.size), 0);
  byId("selection").textContent = `共 ${models.length} 项，已选 ${count} 项` +
    (required.size ? `（含 ${required.size} 项关联依赖）` : "") +
    (count ? `，预计最多下载 ${formatSize(bytes)}` : "");
}

function showDownloads(paths, model) {
  paths.append(textNode("p", `也可手动下载，保留文件名放入 ${model.cache}，再点「下载或修复」。`));
  for (const wheel of model.wheels) {
    const row = textNode("div", "");
    for (const [index, url] of wheel.urls.entries()) {
      const link = textNode("a", index ? " · 备用地址" : wheel.filename);
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      row.append(link);
    }
    row.append(textNode("div", "SHA-256: " + wheel.sha256));
    paths.append(row);
  }
}

function render() {
  required.clear();
  const add = key => {
    for (const dep of models.find(m => m.key === key)?.requires ?? []) {
      if (selected.has(dep) || required.has(dep)) continue;
      required.add(dep);
      add(dep);
    }
  };
  selected.forEach(add);
  const body = byId("rows");
  const expanded = new Set([...body.querySelectorAll("details[open]")].map(d => d.dataset.key));
  body.replaceChildren();
  for (const model of models) {
    const row = body.insertRow();
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = selected.has(model.key) || required.has(model.key);
    check.disabled = required.has(model.key);
    check.setAttribute("aria-label", model.label);
    check.onchange = () => {
      const index = row.sectionRowIndex;
      if (check.checked) selected.add(model.key); else selected.delete(model.key);
      render();
      byId("rows").querySelectorAll("input")[index]?.focus({preventScroll:true});
    };
    const cell = row.insertCell();
    cell.className = "check";
    cell.append(check);
    const details = document.createElement("details");
    details.dataset.key = model.key;
    details.open = expanded.has(model.key);
    const labelPrefix = model.component === "python" ? "Python · " : "";
    const labelSuffix = required.has(model.key) ? " · 自动关联" : model.component === "runtime" ? " · 运行组件" : "";
    details.append(textNode("summary", labelPrefix + model.label + labelSuffix));
    const paths = textNode("div", "", "paths");
    paths.append(textNode("div", model.directory));
    for (const name of model.missing) paths.append(textNode("div", name));
    if (model.wheels) showDownloads(paths, model);
    details.append(paths);
    row.insertCell().append(details, textNode("p", model.repo, "repo"));
    const size = row.insertCell();
    size.className = "size";
    const downloadSize = model.download_size ?? model.size;
    size.textContent = formatSize(downloadSize);
    const label = !model.ready ? "待修复" : model.verified ? "校验通过" : "文件齐全";
    row.insertCell().append(textNode("span", label, model.ready ? "status" : "status missing"));
  }
  const ready = models.filter(m => m.ready).length;
  byId("ready").replaceChildren(String(ready), textNode("small", "项"));
  byId("missing").replaceChildren(String(models.length - ready), textNode("small", "项"));
  byId("size").replaceChildren(gib(models.reduce((sum, m) => sum + (m.download_size ?? m.size), 0)), textNode("small", "GiB"));
  updateControls();
}

async function scan() {
  models = (await api("models")).models;
  render();
}

function showTask(state) {
  clearTimeout(timer);
  job = state;
  updateControls();
  if (!state?.id) return;
  notify(state.message);
  const running = state.status === "running";
  byId("stop").hidden = !running;
  byId("progress").hidden = !running;
  byId("progress").value = state.percent;
  if (running) {
    timer = setTimeout(poll, 600);
  } else {
    const results = new Map(state.results.map(m => [m.key, m]));
    models = models.map(m => results.has(m.key) ? {...m, ...results.get(m.key), verified: true} : m);
    render();
  }
}

async function poll() {
  try { showTask((await api("task")).task); }
  catch (error) { notify(error.message); timer = setTimeout(poll, 1600); }
}

async function start(action) {
  submitting = true;
  updateControls();
  try {
    const options = {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, keys: [...selected]})};
    showTask((await api("task", options)).task);
  } catch (error) { notify(error.message); }
  finally { submitting = false; updateControls(); }
}

byId("all").onchange = () => {
  selected.clear();
  if (byId("all").checked) for (const model of models) selected.add(model.key);
  render();
};
byId("refresh").onclick = () => scan().then(() => notify("已重新检查文件大小。")).catch(e => notify(e.message));
byId("verify").onclick = () => start("verify");
byId("install").onclick = () => start("install");
byId("stop").onclick = async () => {
  try { showTask((await api("task/" + job.id + "/stop", {method: "POST"})).task); }
  catch (error) { notify(error.message); }
};
scan().then(async () => {
  const key = new URLSearchParams(location.search).get("select");
  if (models.some(m => m.key === key)) {
    selected.add(key);
    render();
  }
  const {task} = await api("task");
  if (task.status === "running") showTask(task);
}).catch(e => notify(e.message));

