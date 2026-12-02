const byId = id => document.getElementById(id);
const selected = new Set();
let models = [], job = null, timer, submitting = false;
const gib = bytes => (bytes / 2 ** 30).toFixed(2);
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
  byId("all").checked = models.length > 0 && selected.size === models.length;
  byId("all").indeterminate = selected.size > 0 && selected.size < models.length;
  byId("selection").textContent = "共 " + models.length + " 项，已选 " + selected.size + " 项";
}

function render() {
  const body = byId("rows");
  const expanded = new Set([...body.querySelectorAll("details[open]")].map(d => d.dataset.key));
  body.replaceChildren();
  for (const model of models) {
    const row = body.insertRow();
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = selected.has(model.key);
    check.setAttribute("aria-label", model.label);
    check.onchange = () => {
      if (check.checked) selected.add(model.key); else selected.delete(model.key);
      updateControls();
    };
    const cell = row.insertCell();
    cell.className = "check";
    cell.append(check);
    const details = document.createElement("details");
    details.dataset.key = model.key;
    details.open = expanded.has(model.key);
    details.append(textNode("summary", model.component === "runtime" ? model.label + " · 运行组件" : model.label));
    const paths = textNode("div", "", "paths");
    paths.append(textNode("div", model.directory));
    for (const name of model.missing) paths.append(textNode("div", name));
    details.append(paths);
    row.insertCell().append(details, textNode("p", model.repo, "repo"));
    const size = row.insertCell();
    size.className = "size";
    const downloadSize = model.download_size ?? model.size;
    size.textContent = downloadSize < 2 ** 30 ? (downloadSize / 2 ** 20).toFixed(0) + " MiB" : gib(downloadSize) + " GiB";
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
    models = models.map(m => results.has(m.key) ? {...results.get(m.key), verified: true} : m);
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
  const {task} = await api("task");
  if (task.status === "running") showTask(task);
}).catch(e => notify(e.message));

