const base = "/api/manga/layers";
const $ = id => document.getElementById(id);
async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw Error(data.error || "分层请求失败，请重试。");
  }
  return response.json();
}
function element(tag,text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return node;
}
function renderResult(result) {
  const {files, model_layers: generated=[], inference: info} = result;
  const count = generated.length || result.layers.length;
  const stats = [result.label, result.size.join(" × "), count+" 层", result.seconds+" 秒"];
  if (info) stats.push("种子 "+info.seed,"显存峰值 "+info.peak_gib+" GiB");
  $("lySummary").textContent = stats.join(" · ");
  const downloads = $("lyDownloads");
  downloads.replaceChildren();
  for (const [key,label] of [
    ["model_psd","模型补全 PSD"],["psd",files.original ? "原像素 PSD" : "下载 PSD"],
    ["zip","Ming 图层 ZIP"],["composite","合成预览 PNG"],["layers_json","图层清单"]
  ]) {
    if (!files[key]) continue;
    const a = element("a",label);
    a.href=files[key]; a.download=""; downloads.append(a);
  }
  if (result.psd_error) downloads.append(element("span","PSD 导出失败："+result.psd_error));
  $("lyResultHelp").hidden = !files.original;
  $("lyModes").hidden = !generated.length;
  function gallery(model) {
    $("lyGenerated").setAttribute("aria-pressed",String(model));
    $("lyVisible").setAttribute("aria-pressed",String(!model));
    const target=$("lyGallery");
    target.replaceChildren();
    const preview = model ? {name:"Ming 整图预览",url:files.model_preview}
                          : {name:"图层合成",url:files.composite};
    const layers = [preview,...(model ? generated : result.layers).slice().reverse()];
    if (files.original) layers.unshift({name:"本次输入原图",url:files.original});
    for (const layer of layers) {
      const f=element("figure"), a=element("a"), im=element("img");
      im.loading="lazy";im.alt=layer.name;im.src=layer.url;a.href=layer.url;
      a.target="_blank";a.rel="noopener";a.append(im);
      const name = layer.name==="Source remainder" ? "未归类原图区域" : layer.name;
      const caption=element("figcaption",name+" ");
      const save=element("a","下载");save.href=layer.url;save.download=name+".png";caption.append(save);
      f.append(a,caption);target.append(f);
    }
  }
  $("lyGenerated").onclick=()=>gallery(true);
  $("lyVisible").onclick=()=>gallery(false);
  gallery(Boolean(generated.length));
  $("lyResults").hidden=false;
}

function setupPlan(form) {
  const {layers, plan} = form.elements;
  function validate() {
    const lines = plan.value.split(/\r?\n/).filter(s=>s.trim()).length;
    $("lyCount").textContent = lines ? `${lines} / ${layers.value} 层` : "留空自动分层";
    plan.setCustomValidity(lines && lines !== Number(layers.value) ?
      `请填写 ${layers.value} 行描述，或全部留空。` : "");
  }
  layers.oninput = plan.oninput = validate;
  validate();
}

export async function mount(basket, showJob, preferred) {
  const page = $("layersPage");
  const query = "?basket=" + encodeURIComponent(basket.basket_id);
  const pendingKey = "manga_layer_pending:" + basket.basket_id;
  const input = $("lyInput"), form = $("lyForm"), status = $("lyStatus");
  const sources = $("layerSources"), history = $("lyHistory");
  setupPlan(form);
  let pending = JSON.parse(localStorage.getItem(pendingKey) || "null");
  let outputs = [], uploads = [], listed = [], displayVersion = 0;
  const search = basket.items.map(i => ({
    label:i.rel_path, preview:i.preview, candidate:[i.workspace_id,i.dataset_id,i.image_id]
  }));
  let group = basket.uploadOnly ? "upload" : search.length || preferred ? "search" : "outputs";
  $("lyStop").onclick=async ()=>{
    if (!pending) return;
    try { await request("/api/manga/jobs/"+pending.job.job_id+"/stop",{method:"POST"}); }
    catch(err){status.textContent=err.message;}
  };
  function select() {
    const item = listed[input.selectedIndex];
    $("lyPreview").hidden = !item;
    if (item) $("lyPreview").src = item.preview;
    else $("lyPreview").removeAttribute("src");
    $("lyEmpty").hidden = !!item || group==="upload";
    $("lyRemove").hidden = !item?.key;
    $("lyRun").disabled = !item || !!pending;
    $("lyStop").hidden = !pending;
  }
  function drawSources() {
    sources.replaceChildren();
    for (const [id,label,count] of [["search","搜索候选",search.length],["outputs","工作流成图",outputs.length],["upload","本地图片",null]]) {
      const b = element("button",count===null ? label : label+" ("+count+")");
      b.setAttribute("aria-pressed",String(group===id));
      b.onclick = () => { group=id;drawSources(); };
      sources.append(b);
    }
    listed = {search,outputs,upload:uploads}[group];
    $("lyUploadWrap").hidden = group!=="upload";
    input.hidden = group==="upload";
    input.replaceChildren(...listed.map((item,i)=>new Option(item.label,String(i))));
    if (!listed.length) input.add(new Option("暂无候选",""));
    if (preferred && group === "search") {
      const index = listed.findIndex(i=>JSON.stringify(i.candidate) === JSON.stringify(preferred));
      if (index>=0) input.selectedIndex = index;
      preferred = null;
    }
    input.disabled = !listed.length;
    select();
  }
  async function display(run) {
    const version = ++displayVersion;
    const result = await request(base+"/result/"+run);
    if (!page.isConnected || version!==displayVersion) return;
    renderResult(result);
  }
  async function loadHistory(selected) {
    const data = await request(base+"/recent"+query);
    if (!page.isConnected) return;
    history.replaceChildren(...data.items.map(i=>new Option(i.label+" · "+i.run.slice(0,8),i.run)));
    if (selected) history.value=selected;
    if (history.value) await display(history.value);
  }
  async function poll() {
    if (!pending || !page.isConnected) return;
    try {
      const {status: job} = await request("/api/manga/jobs/"+pending.job.job_id);
      if (!page.isConnected) return;
      status.textContent = job.message || "分层进行中";
      if (!["complete","error","stopped"].includes(job.status)) {
        setTimeout(poll,1000);return;
      }
      const run=pending.run;
      pending=null; localStorage.removeItem(pendingKey); select();
      if(job.status==="complete") await loadHistory(run);
    } catch(err) {
      if (!page.isConnected) return;
      status.textContent=err.message;
      // Keep watching through transient network errors.
      if (pending) setTimeout(poll,3000);
    }
  }
  history.onchange = ()=>display(history.value).catch(err=>status.textContent=err.message);
  input.onchange=select;
  $("lyUpload").onchange=async e=>{
    const file=e.target.files[0];
    if (!file) return;
    const body=new FormData();body.append("file",file);
    try {
      const {key}=await request("/api/manga/image/input",{method:"POST",body});
      if (!page.isConnected) return;
      uploads=[{asset:key,label:file.name,preview:"/api/manga/image/asset/"+key+"/source.png"}];
      drawSources();
    } catch(err) { status.textContent=err.message; }
  };
  $("lyRemove").onclick=async()=>{
    const item=listed[input.selectedIndex];
    if (!item?.key) return;
    try {
      await request(base+"/candidates/"+encodeURIComponent(item.key)+query,{method:"DELETE"});
      if (!page.isConnected) return;
      outputs=outputs.filter(i=>i.key!==item.key);drawSources();
    } catch(err) { status.textContent=err.message; }
  };
  form.onsubmit=async e=>{
    e.preventDefault();
    const item=listed[input.selectedIndex];
    if (!item || pending) return;
    $("lyRun").disabled=true;
    const options={};
    for(const [name,value] of new FormData(form)) options[name]=name==="plan"?value:Number(value);
    try {
      const payload=item.asset?{asset:item.asset,label:item.label}:item.key?{key:item.key}:{candidate:item.candidate};
      pending=await request(base+"/run"+query,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...payload,options})});
      localStorage.setItem(pendingKey,JSON.stringify(pending));
      $("lyStop").hidden=false;
      showJob(pending.job);
      await poll();
    } catch(err) { status.textContent=err.message; if(page.isConnected)select(); }
  };
  try {
    const data = await request(base+"/candidates"+query);
    if (!page.isConnected) return;
    outputs=data.items;
    if (basket.uploadOnly) group="upload";
    else if (!preferred && outputs.length) group="outputs";
    else if (!preferred && !search.length) group="upload";
    drawSources();
    await loadHistory();
    if (pending && page.isConnected) poll();
  } catch(err) { status.textContent=err.message; }
}
