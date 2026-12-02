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
export async function mount(basket, showJob, preferred) {
  const page = $("layersPage");
  const query = "?basket=" + encodeURIComponent(basket.basket_id);
  const pendingKey = "manga_layer_pending:" + basket.basket_id;
  const input = $("lyInput"), form = $("lyForm"), status = $("lyStatus");
  const sources = $("layerSources"), history = $("lyHistory");
  let pending = JSON.parse(localStorage.getItem(pendingKey) || "null");
  let outputs = [], uploads = [], listed = [], displayVersion = 0;
  const search = basket.items.map(i => ({
    label:i.rel_path, preview:i.preview, candidate:[i.workspace_id,i.dataset_id,i.image_id]
  }));
  let group = search.length || preferred ? "search" : "outputs";
  function select() {
    const item = listed[input.selectedIndex];
    $("lyPreview").hidden = !item;
    if (item) $("lyPreview").src = item.preview;
    else $("lyPreview").removeAttribute("src");
    $("lyEmpty").hidden = !!item || group==="upload";
    $("lyRemove").hidden = !item?.key;
    $("lyRun").disabled = !item || !!pending;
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
    input.hidden = group==="upload" && !uploads.length;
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
    $("lySummary").textContent = result.label+" · "+result.size.join(" × ")+" · "+result.layers.length+" 层 · "+result.seconds+" 秒";
    const downloads = $("lyDownloads"), gallery = $("lyGallery");
    downloads.replaceChildren(); gallery.replaceChildren();
    const aligned = Boolean(result.files.original);
    for (const [key,label] of [["psd",aligned ? "下载原像素 PSD" : "下载 PSD"],["model_psd","下载模型补全 PSD"],["composite","合成预览 PNG"],["layers_json","图层清单"]]) {
      if (!result.files[key]) continue;
      const a = element("a",label); a.href=result.files[key]; a.download="";downloads.append(a);
    }
    if (result.psd_error) downloads.append(element("span","PSD 导出失败："+result.psd_error));
    $("lyResultHelp").hidden = !aligned;
    const previews = aligned ? [{name:"本次输入原图",url:result.files.original}] : [];
    for (const layer of [...previews,{name:"图层合成",url:result.files.composite},...result.layers.slice().reverse()]) {
      const f=element("figure"), a=element("a"), im=element("img");
      im.loading="lazy";im.alt=layer.name;im.src=layer.url;a.href=layer.url;
      a.target="_blank";a.rel="noopener";a.append(im);
      const caption=element("figcaption",(layer.name==="Source remainder" ? "未归类原图区域" : layer.name)+" ");
      const save=element("a","下载");save.href=layer.url;save.download=layer.name+".png";caption.append(save);
      f.append(a,caption);gallery.append(f);
    }
    $("lyResults").hidden=false;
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
    for(const field of form.elements) if(field.name) options[field.name]=field.type==="checkbox"?field.checked:Number(field.value);
    try {
      const payload=item.asset?{asset:item.asset,label:item.label}:item.key?{key:item.key}:{candidate:item.candidate};
      pending=await request(base+"/run"+query,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...payload,options})});
      localStorage.setItem(pendingKey,JSON.stringify(pending));
      showJob(pending.job);
      await poll();
    } catch(err) { status.textContent=err.message; if(page.isConnected)select(); }
  };
  try {
    const data = await request(base+"/candidates"+query);
    if (!page.isConnected) return;
    outputs=data.items;
    if (!preferred && outputs.length) group="outputs";
    drawSources();
    await loadHistory();
    if (pending && page.isConnected) poll();
  } catch(err) { status.textContent=err.message; }
}
