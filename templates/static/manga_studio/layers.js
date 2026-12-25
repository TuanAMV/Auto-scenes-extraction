const base = "/api/manga/layers";
const $ = id => document.getElementById(id);
const roles = {
  part:"自由部件",ahoge:"呆毛",fringe:"刘海",lock:"侧发 / 发穗",hair:"后发",ribbons:"发带",
  brows:"眉毛",lashes:"睫毛",iris:"虹膜",white:"眼白",eyes:"整眼",mouth:"嘴",nose:"鼻子",
  face:"脸",ear:"耳朵",cheek:"脸颊",tie:"领结",body:"身体",skirt:"裙摆",arm:"上臂",elbow:"前臂",
  hand:"手掌",leg:"大腿",knee:"小腿",foot:"脚靴",background:"背景"
};
const plans = {
  auto: [],
  portrait: [
    "fringe|Front hair. Bangs framing the face, with hairpins.",
    "brows|Both eyebrows above the eyes.",
    "lashes|Upper eyelashes and eyelid lines of both eyes.",
    "iris|Both irises with pupils and reflections.",
    "white|The two white sclera shapes behind the irises.",
    "mouth|Lips and mouth interior.",
    "face|Face skin, ears, blush, nose and chin without eyes, brows or mouth.",
    "tie|Neckwear and dangling ties.",
    "body|Torso, neck, clothing, arms and hands.",
    "ribbons|Hair bows and trailing ribbons.",
    "hair|Back hair and ponytails behind the shoulders.",
    "background|Background behind the character."
  ],
  hair: [
    "ahoge|The single loose curled hair sprouting from the crown.",
    "ribbons|Hair ornaments, ribbons and dangling tassels.",
    "lock|Long thin locks hanging beside the cheeks.",
    "fringe|Center bangs falling on the forehead.",
    "fringe|Side bangs on the left of the image.",
    "fringe|Side bangs on the right of the image.",
    "face|Face and ears with all facial features.",
    "body|Neck, body and clothes.",
    "hair|Back hair and ponytails.",
    "background|Background behind the subject."
  ],
  body: [
    "hand|Both hands and fingers up to the wrists.",
    "elbow|Both forearms from elbows to wrists with sleeves.",
    "arm|Both upper arms with sleeves from shoulders to elbows.",
    "fringe|Front hair and bangs.",
    "face|Head with complete facial features and ears.",
    "skirt|Skirt from waistband to hem, with pleats and trim.",
    "body|Torso, neck and top without arms or skirt.",
    "foot|Both shoes or feet up to the ankles.",
    "knee|Both lower legs from knees to ankles.",
    "leg|Both thighs from hips to knees.",
    "hair|Back hair behind the body.",
    "background|Background behind the figure."
  ]
};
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
function renderResult(result, refine, bind) {
  const {files, model_layers: generated=[], inference: info, parts=[], empty_parts:empty=[]} = result;
  const assigned=generated.map((_,i)=>result.part_roles?.[i] || "part");
  const count = generated.length || result.layers.length;
  const stats = [result.label, result.size.join(" × "), count+" 层", result.seconds+" 秒"];
  if (info) stats.push("种子 "+info.seed,"显存峰值 "+info.peak_gib+" GiB");
  $("lySummary").textContent = stats.join(" · ");
  const downloads = $("lyDownloads");
  downloads.replaceChildren();
  for (const [key,label] of [
    ["parts_zip","木偶部件 ZIP"],["parts_psd","部件 PSD"],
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
  $("lyParts").hidden = !parts.length;
  $("lyParts").textContent = `木偶部件 (${parts.length})`;
  $("lyPartHelp").hidden = !parts.length && !empty.length;
  $("lyPartHelp").textContent = (parts.length ?
    "部件使用模型画布尺寸，L / R 按画面左右标记。下载 ZIP 后，在木偶工作台「Ming 拆图」中导入。" : "") +
    (empty.length ? " 以下层没有有效主体，未加入部件包："+empty.join("、") : "") +
    (parts.length || empty.length ? " 如有错层，请在「模型补全」中校正角色。" : "");
  function gallery(mode) {
    const model = mode==="model", split = mode==="parts";
    $("lyBindTools").hidden=!model;
    $("lyBindHint").textContent="请对照图片选择实际角色，空层会跳过。重新打包无需推理。";
    $("lyGenerated").setAttribute("aria-pressed",String(model));
    $("lyVisible").setAttribute("aria-pressed",String(mode==="visible"));
    $("lyParts").setAttribute("aria-pressed",String(split));
    const target=$("lyGallery");
    target.replaceChildren();
    const preview = model || split ? {name:"Ming 整图预览",url:files.model_preview}
                          : {name:"图层合成",url:files.composite};
    const layers = [preview,...(split ? parts : model ? generated : result.layers).slice().reverse()];
    if (files.original) layers.unshift({name:"本次输入原图",url:files.original});
    for (const layer of layers) {
      const f=element("figure"), a=element("a"), im=element("img");
      im.loading="lazy";im.alt=layer.name;im.src=layer.url;a.href=layer.url;
      a.target="_blank";a.rel="noopener";a.append(im);
      const name = layer.name==="Source remainder" ? "未归类原图区域" : layer.name;
      const caption=element("figcaption",name+" ");
      if(model && layer.z != null) {
        const pos=generated.length-1-layer.z;
        const select=element("select");
        select.setAttribute("aria-label",`第 ${pos+1} 层实际角色`);
        for(const [value,label] of Object.entries(roles)) select.add(new Option(label,value));
        select.value=assigned[pos];
        select.onchange=()=>{assigned[pos]=select.value;};
        caption.prepend(select);
      }
      const save=element("a","下载");save.href=layer.url;save.download=name+".png";caption.append(save);
      if (layer.z != null) {
        const button=element("button","继续细拆");
        button.onclick=()=>refine(layer);
        caption.append(button);
      }
      f.append(a,caption);target.append(f);
    }
  }
  $("lyGenerated").onclick=()=>gallery("model");
  $("lyVisible").onclick=()=>gallery("visible");
  $("lyParts").onclick=()=>gallery("parts");
  $("lyBind").onclick=async e=>{
    const button=e.currentTarget, hint=$("lyBindHint");
    button.disabled=true;
    hint.textContent="正在生成部件…";
    try {await bind(assigned);}
    catch(err){hint.textContent=err.message;}
    finally {button.disabled=false;}
  };
  gallery(parts.length ? "parts" : generated.length ? "model" : "visible");
  $("lyResults").hidden=false;
}

function setupPlan(form) {
  const {layers, plan} = form.elements;
  const buttons = $("lyPlans").querySelectorAll("button");
  function validate() {
    const lines = plan.value.split(/\r?\n/).filter(s=>s.trim()).length;
    for(const button of buttons) {
      button.setAttribute("aria-pressed",String(plans[button.dataset.plan].join("\n")===plan.value));
    }
    $("lyRoleHelp").hidden = !plan.value.includes("|");
    $("lyCount").textContent = lines ? `${lines} / ${layers.value} 层` : "留空自动分层";
    plan.setCustomValidity(lines && lines !== Number(layers.value) ?
      `请填写 ${layers.value} 行描述，或全部留空。` : "");
  }
  for(const button of buttons) button.onclick=()=>{
    const rows=plans[button.dataset.plan];
    layers.value=rows.length || 4;
    plan.value=rows.join("\n");
    plan.rows=rows.length ? 8 : 4;
    validate();
  };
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
  let outputs = [], uploads = [], details = [], listed = [], displayVersion = 0;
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
    const tabs=[["search","搜索候选",search.length],["outputs","工作流成图",outputs.length],["upload","本地图片",null]];
    if(details.length) tabs.push(["detail","细拆图层",null]);
    for (const [id,label,count] of tabs) {
      const b = element("button",count===null ? label : label+" ("+count+")");
      b.setAttribute("aria-pressed",String(group===id));
      b.onclick = () => { group=id;drawSources(); };
      sources.append(b);
    }
    listed = {search,outputs,upload:uploads,detail:details}[group];
    $("lyUploadWrap").hidden = group!=="upload" && !basket.uploadOnly;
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
    renderResult(result, layer=>{
      details=[{label:layer.name,preview:layer.url,source_layer:{run,name:layer.url.split("/").pop()}}];
      group="detail";
      drawSources();
      $("lyPlans").querySelector('[data-plan="auto"]').click();
      $("lyStatus").textContent="已选中「"+layer.name+"」。请设置细拆方案后开始分层，原结果会保留。";
      form.scrollIntoView({block:"nearest"});
    }, async roles=>{
      await request(`${base}/result/${run}/bind`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({roles})});
      if(page.isConnected && version===displayVersion) await display(run);
    });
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
      if (basket.uploadOnly) group="upload";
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
      const payload=item.source_layer ? {source_layer:item.source_layer,label:item.label} :
        item.asset?{asset:item.asset,label:item.label}:item.key?{key:item.key}:{candidate:item.candidate};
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
