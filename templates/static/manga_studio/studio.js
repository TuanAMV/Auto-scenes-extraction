(() => {
  const S = {
    workspace: null,
    dataset: null,
    searchIndex: null,
    searchIndexes: [],
    multiMode: false,
    indexParents: [],
    page: "vectorize",
    cache: {},
    presets: { presets: [], default_preset: null },
    presetData: {},
    basket: { basket_id: localStorage.getItem("manga_studio_basket") || "default", items: [] },
    job: null,
    lastQuery: null,
    modelCapabilities: {
      haruka: ["tags"],
      clip: ["text", "image"],
      evie: ["text"],
      omnievie: ["text", "image"],
    },
  };

  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.success === false) {
      throw new Error(data.error || data.message || `HTTP ${response.status}`);
    }
    return data;
  }

  function fmtBytes(bytes) {
    const n = Number(bytes || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
    return `${(n / 1024 ** 3).toFixed(2)} GB`;
  }

  function checkNumbers(ids) {
    for (const id of ids) {
      const input = $(id);
      if (!input || input.disabled) continue;
      input.required = true;
      if (!input.reportValidity()) throw Error(input.validationMessage);
    }
  }

  function currentDataset() {
    return S.dataset || null;
  }

  function datasetLabel(ds) {
    return `${ds.label || ds.dataset_id} · ${ds.image_count ?? ds.images?.length ?? 0} 张`;
  }

  // ------------------------------------------------------------------
  // Workspaces / datasets
  // ------------------------------------------------------------------
  function populateRange() {
    if (!S.workspace) {
      S.dataset = null;
      populateMangaSelect();
      updateFolderStatus();
      return;
    }
    const datasets = S.workspace.datasets || [];
    const previous = S.dataset?.dataset_id;
    const chosen = datasets.find((ds) => ds.dataset_id === previous) ||
      datasets.find((ds) => ds.type === "source") ||
      datasets[0] || null;
    S.dataset = chosen;
    populateMangaSelect();
    updateFolderStatus();
  }

  function populateMangaSelect() {
    const wrap = $("mangaSelectWrap");
    const select = $("mangaSelect");
    if (!wrap || !select) return;
    if (!S.multiMode || !S.workspace) {
      wrap.hidden = true;
      select.innerHTML = "";
      return;
    }
    const datasets = (S.workspace.datasets || []).filter((ds) => ds.type === "source" || ds.type === "frames");
    wrap.hidden = false;
    select.innerHTML = datasets.map((ds) =>
      `<option value="${esc(ds.dataset_id)}">${esc(ds.label || ds.type)} · ${ds.image_count || 0} 张</option>`).join("");
    if (S.dataset && datasets.some((ds) => ds.dataset_id === S.dataset.dataset_id)) {
      select.value = S.dataset.dataset_id;
    }
    select.onchange = () => {
      const chosen = datasets.find((ds) => ds.dataset_id === select.value);
      if (!chosen) return;
      S.dataset = chosen;
      updateFolderStatus();
      reloadPage();
    };
  }

  function updateFolderStatus() {
    const target = $("folderStatus");
    if (!target) return;
    if (!S.workspace) {
      target.textContent = "尚未载入文件夹。";
      return;
    }
    const count = S.dataset ? (S.dataset.image_count || 0) : 0;
    const indexNames = S.dataset?.indexes ? Object.keys(S.dataset.indexes).join(", ") : "无";
    target.innerHTML = `当前：<b>${esc(S.workspace.name || S.workspace.source_root)}</b><br>` +
      `图片类型：${esc(S.dataset?.label || S.dataset?.type || "-")} · ${count} 张 · 已建索引：${esc(indexNames)}`;
  }

  async function refreshWorkspaceData(render = true) {
    if (!S.workspace) return;
    const data = await api(`/api/manga/workspace/${encodeURIComponent(S.workspace.id)}`);
    S.workspace = data.workspace;
    populateRange();
    if (render) await reloadPage();
  }

  async function refreshCurrent(render = true) {
    if (S.workspace) await refreshWorkspaceData(render);
  }

  async function loadFolder(path, render = true) {
    const folder = String(path || "").trim();
    if (!folder) throw new Error("请填写漫画文件夹路径");
    S.multiMode = Boolean($("multiManga")?.checked);
    const endpoint = S.multiMode ? "/api/manga/scan_multi" : "/api/manga/scan";
    const data = await api(endpoint, { method: "POST", body: JSON.stringify({ path: folder }) });
    const full = await api(`/api/manga/workspace/${encodeURIComponent(data.workspace.id)}`);
    S.workspace = full.workspace;
    const source = S.workspace.datasets || [];
    S.dataset = source.find((ds) => ds.dataset_id === data.dataset?.dataset_id) ||
      source.find((ds) => ds.type === "source") || source[0] || null;
    if ($("scanPath")) $("scanPath").value = S.workspace.source_root || folder;
    populateRange();
    if (render) await reloadPage();
  }

  async function startScanFromInput() {
    try {
      await loadFolder($("scanPath").value, true);
    } catch (error) {
      alert(error.message);
    }
  }

  // ------------------------------------------------------------------
  // Lazy pages
  // ------------------------------------------------------------------
  async function loadPage(name, candidateInput=null) {
    S.presetData = collectPresetData();
    S.page = name;
    document.querySelectorAll(".nav button").forEach((button) => {
      button.classList.toggle("active", button.dataset.page === name);
    });
    if (!S.cache[name]) {
      const response = await fetch(`/api/manga/ui/page/${name}`);
      S.cache[name] = await response.text();
    }
    if (S.page !== name) return;
    const sidebar = {image:"imageSidebar", layers:"layerSidebar"}[name];
    document.querySelectorAll(".sidebar > .side-card").forEach(el => {
      el.hidden = sidebar ? el.id !== sidebar : ["imageSidebar","layerSidebar"].includes(el.id);
    });
    $("iwViewport")?.dispatchEvent(new Event("iw-dispose"));
    $("pageContent").innerHTML = S.cache[name];
    history.replaceState(null, "", `#${name}`);
    if(name === "image") {
      const mod = await import("./image_workflows.js?v=12");
      if(S.page === name) mod.mount(S.workspace,showJob,candidateInput);
    } else if (name === "layers") {
      const mod = await import("./layers.js?v=ming2");
      if (S.page === name) await mod.mount(S.basket,showJob,candidateInput);
    } else {
      const pageRoot = $("pageContent").firstElementChild;
      await initCurrentPage();
      if (pageRoot === $("pageContent").firstElementChild) {
        applyPreset(S.presetData, false);
        if (name === "search" && S.initialQuery) {
          $("searchText").value = S.initialQuery;
          S.initialQuery = null;
          if ($("srcClip").checked) setQueryImage("");
          updateSearchCapabilities();
          await runSearch(1);
        }
      }
    }
  }

  function initCurrentPage() {
    const init = PAGE_INIT[S.page];
    if (init) return init();
  }

  async function reloadPage() {
    delete S.cache[S.page];
    await loadPage(S.page);
  }

  // ------------------------------------------------------------------
  // Job
  // ------------------------------------------------------------------
  function showJob(job) {
    S.job = job;
    $("jobStop").disabled = false;
    $("jobPanel").classList.add("open");
    $("jobTitle").textContent = `${job.job_type} · ${job.job_id}`;
    $("jobPercent").textContent = "0%";
    $("jobBar").style.width = "0%";
    $("jobLog").textContent = "";
    const close = $("jobClose");
    if (close) {
      close.disabled = true;
      close.title = "任务运行中，完成后才能收起";
    }
    const source = new EventSource(`/api/manga/jobs/${job.job_id}/stream`);
    function handlePayload(payload) {
      if (S.job?.job_id !== job.job_id) return;
      if (payload.type === "log") {
        const line = `[${payload.time || ""}] ${payload.message}`;
        $("jobLog").textContent += line + "\n";
        $("jobLog").scrollTop = $("jobLog").scrollHeight;
      } else if (payload.type === "status") {
        const status = payload.status || {};
        const percent = status.percent || 0;
        $("jobPercent").textContent = `${percent}%`;
        $("jobBar").style.width = `${percent}%`;
        if (status.message) $("jobTitle").textContent = status.message;
        if (["complete", "error", "stopped"].includes(status.status)) {
          source.close();
          S.job = null;
          $("jobStop").disabled = true;
          if (close) {
            close.disabled = false;
            close.title = "";
          }
          const resultDatasetId = status.result?.dataset_id;
          if (job.job_type === "script_ocr") {
            $("scriptTextOutput")?.dispatchEvent(new CustomEvent("ocr-status", {detail: {job, status}}));
            return;
          }
          if(["image_workflow","layers"].includes(job.job_type)) return;
          setTimeout(async () => {
            await refreshCurrent(true);
            if (resultDatasetId && S.workspace) {
              const full = await api(`/api/manga/workspace/${encodeURIComponent(S.workspace.id)}`);
              S.workspace = full.workspace;
              const produced = (S.workspace.datasets || []).find((ds) => ds.dataset_id === resultDatasetId);
              if (produced) {
                S.dataset = produced;
                await reloadPage();
              }
            }
          }, 800);
        } else if (job.job_type === "script_ocr") {
          $("scriptTextOutput")?.dispatchEvent(new CustomEvent("ocr-status", {detail: {job, status}}));
        }
      }
    }
    source.onmessage = (event) => {
      let payload;
      try { payload = JSON.parse(event.data); } catch { return; }
      handlePayload(payload);
    };
    source.onerror = () => {
      source.close();
      if (job.job_type !== "script_ocr") return;
      // If the stream drops, keep watching the same job until its result is written.
      const poll = async () => {
        if (S.job?.job_id !== job.job_id) return;
        try {
          const {status} = await api(`/api/manga/jobs/${job.job_id}`);
          handlePayload({type: "status", status});
        } catch {
          $("jobTitle").textContent = "正在重新连接 OCR 任务…";
        }
        if (S.job?.job_id === job.job_id) setTimeout(poll, 2000);
      };
      poll();
    };
  }

  async function startJob(path, payload) {
    const data = await api(path, { method: "POST", body: JSON.stringify(payload) });
    showJob(data.job);
  }

  // ------------------------------------------------------------------
  // Candidates
  // ------------------------------------------------------------------
  function candidateKey(workspaceId, datasetId, imageId) {
    return `${workspaceId}::${datasetId}::${imageId}`;
  }

  function basketKeys() {
    return new Set(S.basket.items.map((item) => candidateKey(item.workspace_id, item.dataset_id, item.image_id)));
  }

  async function loadBasket() {
    try {
      const data = await api(`/api/manga/candidates?basket=${encodeURIComponent(S.basket.basket_id)}`);
      S.basket = data.basket;
      localStorage.setItem("manga_studio_basket", S.basket.basket_id);
      renderBasket();
    } catch (error) {
      console.warn(error);
    }
  }

  async function candidateAction(action, payload = {}) {
    const data = await api("/api/manga/candidates", {
      method: "POST",
      body: JSON.stringify({ basket: S.basket.basket_id, action, ...payload }),
    });
    S.basket = data.basket;
    renderBasket();
    markCandidateCards();
    return data;
  }

  function previewMarkup(url, path) {
    if (!url) return `<div class="media-error">原图预览缺失${path ? `：${esc(path)}` : ""}</div>`;
    return `<button class="preview-btn" data-full="${esc(url)}">
      <img src="${esc(url)}" data-path="${esc(path)}" alt="${esc(path)}" loading="lazy">
    </button>`;
  }

  function renderBasket() {
    const count = S.basket.items?.length || 0;
    $("candidateCount").textContent = String(count);
    $("candidateSummary").textContent = String(count);
    $("candidateProcess").disabled=!count;
    $("candidateList").innerHTML = (S.basket.items || []).map((item,index) => `
      <div class="candidate-item">
        ${previewMarkup(item.preview || "", item.rel_path)}
        <div class="meta">${esc(item.rel_path)}</div>
        <label><input type="checkbox" data-batch-candidate="${index}"> 选入批次</label>
        <button class="process-candidate" data-process-candidate="${index}">处理此图</button>
        <button data-layer-candidate="${index}">用于分层</button>
        <button data-remove-candidate data-workspace="${esc(item.workspace_id)}" data-dataset="${esc(item.dataset_id)}" data-image="${esc(item.image_id)}">移除</button>
      </div>
    `).join("") || '<div class="empty">暂无候选</div>';
  }

  function markCandidateCards() {
    const keys = basketKeys();
    document.querySelectorAll("[data-candidate-add]").forEach((button) => {
      const selected = keys.has(candidateKey(button.dataset.workspace, button.dataset.dataset, button.dataset.image));
      button.closest(".card")?.classList.toggle("selected", selected);
      button.textContent = selected ? "已加入候选" : "加入候选";
    });
  }

  function openCandidateDrawer(open) {
    $("candidateDrawer").classList.toggle("open", open);
    $("candidateBackdrop").classList.toggle("open", open);
  }

  // ------------------------------------------------------------------
  // Vectorize
  // ------------------------------------------------------------------
  function renderIndexStatus() {
    const target = $("vecStatus");
    if (!target) return;
    const dataset = currentDataset();
    if (!dataset) {
      target.innerHTML = "请先在左侧载入漫画文件夹。";
      return;
    }
    const indexes = dataset.indexes || {};
    const rows = ["haruka", "clip", "evie", "omnievie"].map((key) => {
      const meta = indexes[key];
      const ok = meta && meta.fingerprint === dataset.fingerprint;
      const label = { haruka: "Haruka 标签", clip: "CLIP", evie: "EVIE", omnievie: "OmniEVIE" }[key];
      return `<tr><td>${label}</td><td>${ok ? '<span class="badge ok">已索引</span>' : '<span class="badge warn">未索引/过期</span>'}</td>
        <td>${meta?.count ?? 0}</td><td>${esc(meta?.provider || "-")}</td></tr>`;
    }).join("");
    target.innerHTML = `<div><b>${esc(dataset.label || dataset.dataset_id)}</b> · ${dataset.image_count} 张</div>
      <table class="status-table"><thead><tr><th>数据源</th><th>状态</th><th>数量</th><th>Provider</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  async function initVectorize() {
    if ($("vectorIndexParent")) {
      $("vectorIndexParent").innerHTML = S.dataset
        ? `索引父文件夹：<code>${esc(S.dataset.index_parent || "（待生成）")}</code> · 子文件夹按模型区分`
        : "";
    }
    renderIndexStatus();
    const start = $("vecStart");
    if (start) {
      start.onclick = async () => {
        try {
          if (!S.workspace || !S.dataset) throw new Error("请先选择原图或 Frame 输出文件夹");
          const models = [...document.querySelectorAll('input[name="vecModels"]:checked')].map((item) => item.value);
          if (!models.length) throw new Error("至少选择一个模型");
          if (models.includes("haruka")) checkNumbers(["harukaGeneral","harukaCharacter","harukaCopyright","harukaArtist","harukaRating"]);
          if (models.includes("clip")) checkNumbers(["clipBatch","clipIoWorkers"]);
          const options = {
            incremental: Boolean($("vecIncremental")?.checked),
            haruka: {
              provider: $("harukaProvider")?.value || "tensorrt",
              thresholds: {
                general: Number($("harukaGeneral")?.value ?? 0.35),
                character: Number($("harukaCharacter")?.value ?? 0.35),
                copyright: Number($("harukaCopyright")?.value ?? 0.35),
                artist: Number($("harukaArtist")?.value ?? 0.25),
                year: 0.25,
                rating: Number($("harukaRating")?.value ?? 0.5),
              },
            },
            clip: {
              provider: $("clipProvider")?.value || "tensorrt",
              batch_size: Number($("clipBatch")?.value || 128),
              io_workers: Number($("clipIoWorkers")?.value || 8),
            },
            evie: {
              max_image_side: Number($("evieMaxSide")?.value || 1024),
              dim: Number($("evieDim")?.value || 512),
            },
            omnievie: {
              max_image_side: Number($("omniMaxSide")?.value || 1024),
              dim: Number($("omniDim")?.value || 512),
            },
          };
          await startJob("/api/manga/vectorize", {
            workspace_id: S.workspace.id,
            dataset_id: S.dataset.dataset_id,
            models,
            options,
          });
        } catch (error) {
          alert(error.message);
        }
      };
    }
    try {
      const models = await api("/api/manga/models");
      for (const model of models.models) {
        const box = document.querySelector(`.model-box[data-model="${model.key}"]`);
        if (!box) continue;
        if (!model.available) {
          box.classList.add("unavailable");
          const input = box.querySelector("input");
          if (input) { input.checked = false; input.disabled = true; }
        }
      }
    } catch (error) { console.warn(error); }
  }

  // ------------------------------------------------------------------
  // Frame tools
  // ------------------------------------------------------------------
  function fillFrameDatasetSelect() {
    const select = $("maskDataset");
    if (!select || !S.workspace) return;
    const previous = select.value;
    const frames = (S.workspace.datasets || []).filter((ds) => ds.type === "frames");
    select.innerHTML = '<option value="">请选择 Frame 拆分数据源</option>' +
      frames.map((ds) => `<option value="${esc(ds.dataset_id)}">${esc(datasetLabel(ds))}</option>`).join("");
    if (previous && frames.some((ds) => ds.dataset_id === previous)) select.value = previous;
    else if (frames.length) select.value = frames[0].dataset_id;
  }

  function bindFrameTools() {
    fillFrameDatasetSelect();
    const cropBtn = $("cropBtn");
    const isSource = S.dataset?.type === "source";
    if (cropBtn) {
      cropBtn.disabled = !isSource;
      cropBtn.title = isSource ? "" : "请先选择原图文件夹";
    }
    if (cropBtn) {
      cropBtn.onclick = async () => {
        try {
          if (!S.workspace || !S.dataset) throw new Error("请先选择原图或 Frame 输出文件夹");
          checkNumbers(["cropConf", "cropMargin", "cropMaxPad"]);
          await startJob("/api/manga/frames", {
            workspace_id: S.workspace.id,
            dataset_id: S.dataset.dataset_id,
            provider: $("cropProvider").value,
            conf: Number($("cropConf").value),
            margin: Number($("cropMargin").value),
            max_pad: Number($("cropMaxPad").value),
            output_dir: $("cropOutput").value.trim(),
            crop_text: $("cropText").checked,
            incremental: Boolean($("cropIncremental")?.checked),
          });
        } catch (error) { alert(error.message); }
      };
    }
    const maskBtn = $("maskBtn");
    if (maskBtn) {
      const hasFrames = ($("maskDataset")?.options.length || 0) > 1;
      maskBtn.disabled = !hasFrames;
      maskBtn.title = hasFrames ? "" : "请先在原图上执行 Frame 拆分";
    }
    if (maskBtn) {
      maskBtn.onclick = async () => {
        try {
          const datasetId = $("maskDataset").value;
          if (!S.workspace || !datasetId) throw new Error("请选择 Frame 拆分数据源");
          checkNumbers(["maskConf", "maskIou"]);
          await startJob("/api/manga/masks", {
            workspace_id: S.workspace.id,
            dataset_id: datasetId,
            conf: Number($("maskConf").value),
            iou: Number($("maskIou").value),
            overlay: $("maskOverlay").checked,
          });
        } catch (error) { alert(error.message); }
      };
    }
  }

  async function initFrames() {
    bindFrameTools();
  }

  function initVectorizePage() {
    return initVectorize();
  }

  // ------------------------------------------------------------------
  // Search
  // ------------------------------------------------------------------
  function selectedIndexParents() {
    const select = $("searchIndexParent");
    if (!select) return [];
    const values = new Set(Array.from(select.selectedOptions || []).map((option) => option.value).filter(Boolean));
    return S.indexParents.filter((item) => values.has(item.name));
  }

  function searchSources() {
    return selectedIndexParents().map((item) => ({
      workspace_id: item.source?.workspace_id || "",
      dataset_id: item.source?.dataset_id || "",
      index_parent: item.name,
    })).filter((item) => item.workspace_id && item.dataset_id);
  }

  function searchSource() {
    const sources = searchSources();
    return sources[0] || { workspace_id: "", dataset_id: "", index_parent: "" };
  }

  function applySearchIndexes(parents) {
    const selected = parents || [];
    S.searchIndexes = selected;
    S.searchIndex = selected[0] || null;
    const missing = selected.filter((item) => item.source_exists === false);
    S.relinkTarget = missing[0] || null;
    const relink = $("searchRelink");
    if (relink) relink.hidden = !missing.length;
    const available = new Set(selected.flatMap((item) => item.models || []));
    const mapping = { haruka: "srcHaruka", clip: "srcClip", evie: "srcEvie", omnievie: "srcOmnievie" };
    for (const [key, id] of Object.entries(mapping)) {
      const input = $(id);
      if (!input) continue;
      const exists = available.has(key);
      input.disabled = !exists;
      input.checked = exists;
      const box = input.closest(".model-box");
      if (box) box.classList.toggle("unavailable", !exists);
    }
    updateSearchCapabilities();
    const status = $("searchIndexStatus");
    if (status) {
      if (!selected.length) status.textContent = "未找到向量索引；请先在向量化页生成。";
      else if (missing.length) status.textContent = `${selected.map((item) => item.name).join(" / ")}：${missing.length} 个原图目录不存在，请重新定位`;
      else if (!available.size) status.textContent = `${selected.map((item) => item.name).join(" / ")}：暂无模型索引`;
      else status.textContent = `${selected.map((item) => item.name).join(" / ")}：可用 ${[...available].join(" / ")}`;
    }
  }

  async function loadIndexParents() {
    const select = $("searchIndexParent");
    if (!select) return;
    select.multiple = true;
    try {
      const data = await api("/api/manga/indexes");
      S.indexParents = data.parents || [];
      select.innerHTML = S.indexParents.length
        ? S.indexParents.map((item) => `<option value="${esc(item.name)}">${esc(item.name)} · ${esc((item.models || []).join(", ") || "无索引")}</option>`).join("")
        : '<option value="">暂无向量文件夹</option>';
      const current = S.indexParents.find((item) => item.source?.dataset_id === S.dataset?.dataset_id) ||
        S.indexParents.find((item) => (item.models || []).length) ||
        S.indexParents[0] || null;
      if (current) select.value = current.name;
      applySearchIndexes(selectedIndexParents());
    } catch (error) {
      select.innerHTML = '<option value="">索引读取失败</option>';
      const status = $("searchIndexStatus");
      if (status) status.textContent = error.message;
      applySearchIndexes([]);
    }
  }

  async function runSearch(page = 1) {
    const targets = searchSources();
    if (!targets.length) { alert("请先选择漫画向量文件夹"); return; }
    try { checkNumbers(["tagMinScore", "wHaruka", "wClip", "wEvie", "wOmnievie"]); }
    catch (error) { $("searchStatus").textContent = error.message; return; }
    const tags = $("searchTags").disabled ? [] : $("searchTags").value.split(",").map((item) => item.trim()).filter(Boolean);
    const searchText = $("searchText").disabled ? "" : $("searchText").value.trim();
    const searchImage = $("searchImage").disabled ? "" : $("searchImage").value.trim();
    const params = {
      targets: targets.map((item) => ({ workspace_id: item.workspace_id, dataset_id: item.dataset_id, name: item.index_parent })),
      text: searchText,
      image_path: searchImage,
      tags_all: $("tagMode").value === "all" ? tags : [],
      tags_any: $("tagMode").value === "any" ? tags : [],
      tag_min_score: $("tagMinScore").disabled ? 0 : Number($("tagMinScore").value || 0),
      sources: {
        ...Object.fromEntries(["Haruka", "Clip", "Evie", "Omnievie"].map(name => {
          const enabled = $("src" + name).checked;
          return [name.toLowerCase(), enabled ? {enabled, weight: $("w" + name).valueAsNumber} : {enabled}];
        })),
      },
      fusion: "rrf",
      page,
      page_size: 50,
    };
    $("searchStatus").textContent = "搜索中…";
    $("searchSummary").textContent = "搜索中…";
    $("searchResults").innerHTML = '<div class="empty">正在加载搜索结果…</div>';
    $("searchBtn").disabled = true;
    $("searchBtn").textContent = "搜索中…";
    try {
      const data = await api("/api/manga/search", { method: "POST", body: JSON.stringify(params) });
      S.lastQuery = { text: params.text, tags, image_path: params.image_path, tags_mode: $("tagMode").value,
        tag_min_score: params.tag_min_score, sources: params.sources, fusion: params.fusion, targets: params.targets };
      renderSearchResults(data);
      $("searchStatus").textContent = "";
    } catch (error) {
      $("searchStatus").textContent = error.message;
      $("searchResults").innerHTML = `<div class="empty">${esc(error.message)}</div>`;
    } finally {
      $("searchBtn").disabled = false;
      $("searchBtn").textContent = "搜索";
    }
  }

  function renderSearchResults(data) {
    $("searchSummary").textContent = `${data.total} 条 · 第 ${data.page}/${data.pages} 页`;
    const keys = basketKeys();
    const fallbackDataset = S.searchIndex?.source?.dataset_id || "";
    const fallbackWorkspace = S.searchIndex?.source?.workspace_id || "";
    $("searchResults").innerHTML = (data.items || []).map((item) => {
      const itemDataset = item.dataset_id || fallbackDataset;
      const itemWorkspace = item.workspace_id || fallbackWorkspace;
      const selected = keys.has(candidateKey(itemWorkspace, itemDataset, item.image_id));
      const tags = (item.tags || []).map((tag) => `<span class="tag">${esc(tag.tag)}</span>`).join("");
      const scores = Object.entries(item.sources || {}).map(([key, value]) =>
        `${esc(key)} ${Number(value.score).toFixed(3)}`).join(" · ");
      return `<article class="card${selected ? " selected" : ""}" data-image="${esc(item.image_id)}">
        ${previewMarkup(item.preview_url, item.rel_path)}
        <div class="card-body">
          <div class="path">${esc(item.rel_path)}</div>
          <div class="score">融合 ${Number(item.fused_score).toFixed(4)}</div>
          <div class="score">${esc(scores)}</div>
          <div class="tags">${tags}</div>
          <button class="candidate-btn" data-candidate-add data-dataset="${esc(itemDataset)}" data-workspace="${esc(itemWorkspace)}" data-image="${esc(item.image_id)}" data-path="${esc(item.rel_path)}" data-preview="${esc(item.preview_url)}">${selected ? "已加入候选" : "加入候选"}</button>
        </div>
      </article>`;
    }).join("") || '<div class="empty">没有结果</div>';
    const pager = $("searchPager");
    pager.innerHTML = "";
    if (data.pages > 1) {
      const prev = document.createElement("button");
      prev.textContent = "上一页";
      prev.disabled = data.page <= 1;
      prev.onclick = () => runSearch(data.page - 1);
      const info = document.createElement("span");
      info.textContent = `${data.page} / ${data.pages}`;
      const next = document.createElement("button");
      next.textContent = "下一页";
      next.disabled = data.page >= data.pages;
      next.onclick = () => runSearch(data.page + 1);
      pager.append(prev, info, next);
    }
    markCandidateCards();
  }

  async function addCandidateFromButton(button) {
    const workspaceId = button.dataset.workspace || searchSource().workspace_id;
    if (!workspaceId || !button.dataset.dataset) return;
    const context = {
      ...S.lastQuery,
      query_type: S.lastQuery?.image_path ? "image" : S.lastQuery?.tags?.length ? "tag" : "text",
      text: S.lastQuery?.text || "",
      tags: S.lastQuery?.tags || [],
      added_at: new Date().toISOString(),
    };
    await candidateAction("add", {
      workspace_id: workspaceId,
      dataset_id: button.dataset.dataset,
      image_id: button.dataset.image,
      rel_path: button.dataset.path || "",
      preview_url: button.dataset.preview || "",
      context,
    });
  }

  function updateSearchCapabilities() {
    const keys = {
      haruka: $("srcHaruka")?.checked,
      clip: $("srcClip")?.checked,
      evie: $("srcEvie")?.checked,
      omnievie: $("srcOmnievie")?.checked,
    };
    const caps = new Set();
    for (const name of ["Haruka", "Clip", "Evie", "Omnievie"]) $("w" + name).disabled = !keys[name.toLowerCase()];
    for (const [key, enabled] of Object.entries(keys)) {
      if (enabled) (S.modelCapabilities[key] || []).forEach((cap) => caps.add(cap));
    }
    const textAllowed = caps.has("text");
    const imageAllowed = caps.has("image");
    const tagAllowed = caps.has("tags");
    let textDisabled = !textAllowed;
    let imageDisabled = !imageAllowed;
    const clipOn = Boolean(keys.clip);
    const hasText = Boolean($("searchText")?.value.trim());
    const hasImage = Boolean($("searchImage")?.value.trim());
    if (clipOn) {
      if (hasImage) textDisabled = true;
      else if (hasText) imageDisabled = true;
    }
    if ($("searchText")) $("searchText").disabled = textDisabled;
    if ($("searchImage")) $("searchImage").disabled = imageDisabled;
    if ($("pickQueryImage")) $("pickQueryImage").disabled = imageDisabled;
    if ($("searchTags")) $("searchTags").disabled = !tagAllowed;
    if ($("tagMode")) $("tagMode").disabled = !tagAllowed;
    if ($("tagMinScore")) $("tagMinScore").disabled = !tagAllowed;
    const note = $("searchCapabilityNote");
    if (!note) return;
    if (!Object.values(keys).some(Boolean)) {
      note.textContent = "未选择数据源：查询框已锁定";
    } else if (keys.evie && !keys.clip && !keys.omnievie && !keys.haruka) {
      note.textContent = "EVIE 仅支持文本查询；图片搜索已锁定";
    } else if (keys.haruka && !keys.clip && !keys.evie && !keys.omnievie) {
      note.textContent = "Haruka 仅支持标签查询；文本/图片已锁定";
    } else {
      const clipMode = clipOn ? (hasImage ? "图片" : hasText ? "文本" : "文本/图片二选一") : "";
      note.textContent = `可用查询：${[tagAllowed ? "标签" : "", textAllowed ? "文本" : "", imageAllowed ? "图片" : ""].filter(Boolean).join(" / ") || "无"}${clipOn ? `；CLIP 当前模式：${clipMode}（避免图文组合，需关闭 CLIP 才能用 Omni 图文）` : ""}`;
    }
  }

  function setQueryImage(path) {
    const value = String(path || "").trim();
    const input = $("searchImage");
    if (input) input.value = value;
    const image = $("queryImagePreview");
    const empty = $("queryImageEmpty");
    const button = $("pickQueryImage");
    if (!image || !empty) return;
    if (!value) {
      image.hidden = true;
      image.removeAttribute("src");
      image.removeAttribute("data-path");
      empty.hidden = false;
      empty.textContent = "未选择查询图片";
      if (button) button.textContent = "选择图片";
      return;
    }
    image.hidden = false;
    empty.hidden = true;
    image.dataset.path = value;
    image.src = `/api/manga/query-image?path=${encodeURIComponent(value)}&t=${Date.now()}`;
    if (button) button.textContent = "更换图片";
  }

  async function initSearch() {
    try {
      const models = await api("/api/manga/models");
      S.modelCapabilities = Object.fromEntries(models.models.map((m) => [m.key, m.capabilities || []]));
    } catch (error) { console.warn(error); }
    for (const id of ["srcHaruka", "srcClip", "srcEvie", "srcOmnievie"]) {
      const input = $(id);
      if (input) input.addEventListener("change", updateSearchCapabilities);
    }
    if ($("searchText")) {
      $("searchText").addEventListener("input", () => {
        if ($("srcClip")?.checked && $("searchText").value.trim()) setQueryImage("");
        updateSearchCapabilities();
      });
    }
    const searchBtn = $("searchBtn");
    if (searchBtn) searchBtn.onclick = () => runSearch(1);
    const indexSelect = $("searchIndexParent");
    if (indexSelect) {
      indexSelect.onchange = () => applySearchIndexes(selectedIndexParents());
    }
    const relink = $("searchRelink");
    if (relink) {
      relink.onclick = async () => {
        if (!S.relinkTarget?.source) return;
        try {
          const picked = await api("/pick_directory", { method: "POST", body: "{}" });
          if (!picked.success) return;
          await api("/api/manga/relocate", {
            method: "POST",
            body: JSON.stringify({
              workspace_id: S.relinkTarget.source.workspace_id,
              dataset_id: S.relinkTarget.source.dataset_id,
              new_root: picked.path,
            }),
          });
          await loadIndexParents();
        } catch (error) {
          alert(error.message);
        }
      };
    }
    await loadIndexParents();
    const pick = $("pickQueryImage");
    if (pick) {
      pick.onclick = async () => {
        try {
          const data = await api("/pick_file", { method: "POST", body: "{}" });
          if (data.success) {
            setQueryImage(data.path);
            if ($("srcClip")?.checked) $("searchText").value = "";
            updateSearchCapabilities();
          }
        } catch (error) { alert(error.message); }
      };
    }
    const clearQuery = $("clearQueryImage");
    if (clearQuery) {
      clearQuery.onclick = () => {
        setQueryImage("");
        updateSearchCapabilities();
      };
    }
  }

  // ------------------------------------------------------------------
  // Script OCR / reading order
  // ------------------------------------------------------------------
  function scriptComparison(group, groupIndex) {
    const w = group.width, h = group.height, url = esc(group.preview_url), name = esc(group.source);
    const label = "原图：" + name + "（点击放大）";
    const marks = [], rows = [];
    group.lines.forEach((line, index) => {
      const n = index + 1, box = group.boxes?.[index];
      let crop = '<span class="hint">无定位信息</span>';
      if (url && w > 0 && h > 0 && box?.length === 4 && box.every(Number.isFinite)) {
        const [x,y,r,b] = box;
        marks.push(`<span aria-hidden="true" class="script-mark" style="left:${100*x/w}%;top:${100*y/h}%;width:${100*(r-x)/w}%;height:${100*(b-y)/h}%">
          <span class="script-num" style="${y/h < .11 ? 'top:0' : 'bottom:100%'}">${n}</span></span>`);
        const pad = Math.min(12, Math.max(4, Math.min(r-x, b-y)*.12));
        const left = Math.max(0,x-pad), top = Math.max(0,y-pad);
        const cw = Math.min(w,r+pad)-left, ch = Math.min(h,b+pad)-top;
        const view = [left, top, cw, ch].join(" "), clip = `script-clip-${groupIndex}-${n}`;
        crop = `<svg class="script-zoom" viewBox="${view}" role="img" aria-label="原图第 ${n} 处文字">
          <defs><clipPath id="${clip}"><rect x="${left}" y="${top}" width="${cw}" height="${ch}"/></clipPath></defs>
          <image href="${url}" width="${w}" height="${h}" preserveAspectRatio="none" clip-path="url(#${clip})"/></svg>`;
      }
      rows.push(`<div class="script-pair"><div class="script-detail"><span class="script-num">${n}</span>${crop}</div><div class="script-transcript">${esc(line)}</div></div>`);
    });
    const preview = url ? `<button type="button" class="script-page" data-full="${url}" data-title="${name}" aria-label="${label}" title="点击查看无标注原图">
        <img loading="lazy" src="${url}" alt="${name}" data-path="${name}">${marks.join("")}</button>` : "";
    return `<article class="script-excerpt"><h3>${name}</h3><div class="script-compare">
      <div><div class="script-heading">原图 · 定位</div>${preview}<span class="hint script-missing" ${url ? 'hidden' : ''}>原图不可用</span></div>
      <div><div class="script-pair script-heading"><span>原图局部</span><span>OCR 文字</span></div>${rows.join("")}</div></div></article>`;
  }

  async function initScript() {
    const select = $("scriptTextOutput"), start = $("scriptStart"), status = $("scriptStatus");
    const summary = $("scriptSummary"), note = $("scriptResult");
    const preview = $("scriptPreviewBook"), previewWrap = $("scriptPreviewBookWrap");
    if (!preview || !select.multiple) {
      status.textContent = "请重启 Manga Studio 并刷新页面以使用漫画多选。";
      start.disabled = true;
      return;
    }
    const memoryKey = "studio-script:" + (S.dataset?.dataset_id || "independent");
    let outputs = [], revision = 0, submitting = false, runMessage = "";
    const selected = () => Array.from(select.selectedOptions, option => option.value);
    const current = () => outputs.find(o => o.name === preview.value);
    const drawControls = () => {
      const count = select.selectedOptions.length;
      start.disabled = !count || submitting || S.job?.job_type === "script_ocr";
      start.textContent = count ? "开始 OCR + 排序（" + count + " 部）" : "开始 OCR + 排序";
      status.textContent = runMessage || (!outputs.length ? "请先在 Frame 拆分页输出文字裁切。" :
        count ? "已选 " + count + " 部。" : "请选择至少一部漫画。");
    };
    async function showScript(item) {
      const ticket = ++revision;
      summary.textContent = "";
      if (!item) { note.textContent = "选中漫画后可在这里查看结果。"; return; }
      if (!item.script_exists) {
        note.textContent = item.failure ? "本次识别失败：" + item.failure : "此部尚无已保存的 OCR 结果。";
        return;
      }
      note.textContent = "正在读取结果摘录…";
      try {
        const data = await api("/api/manga/script-preview?" + new URLSearchParams({name:item.name}), {cache:"no-store"});
        if (ticket !== revision) return;
        summary.textContent = data.image_count + " 张原图 · " + data.text_count + " 条 OCR 记录";
        const groups = data.excerpts.map(scriptComparison).join("");
        const versionHint = data.excerpts.length && !("preview_url" in data.excerpts[0])
          ? '<p class="hint">当前服务仍在使用旧版摘录接口，请重启 Manga Studio 以显示原图。</p>' : "";
        note.innerHTML = (item.failure ? '<p class="hint">本次识别失败：' + esc(item.failure) + '。下方是此前保存的剧本。</p>' : '') +
          '<div>输出路径：<code class="script-output-path">' + esc(data.path) + '</code></div>' +
          versionHint + (groups || '<p class="hint">没有识别到非空文字。</p>');
      } catch (error) {
        if (ticket === revision) note.textContent = "读取剧本摘录失败：" + error.message;
      }
    }
    function updatePreviewList() {
      const previous = preview.value, names = new Set(selected());
      const books = outputs.filter(o => names.has(o.name));
      preview.replaceChildren(...books.map(o => new Option((o.label || o.name) +
        (o.failure ? " · 本次失败" : o.script_exists ? " · 已保存" : " · 暂无结果"), o.name)));
      if (names.has(previous)) preview.value = previous;
      previewWrap.hidden = books.length < 2;
    }
    preview.onchange = () => showScript(current());
    select.onchange = () => {
      sessionStorage.setItem(memoryKey, JSON.stringify(selected()));
      updatePreviewList(); drawControls(); showScript(current());
    };
    select.addEventListener("ocr-status", ({detail:{job, status:state}}) => {
      const saved = state.result?.outputs || {}, failures = state.result?.failures || {};
      let changed = false, refreshBook = false;
      for (const item of outputs) {
        const savedBook = saved[item.name], failure = failures[item.name];
        if ((savedBook || failure) && item.handledJob !== job.job_id) {
          item.handledJob = job.job_id;
          if (savedBook) item.script_exists = true;
          item.failure = failure || "";
          changed = true;
          if (item.name === preview.value) refreshBook = true;
        }
      }
      if (changed) updatePreviewList();
      if (refreshBook) showScript(current());
      runMessage = state.status === "complete" ? "OCR 完成，已保存 " + Object.keys(saved).length + " 部。"
        : state.status === "stopped" ? "已停止；已写入的剧本保留。"
        : state.message || "正在运行 OCR…";
      drawControls();
    });
    start.onclick = async () => {
      const names = selected();
      if (!names.length || submitting) return;
      try {
        checkNumbers(["scriptBatch", "scriptMaxTokens"]);
        submitting = true; runMessage = "正在启动 " + names.length + " 部漫画的 OCR…"; drawControls();
        await startJob("/api/manga/scripts", {
          text_outputs:names, provider:$("scriptProvider").value,
          batch_size:Number($("scriptBatch").value), max_new_tokens:Number($("scriptMaxTokens").value),
          sort_mode:$("scriptSortMode").value,
        });
      } catch (error) {
        runMessage = "未能启动 OCR：" + error.message;
      } finally {
        submitting = false; drawControls();
      }
    };
    try {
      outputs = (await api("/api/manga/scripts/text-manifests", {cache:"no-store"})).texts || [];
      select.replaceChildren(...outputs.map(item => new Option((item.label || item.name) + " · " + item.image_count + " 张原图 / " + item.text_count + " 个框", item.name)));
      const raw = sessionStorage.getItem(memoryKey);
      let remembered;
      try { remembered = JSON.parse(raw); } catch { remembered = raw ? [raw] : null; }
      let names = new Set(Array.isArray(remembered) ? remembered : []);
      if ((!Array.isArray(remembered) || remembered.length) && !outputs.some(o => names.has(o.name))) {
        const first = outputs.find(o => o.source_dataset_id === S.dataset?.dataset_id) || outputs[0];
        names = new Set(first ? [first.name] : []);
      }
      for (const option of select.options) option.selected = names.has(option.value);
      updatePreviewList(); drawControls(); await showScript(current());
    } catch (error) {
      status.textContent = "读取文字裁切集失败：" + error.message; note.textContent = ""; start.disabled = true;
    }
  }

  // ------------------------------------------------------------------
  // Storage / presets
  // ------------------------------------------------------------------
  async function loadStorage() {
    try {
      const data = await api("/api/manga/storage");
      const stats = $("storageStats");
      if (stats) {
        stats.innerHTML = [
          ["磁盘总量", fmtBytes(data.total)],
          ["剩余", fmtBytes(data.free)],
          ["output 占用", fmtBytes(data.output_size)],
          ["文件夹记录", fmtBytes(data.workspace_size)],
          ["任务日志", fmtBytes(data.job_size)],
          ["临时文件", fmtBytes(data.temp_size)],
          ["向量索引", fmtBytes(data.index_size)],
          ["TRT 缓存", fmtBytes(data.trt_size)],
        ].map(([label, value]) => `<div class="model-box"><div class="muted small">${label}</div><div><b>${value}</b></div></div>`).join("");
      }
      const ws = $("storageWorkspaces");
      if (ws) {
        ws.innerHTML = (data.workspaces || []).map((item) =>
          `<div class="row"><span>${esc(item.name)}</span><span class="muted">${fmtBytes(item.size)}</span>
          <button class="danger" data-clean-ws="${esc(item.id)}">删除文件夹记录</button></div>`).join("");
      }
      updateDisk(data);
    } catch (error) { console.warn(error); }
  }

  function updateDisk(data = null) {
    const target = $("diskInfo");
    if (!target) return;
    if (!data) {
      api("/api/manga/storage").then((info) => updateDisk(info)).catch(() => {});
      return;
    }
    target.textContent = `磁盘剩余 ${fmtBytes(data.free)} / ${fmtBytes(data.total)}`;
  }

  async function initStorage() {
    loadStorage();
    const models = await api("/api/manga/models").catch(() => ({ models: [] }));
    const target = $("modelAvailability");
    if (target) {
      target.innerHTML = models.models.map((model) =>
        `<span class="badge ${model.available ? "ok" : "err"}" style="margin-right:8px">${esc(model.label)} ${model.available ? "可用" : "缺失"}</span>`).join("");
    }
    $("storageRefresh")?.addEventListener("click", loadStorage);
    $("cleanTemp")?.addEventListener("click", async () => {
      const data = await api("/api/manga/storage/cleanup", { method: "POST", body: JSON.stringify({ target: "temp" }) });
      alert(`已释放 ${fmtBytes(data.freed)}`);
      loadStorage();
    });
    $("cleanJobs")?.addEventListener("click", async () => {
      const data = await api("/api/manga/storage/cleanup", { method: "POST", body: JSON.stringify({ target: "jobs" }) });
      alert(`已释放 ${fmtBytes(data.freed)}`);
      loadStorage();
    });
    $("storageWorkspaces")?.addEventListener("click", async (event) => {
      const button = event.target.closest("[data-clean-ws]");
      if (!button) return;
      if (!confirm("确定删除文件夹记录（含索引）")) return;
      await api("/api/manga/storage/cleanup", { method: "POST", body: JSON.stringify({ target: "workspace", workspace_id: button.dataset.cleanWs }) });
      if (S.workspace?.id === button.dataset.cleanWs) { S.workspace = null; S.dataset = null; populateRange(); }
      loadStorage();
    });
  }

  // ------------------------------------------------------------------
  // Presets
  // ------------------------------------------------------------------
  function collectPresetData() {
    const value = (id) => $(id)?.value ?? "";
    const checked = (id) => Boolean($(id)?.checked);
    const data = { ...S.presetData,
      scanPath: value("scanPath"),
      multiManga: checked("multiManga"),
    };
    if ($("vecIncremental")) data.vectorize = {
        models: [...document.querySelectorAll('input[name="vecModels"]:checked')].map((item) => item.value),
        options: {
          incremental: checked("vecIncremental"),
          haruka: {
            provider: value("harukaProvider"),
            thresholds: {
              general: value("harukaGeneral"), character: value("harukaCharacter"),
              copyright: value("harukaCopyright"), artist: value("harukaArtist"),
              rating: value("harukaRating"),
            },
          },
          clip: { provider: value("clipProvider"), batch_size: value("clipBatch"), io_workers: value("clipIoWorkers") },
          evie: { max_image_side: value("evieMaxSide"), dim: value("evieDim") },
          omnievie: { max_image_side: value("omniMaxSide"), dim: value("omniDim") },
        },
      };
    if ($("searchTags")) data.search = {
        indexes: selectedIndexParents().map(i => i.name),
        image: value("searchImage"),
        text: value("searchText"),
        tags: value("searchTags"),
        tagMode: value("tagMode"),
        tagMinScore: value("tagMinScore"),
        weights: {
          haruka: value("wHaruka"), clip: value("wClip"),
          evie: value("wEvie"), omnievie: value("wOmnievie"),
        },
        sources: {
          haruka: checked("srcHaruka"), clip: checked("srcClip"),
          evie: checked("srcEvie"), omnievie: checked("srcOmnievie"),
        },
      };
    if ($("cropConf")) data.frames = {
        provider: value("cropProvider"), conf: value("cropConf"), margin: value("cropMargin"),
        max_pad: value("cropMaxPad"), output_dir: value("cropOutput"),
        crop_text: checked("cropText"), incremental: checked("cropIncremental"),
        mask_conf: value("maskConf"), mask_iou: value("maskIou"),
        mask_overlay: checked("maskOverlay"),
      };
    if ($("scriptBatch")) data.script = {
      provider: value("scriptProvider"), batch: value("scriptBatch"),
      tokens: value("scriptMaxTokens"), sort: value("scriptSortMode"),
    };
    return data;
  }

  function applyPreset(data, global = true) {
    if (!data || typeof data !== "object") return;
    if (global && data.scanPath !== undefined) $("scanPath").value = data.scanPath;
    if (global && data.multiManga !== undefined) $("multiManga").checked = data.multiManga;
    if (data.vectorize?.models) {
      const active = new Set(data.vectorize.models);
      document.querySelectorAll('input[name="vecModels"]').forEach((input) => { input.checked = !input.disabled && active.has(input.value); });
    }
    const vo = data.vectorize?.options || {};
    if ($("vecIncremental") && vo.incremental !== undefined) $("vecIncremental").checked = Boolean(vo.incremental);
    for (const [id, value] of Object.entries({
      harukaProvider: vo.haruka?.provider,
      harukaGeneral: vo.haruka?.thresholds?.general,
      harukaCharacter: vo.haruka?.thresholds?.character,
      harukaCopyright: vo.haruka?.thresholds?.copyright,
      harukaArtist: vo.haruka?.thresholds?.artist,
      harukaRating: vo.haruka?.thresholds?.rating,
      clipProvider: vo.clip?.provider,
      clipBatch: vo.clip?.batch_size,
      clipIoWorkers: vo.clip?.io_workers,
      evieMaxSide: vo.evie?.max_image_side,
      evieDim: vo.evie?.dim,
      omniMaxSide: vo.omnievie?.max_image_side,
      omniDim: vo.omnievie?.dim,
    })) {
      if (value !== undefined && value !== null && value !== "" && $(id)) $(id).value = value;
    }
    if (data.search) {
      if ($("searchIndexParent") && data.search.indexes?.length) {
        const select = $("searchIndexParent"), names = new Set(data.search.indexes);
        if ([...select.options].some(o => names.has(o.value))) {
          for (const o of select.options) o.selected = names.has(o.value);
          applySearchIndexes(selectedIndexParents());
        }
      }
      if ($("searchImage") && data.search.image !== undefined) setQueryImage(data.search.image);
      if ($("searchText")) $("searchText").value = data.search.text || "";
      if ($("searchTags")) $("searchTags").value = data.search.tags || "";
      if ($("tagMode")) $("tagMode").value = data.search.tagMode || "all";
      if ($("tagMinScore") && data.search.tagMinScore !== undefined) $("tagMinScore").value = data.search.tagMinScore;
      const map = { haruka: "srcHaruka", clip: "srcClip", evie: "srcEvie", omnievie: "srcOmnievie" };
      for (const [key, id] of Object.entries(map)) if ($(id) && data.search.sources?.[key] !== undefined) $(id).checked = !$(id).disabled && Boolean(data.search.sources[key]);
      const weightMap = { haruka: "wHaruka", clip: "wClip", evie: "wEvie", omnievie: "wOmnievie" };
      for (const [key, id] of Object.entries(weightMap)) if ($(id) && data.search.weights?.[key] !== undefined) $(id).value = data.search.weights[key];
      if ($("searchTags")) updateSearchCapabilities();
    }
    if (data.script && $("scriptBatch")) {
      for (const [id, key] of Object.entries({scriptProvider:"provider", scriptBatch:"batch", scriptMaxTokens:"tokens", scriptSortMode:"sort"})) {
        if (data.script[key] != null) $(id).value = data.script[key];
      }
    }
    if (data.frames) {
      const f = data.frames;
      if ($("cropProvider")) $("cropProvider").value = f.provider || "cuda";
      if ($("cropConf")) $("cropConf").value = f.conf ?? 0.5;
      if ($("cropMargin")) $("cropMargin").value = f.margin ?? 0.04;
      if ($("cropMaxPad")) $("cropMaxPad").value = f.max_pad ?? 48;
      if ($("cropOutput")) $("cropOutput").value = f.output_dir || "";
      if ($("cropText")) $("cropText").checked = f.crop_text !== false;
      if ($("cropIncremental")) $("cropIncremental").checked = f.incremental !== false;
      if ($("maskConf")) $("maskConf").value = f.mask_conf ?? 0.25;
      if ($("maskIou")) $("maskIou").value = f.mask_iou ?? 0.7;
      if ($("maskOverlay")) $("maskOverlay").checked = Boolean(f.mask_overlay);
    }
  }

  function fillPresetSelect(select) {
    if (!select) return;
    select.innerHTML = '<option value="">—</option>' + (S.presets.presets || []).map((name) =>
      `<option value="${esc(name)}" ${S.presets.default_preset === name ? "selected" : ""}>${esc(name)}</option>`).join("");
  }

  async function loadPresets() {
    try {
      const data = await api("/api/manga/presets");
      S.presets = data;
      fillPresetSelect($("presetSelect"));
    } catch (error) { console.warn(error); }
  }

  async function loadPreset(name) {
    if (!name) return;
    try {
      const data = await api(`/api/manga/presets/${encodeURIComponent(name)}`);
      S.presetData = usablePreset(data.data);
      applyPreset(S.presetData);
    } catch (error) { alert(error.message); }
  }

  function usablePreset(data) {
    const result = {...data};
    // Older saves included empty controls from every unmounted page.
    if (result.frames?.provider === "") delete result.frames;
    if (result.vectorize?.options?.haruka?.provider === "") delete result.vectorize;
    if (result.search?.tagMode === "") delete result.search;
    return result;
  }

  async function savePreset() {
    const name = prompt("预设名称");
    if (!name) return;
    await api("/api/manga/presets", {
      method: "POST",
      body: JSON.stringify({ name, data: collectPresetData(), make_default: false }),
    });
    await loadPresets();
    $("presetSelect").value = name;
  }

  async function setDefaultPreset(name) {
    if (!name) return;
    await api("/api/manga/presets/default", { method: "POST", body: JSON.stringify({ name }) });
    await loadPresets();
  }

  // ------------------------------------------------------------------
  // Lightbox / global events
  // ------------------------------------------------------------------
  function setupLightbox() {
    const box = $("lightbox");
    const image = $("lightboxImg");
    const title = $("lightboxTitle");
    function close() {
      box.classList.remove("open");
      image.removeAttribute("src");
    }
    document.addEventListener("click", (event) => {
      const previewButton = event.target.closest("[data-full]");
      if (previewButton && previewButton.dataset.full) {
        image.src = previewButton.dataset.full;
        title.textContent = previewButton.dataset.title || "预览";
        box.classList.add("open");
        return;
      }
      if (event.target === box || event.target === image) close();
    });
    $("lightboxClose").onclick = close;
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && box.classList.contains("open")) close();
    });
  }

  function bindGlobal() {
    $("scanPath").addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); startScanFromInput(); }
    });
    $("pickDirBtn").onclick = async () => {
      try {
        const data = await api("/pick_directory", { method: "POST", body: "{}" });
        if (data.success) {
          $("scanPath").value = data.path;
          await startScanFromInput();
        }
      } catch (error) { alert(error.message); }
    };
    $("presetLoad").onclick = () => loadPreset($("presetSelect").value);
    $("presetSave").onclick = () => savePreset().catch((error) => alert(error.message));
    $("presetDefault").onclick = () => setDefaultPreset($("presetSelect").value).catch((error) => alert(error.message));
    document.querySelectorAll(".nav button").forEach((button) => {
      button.onclick = () => loadPage(button.dataset.page);
    });
    $("jobStop").onclick = async () => {
      if (!S.job) return;
      try { await api(`/api/manga/jobs/${S.job.job_id}/stop`, { method: "POST", body: "{}" }); } catch (error) { alert(error.message); }
    };
    $("jobClose").onclick = () => {
      if ($("jobClose").disabled) return;
      $("jobPanel").classList.remove("open");
    };
    $("candidateBtn").onclick = () => openCandidateDrawer(true);
    $("candidateClose").onclick = () => openCandidateDrawer(false);
    $("candidateBackdrop").onclick = () => openCandidateDrawer(false);
    $("candidateClear").onclick = async () => {
      if (!confirm("清空全部候选？")) return;
      await candidateAction("clear");
    };
    function processCandidates(items){
      openCandidateDrawer(false);
      loadPage("image",{mode:"candidates",basket:S.basket.basket_id,selected:items.map(i=>[i.workspace_id,i.dataset_id,i.image_id])});
    }
    $("candidateProcess").onclick=()=>{
      const selected=[...document.querySelectorAll("[data-batch-candidate]:checked")].map(c=>S.basket.items[Number(c.dataset.batchCandidate)]);
      processCandidates(selected.length? selected:S.basket.items);
    };
    $("candidateList").addEventListener("click",e=>{
      const layer = e.target.closest("[data-layer-candidate]");
      if (layer) {
        const item = S.basket.items[Number(layer.dataset.layerCandidate)];
        openCandidateDrawer(false);
        loadPage("layers", [item.workspace_id,item.dataset_id,item.image_id]);
        return;
      }
      const b=e.target.closest("[data-process-candidate]");
      if(b){
        const item=S.basket.items[Number(b.dataset.processCandidate)];
        openCandidateDrawer(false);
        loadPage("image",{single:{registered:"1",workspace:item.workspace_id,dataset:item.dataset_id,frame:item.image_id}});
      }
    });
    $("candidateExport").onclick = async () => {
      try {
        const data = await api("/api/manga/candidates/export", { method: "POST", body: JSON.stringify({ basket: S.basket.basket_id }) });
        alert(`已导出 ${data.manifest.count} 张到\n${data.manifest.directory}`);
      } catch (error) { alert(error.message); }
    };
    document.addEventListener("click", (event) => {
      const add = event.target.closest("[data-candidate-add]");
      if (add) {
        addCandidateFromButton(add).catch((error) => alert(error.message));
        return;
      }
      const remove = event.target.closest("[data-remove-candidate]");
      if (remove) {
        candidateAction("remove", { workspace_id: remove.dataset.workspace, dataset_id: remove.dataset.dataset, image_id: remove.dataset.image })
          .catch((error) => alert(error.message));
      }
    });
    setupImageErrors();
    setupLightbox();
  }

  function setupImageErrors() {
    document.addEventListener("error", (event) => {
      const img = event.target;
      if (!(img instanceof HTMLImageElement)) return;
      const sample = img.closest(".script-excerpt");
      if (sample) {
        sample.querySelector(".script-page").hidden = true;
        sample.querySelector(".script-missing").hidden = false;
        sample.querySelectorAll(".script-zoom").forEach(zoom => zoom.replaceWith("原图不可用"));
        return;
      }
      const path = img.dataset.path || img.getAttribute("src") || "";
      const message = `原图读取失败${path ? `：${path}` : ""}`;
      if (img.id === "queryImagePreview") {
        img.hidden = true;
        const empty = $("queryImageEmpty");
        if (empty) { empty.hidden = false; empty.textContent = message; }
        return;
      }
      const host = img.closest(".preview-btn");
      const box = document.createElement("div");
      box.className = "media-error";
      box.textContent = message;
      if (host) {
        host.removeAttribute("data-full");
        host.replaceChildren(box);
      } else {
        img.alt = message;
        img.classList.add("load-error");
      }
    }, true);
  }

  const PAGE_INIT = {
    vectorize: initVectorizePage,
    search: initSearch,
    script: initScript,
    frames: initFrames,
    storage: initStorage,
  };

  async function boot() {
    S.initialQuery = new URLSearchParams(location.search).get("q");
    bindGlobal();
    await loadBasket();
    await loadPresets();
    if (S.presets.default_preset) await loadPreset(S.presets.default_preset);
    updateDisk();
    const initial = location.hash.replace("#", "");
    await loadPage(["vectorize", "search", "script", "frames", "image", "layers", "storage"].includes(initial) ? initial : "frames");
  }

  boot().catch((error) => {
    console.error(error);
    $("pageContent").innerHTML = `<div class="panel">初始化失败：${esc(error.message)}</div>`;
  });
})();
