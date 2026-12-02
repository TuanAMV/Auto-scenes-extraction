export function layerCandidateButton(parent, run, index = null) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "加入分层候选";
  button.onclick = async () => {
    button.disabled = true;
    try {
      const basket = localStorage.getItem("manga_studio_basket") || "default";
      const res = await fetch("/api/manga/layers/candidates?basket=" + encodeURIComponent(basket), {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({run,index})
      });
      const data = await res.json();
      if (!res.ok) throw Error(data.error || "加入失败");
      button.textContent = "已加入分层候选";
    } catch (err) {
      button.disabled = false;
      button.textContent = "重试加入分层候选";
      button.title = err.message;
    }
  };
  parent.append(button);
}
