import { el } from "./image_controls.js";

const ns = "http://www.w3.org/2000/svg";
const saved = new Map();
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
const editable =
  "input,select,textarea,button,a,summary,[contenteditable=true]";
let active;

function viewFor(key) {
  if (!saved.has(key)) {
    let old;
    try {
      old = JSON.parse(sessionStorage.getItem("manga.canvas." + key));
    } catch {}
    saved.set(key, {
      x: 0,
      y: 0,
      scale: 1,
      mode: "auto",
      selected: null,
      positions: {},
      ...old,
    });
  }
  return saved.get(key);
}

function button(parent, label, help, run, icon) {
  const b = el("button", label);
  b.type = "button";
  b.title = help;
  b.setAttribute("aria-label", help);
  b.onclick = run;
  if (icon) {
    b.className = "iw-icon-button";
    b.style.setProperty("--iw-icon", "url(/static/manga_studio/icons/" + icon + ".svg)");
  }
  parent.append(b);
  return b;
}

function cablePath(x, y, u, v, bounds) {
  const across = bounds.filter((rect) => rect.left > x && rect.right < u);
  const blocked = across.some(
    (rect) => rect.top < Math.max(y, v) + 4 && rect.bottom > Math.min(y, v) - 4,
  );
  if (blocked) {
    // Keep a bypass visible all the way from its output to its input.
    const above = Math.min(...across.map((r) => r.top)) - 18;
    const below = Math.max(...across.map((r) => r.bottom)) + 18;
    const rail =
      Math.abs(above - y) + Math.abs(above - v) <
      Math.abs(below - y) + Math.abs(below - v)
        ? above
        : below;
    const left = Math.min(48, Math.min(...across.map((r) => r.left)) - x);
    const right = Math.min(48, u - Math.max(...across.map((r) => r.right)));
    return `M ${x} ${y} C ${x + left * 0.6} ${y}, ${x + left * 0.4} ${rail}, ${x + left} ${rail} H ${u - right} C ${u - right * 0.4} ${rail}, ${u - right * 0.6} ${v}, ${u} ${v}`;
  }
  const bend = clamp(Math.abs(u - x) * 0.52, 38, 180);
  return `M ${x} ${y} C ${x + bend} ${y}, ${u - bend} ${v}, ${u} ${v}`;
}

class GraphCanvas {
  constructor(world) {
    this.world = world;
    this.tools = el("div");
    this.tools.id = "iwGraphTools";
    const bar = el("div", null, "iw-camera-bar");
    this.bar = bar;
    this.viewport = el("div", null, "iw-viewport");
    this.viewport.id = "iwViewport";
    this.viewport.tabIndex = 0;
    this.viewport.setAttribute("role", "region");
    this.viewport.setAttribute("aria-label", "节点画布");
    world.before(this.tools, bar, this.viewport);
    this.viewport.append(world);
    const zoom = el("div", null, "iw-zoom");
    bar.append(zoom);
    button(zoom, "−", "缩小画布", () => this.zoomCenter(1 / 1.25), "minus");
    this.percent = button(zoom, "100%", "恢复 100% 缩放", () =>
      this.zoomCenter(1 / this.state.scale),
    );
    button(zoom, "＋", "放大画布", () => this.zoomCenter(1.25), "plus");
    button(bar, "查看全图", "查看全图（Home）", () => this.fit(), "scan");
    this.locator = el("select");
    this.locator.setAttribute("aria-label", "聚焦节点");
    bar.append(this.locator);
    this.locator.onchange = () =>
      this.focusCard(
        this.cards.find((c) => c.dataset.viewId === this.locator.value),
      );
    button(bar, "自动排列", "自动排列节点并查看全图", () => {
      this.state.positions = {};
      this.state.mode = "fit";
      this.layout();
      this.remember();
    }, "panels-top-left");
    this.full = button(bar, "全屏", "切换画布全屏", async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await world.closest("#imageGraph").requestFullscreen();
      } catch {
        this.viewport.focus({ preventScroll: true });
      }
    }, "maximize");
    this.cards = [];
    this.edges = [];
    this.points = new Map();
    this.controller = new AbortController();
    const listen = (target, event, handler, opts = {}) =>
      target.addEventListener(event, handler, {
        ...opts,
        signal: this.controller.signal,
      });
    const pane = this.viewport;
    listen(pane, "wheel", (e) => this.wheel(e), { passive: false });
    listen(pane, "pointerdown", (e) => this.down(e), { capture: true });
    listen(pane, "pointermove", (e) => this.move(e), { capture: true });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
      listen(pane, event, (e) => this.up(e), { capture: true });
    listen(pane, "dblclick", (e) => {
      const title = e.target.closest(".iw-node > h3");
      if (title) {
        e.preventDefault();
        this.focusCard(title.parentElement);
      }
    });
    listen(pane, "focusin", (e) => {
      const card = e.target.closest(".iw-node");
      if (!card || !e.target.matches(":focus-visible")) return;
      this.select(card);
      const p = pane.getBoundingClientRect(),
        r = e.target.getBoundingClientRect();
      // Bring a tabbed-to field into view while keeping keyboard focus on it.
      const dx =
        r.left < p.left
          ? p.left + 10 - r.left
          : Math.min(0, p.right - 10 - r.right);
      const dy =
        r.top < p.top
          ? p.top + 10 - r.top
          : Math.min(0, p.bottom - 10 - r.bottom);
      if (dx || dy) {
        this.state.x += dx;
        this.state.y += dy;
        this.state.mode = "manual";
        this.paint();
        this.remember();
      }
    });
    listen(document, "keydown", (e) => this.key(e));
    listen(document, "keyup", (e) => {
      if (e.code === "Space") this.space(false);
    });
    listen(window, "blur", () => {
      this.space(false);
      this.endGesture();
    });
    listen(document, "fullscreenchange", () => {
      this.full.textContent = document.fullscreenElement ? "退出全屏" : "全屏";
      this.schedule();
    });
    listen(pane, "load", () => this.schedule(), { capture: true });
    listen(pane, "toggle", () => this.schedule(), { capture: true });
    listen(pane, "iw-dispose", () => this.dispose());
    this.observer = new ResizeObserver(() => this.schedule());
  }

  remember() {
    if (!this.state) return;
    clearTimeout(this.timer);
    const key = this.keyName,
      state = this.state;
    this.timer = setTimeout(() => this.store(key, state), 180);
  }
  store(key, state) {
    if (state)
      try {
        sessionStorage.setItem("manga.canvas." + key, JSON.stringify(state));
      } catch {}
  }
  clear() {
    this.endGesture();
    this.observer.disconnect();
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.bar.inert = true;
    this.tools.replaceChildren();
    this.world.replaceChildren();
    this.cards = [];
    this.edges = [];
  }
  dispose() {
    this.store(this.keyName, this.state);
    clearTimeout(this.timer);
    this.clear();
    this.controller.abort();
    if (active === this) active = null;
  }
  show(key, edges) {
    if (this.keyName !== key) this.store(this.keyName, this.state);
    this.bar.inert = false;
    this.keyName = key;
    this.state = viewFor(key);
    this.cards = [...this.world.querySelectorAll(":scope > .iw-node")];
    this.cards.forEach((c, i) => {
      c.dataset.viewId = c.dataset.card || "step" + i;
      const h = c.querySelector("h3");
      h.tabIndex = 0;
      h.title = "拖动移动节点，双击或按 Enter 聚焦";
      const body = el("div", null, "iw-node-body");
      const footer = c.querySelector(":scope > footer");
      footer?.remove();
      while (h.nextSibling) body.append(h.nextSibling);
      c.append(body);
      if (footer) c.append(footer);
      this.observer.observe(c);
    });
    this.edges = edges ?? this.cards.slice(1).map((c, i) => [this.cards[i], c]);
    this.svg = document.createElementNS(ns, "svg");
    this.svg.classList.add("iw-wires");
    this.svg.setAttribute("aria-hidden", "true");
    this.world.prepend(this.svg);
    this.locator.replaceChildren(
      new Option("聚焦节点…", ""),
      ...this.cards.map(
        (c) => new Option(c.querySelector("h3").textContent, c.dataset.viewId),
      ),
    );
    if (!this.cards.some((c) => c.dataset.viewId === this.state.selected)) {
      this.state.selected = null;
      if (this.state.mode === "focus") this.state.mode = "fit";
    }
    this.select(
      this.cards.find((c) => c.dataset.viewId === this.state.selected),
    );
    this.layout();
    this.observer.observe(this.viewport);
  }
  schedule() {
    if (this.frame || !this.cards.length) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      if (this.world.isConnected && this.cards.length) this.layout();
    });
  }
  layout() {
    // A draft may contain a cycle while the user is rewiring it. It can still be displayed.
    const levels = new Map(),
      parents = new Map(this.cards.map((c) => [c, []]));
    for (const [from, to] of this.edges)
      parents.get(to.closest(".iw-node"))?.push(from.closest(".iw-node"));
    const visiting = new Set();
    function level(c) {
      if (levels.has(c)) return levels.get(c);
      if (visiting.has(c)) return 0;
      visiting.add(c);
      // Leave the input column available even before a processing node is connected.
      const firstColumn =
        c.dataset.card && c.dataset.card !== "external" ? 1 : 0;
      const n = Math.max(
        firstColumn,
        ...parents.get(c).map((p) => 1 + level(p)),
      );
      levels.set(c, n);
      visiting.delete(c);
      return n;
    }
    const columns = new Map(),
      columnWidths = new Map(),
      rowHeights = [];
    const slots = [];
    for (const card of this.cards) {
      const column =
        card.dataset.card === "output"
          ? Math.max(0, ...columns.keys()) + 1
          : level(card);
      const row = columns.get(column) || 0;
      columns.set(column, row + 1);
      columnWidths.set(
        column,
        Math.max(columnWidths.get(column) || 0, card.offsetWidth),
      );
      rowHeights[row] = Math.max(rowHeights[row] || 0, card.offsetHeight);
      slots.push({ card, column, row });
    }
    // Track sizes set the spacing between nodes. Each card keeps its natural size.
    const left = new Map();
    let x = 0;
    for (const col of [...columnWidths.keys()].sort((a, b) => a - b)) {
      left.set(col, x);
      x += columnWidths.get(col) + 40;
    }
    const top = [0];
    for (const height of rowHeights) top.push(top.at(-1) + height + 40);
    for (const { card, column, row } of slots) {
      const position = this.state.positions[card.dataset.viewId];
      card.style.left = (position?.x ?? left.get(column)) + "px";
      card.style.top = (position?.y ?? top[row]) + "px";
    }
    if (this.state.mode === "fit") this.frameCards(this.cards, false);
    else if (this.state.mode === "auto") {
      this.frameCards(this.cards, false);
      if (this.state.scale < 0.78) this.frameCards([this.cards[0]], true, 1);
    }
    else if (this.state.mode === "focus")
      this.frameCards(
        this.cards.filter((c) => c.dataset.viewId === this.state.selected),
        true,
      );
    this.paint();
    this.drawEdges();
  }
  select(card) {
    const id = card?.dataset.viewId ?? null;
    if (this.state.mode === "focus" && this.state.selected !== id)
      this.state.mode = "manual";
    this.state.selected = id;
    this.cards.forEach((c) => c.classList.toggle("iw-selected", c === card));
  }
  frameCards(cards, one, maxFocus = 1.35) {
    if (!cards.length) return;
    const w = this.viewport.clientWidth,
      h = this.viewport.clientHeight;
    if (!w || !h) return;
    const left = Math.min(...cards.map((c) => c.offsetLeft)),
      top = Math.min(...cards.map((c) => c.offsetTop));
    const width =
      Math.max(...cards.map((c) => c.offsetLeft + c.offsetWidth)) - left;
    const height =
      Math.max(...cards.map((c) => c.offsetTop + c.offsetHeight)) - top;
    if (width <= 0 || height <= 0) return;
    const margin = Math.min(30, w * 0.06, h * 0.06);
    const fit = Math.min((w - 2 * margin) / width, (h - 2 * margin) / height);
    const s = one
      ? Math.min((w - 2 * margin) / width, clamp(fit, 0.85, maxFocus))
      : Math.min(1, fit);
    Object.assign(this.state, {
      scale: s,
      x: (w - width * s) / 2 - left * s,
      y: Math.max(margin, (h - height * s) / 2) - top * s,
    });
  }
  fit() {
    this.state.mode = "fit";
    this.locator.value = "";
    this.frameCards(this.cards, false);
    this.paint();
    this.remember();
    this.viewport.focus({ preventScroll: true });
  }
  focusCard(c) {
    if (!c) return;
    this.select(c);
    this.locator.value = "";
    this.state.mode = "focus";
    this.frameCards([c], true);
    this.paint();
    this.remember();
    this.viewport.focus({ preventScroll: true });
  }
  paint() {
    const { x, y, scale } = this.state;
    if (!Number.isFinite(scale) || scale <= 0) return;
    this.world.style.transform = `translate(${x}px,${y}px) scale(${scale})`;
    // Double the grid interval at low zoom so the dots never merge into a solid field.
    let grid = 24 * scale;
    while (grid < 11) grid *= 2;
    this.viewport.style.backgroundSize = grid + "px " + grid + "px";
    this.viewport.style.backgroundPosition = x + "px " + y + "px";
    this.percent.textContent = Math.round(scale * 100) + "%";
  }
  drawEdges() {
    const fragment = document.createDocumentFragment();
    const bounds = this.cards.map((card) => ({
      left: card.offsetLeft,
      right: card.offsetLeft + card.offsetWidth,
      top: card.offsetTop,
      bottom: card.offsetTop + card.offsetHeight,
    }));
    for (const [from, to] of this.edges) {
      const source = from.closest(".iw-node"),
        target = to.closest(".iw-node");
      const anchorY = (port, card) => {
        if (port === card) return card.offsetTop + 25;
        const r = port.getBoundingClientRect(),
          b = card.getBoundingClientRect();
        return (
          card.offsetTop + (r.top - b.top + r.height / 2) / this.state.scale
        );
      };
      const x = source.offsetLeft + source.offsetWidth,
        y = anchorY(from, source);
      const u = target.offsetLeft,
        v = anchorY(to, target);
      const line = document.createElementNS(ns, "path");
      line.setAttribute("d", cablePath(x, y, u, v, bounds));
      fragment.append(line);
      for (const [cx, cy] of [
        [x, y],
        [u, v],
      ]) {
        const dot = document.createElementNS(ns, "circle");
        dot.setAttribute("cx", cx);
        dot.setAttribute("cy", cy);
        dot.setAttribute("r", "4");
        fragment.append(dot);
      }
    }
    this.svg.replaceChildren(fragment);
  }
  local(e) {
    const r = this.viewport.getBoundingClientRect();
    return {
      x: e.clientX - r.left - this.viewport.clientLeft,
      y: e.clientY - r.top - this.viewport.clientTop,
    };
  }
  zoom(factor, at, to = at) {
    const s = this.state,
      k = clamp(s.scale * factor, Math.min(0.1, s.scale), 3),
      ratio = k / s.scale;
    Object.assign(s, {
      scale: k,
      x: to.x - (at.x - s.x) * ratio,
      y: to.y - (at.y - s.y) * ratio,
      mode: "manual",
    });
    this.paint();
    this.remember();
  }
  zoomCenter(factor) {
    this.zoom(factor, {
      x: this.viewport.clientWidth / 2,
      y: this.viewport.clientHeight / 2,
    });
  }
  wheel(e) {
    if (!this.cards.length) return;
    if (
      !e.ctrlKey &&
      e.target.closest("textarea,select[size],#graphResults")?.matches(":hover")
    ) {
      const scroll = e.target.closest("textarea,select[size],#graphResults");
      if (
        (e.deltaY > 0 &&
          scroll.scrollTop + scroll.clientHeight < scroll.scrollHeight - 1) ||
        (e.deltaY < 0 && scroll.scrollTop > 0)
      )
        return;
    }
    e.preventDefault();
    const unit =
      e.deltaMode === 1
        ? 16
        : e.deltaMode === 2
          ? this.viewport.clientHeight
          : 1;
    this.zoom(
      Math.exp(-clamp(e.deltaY * unit, -500, 500) * 0.0017),
      this.local(e),
    );
  }
  space(on) {
    this.spaceDown = on;
    this.viewport.classList.toggle("iw-pan-ready", on);
  }
  key(e) {
    if (
      !this.cards.length ||
      !this.viewport.isConnected ||
      e.target.closest?.(editable) ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey
    )
      return;
    if (
      !this.viewport.contains(document.activeElement) &&
      !this.viewport.matches(":hover")
    )
      return;
    switch (e.code) {
      case "Space":
        this.space(true);
        break;
      case "Home":
        this.fit();
        break;
      case "Enter":
      case "KeyF":
        this.focusCard(
          e.target.closest(".iw-node") ||
            this.cards.find((c) => c.dataset.viewId === this.state.selected),
        );
        break;
      case "Equal":
      case "NumpadAdd":
        this.zoomCenter(1.25);
        break;
      case "Minus":
      case "NumpadSubtract":
        this.zoomCenter(1 / 1.25);
        break;
      default:
        return;
    }
    e.preventDefault();
  }
  down(e) {
    if (!this.cards.length) return;
    const c = e.target.closest(".iw-node"),
      title = e.target.closest(".iw-node > h3");
    const pan = e.button === 1 || this.spaceDown || !c;
    if (e.button !== 0 && e.button !== 1) return;
    if (c && !pan) this.select(c);
    if (
      !pan &&
      !title &&
      !(e.pointerType === "touch" && !e.target.closest(editable + ",canvas"))
    )
      return;
    if (this.points.size && e.pointerType !== "touch") return;
    const at = this.local(e);
    this.points.set(e.pointerId, at);
    this.viewport.setPointerCapture(e.pointerId);
    if (this.points.size === 1) {
      this.gesture = {
        card: pan ? null : title ? c : null,
        start: at,
        previous: at,
        moved: false,
      };
      this.viewport.focus({ preventScroll: true });
    } else this.gesture = { pinch: true, moved: true };
    this.viewport.classList.add("iw-grabbing");
    e.preventDefault();
    e.stopPropagation();
  }
  move(e) {
    if (!this.points.has(e.pointerId)) return;
    const at = this.local(e),
      before = [...this.points.values()];
    this.points.set(e.pointerId, at);
    if (this.points.size === 2) {
      const after = [...this.points.values()];
      const mid = ([a, b]) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
      const span = ([a, b]) => Math.hypot(a.x - b.x, a.y - b.y);
      if (span(before) > 1)
        this.zoom(span(after) / span(before), mid(before), mid(after));
    } else if (this.points.size === 1) {
      const g = this.gesture;
      if (!g.moved && Math.hypot(at.x - g.start.x, at.y - g.start.y) < 3)
        return;
      const dx = at.x - g.previous.x,
        dy = at.y - g.previous.y;
      g.moved = true;
      g.previous = at;
      this.state.mode = "manual";
      if (g.card) {
        const c = g.card,
          pos = this.state.positions[c.dataset.viewId] ?? {
            x: c.offsetLeft,
            y: c.offsetTop,
          };
        pos.x += dx / this.state.scale;
        pos.y += dy / this.state.scale;
        this.state.positions[c.dataset.viewId] = pos;
        c.style.left = pos.x + "px";
        c.style.top = pos.y + "px";
        this.drawEdges();
      } else {
        this.state.x += dx;
        this.state.y += dy;
        this.paint();
      }
    }
    e.preventDefault();
    e.stopPropagation();
  }
  up(e) {
    if (!this.points.has(e.pointerId)) return;
    const g = this.gesture;
    this.points.delete(e.pointerId);
    if (this.viewport.hasPointerCapture(e.pointerId))
      this.viewport.releasePointerCapture(e.pointerId);
    if (this.points.size === 1) {
      const at = [...this.points.values()][0];
      this.gesture = { card: null, start: at, previous: at, moved: true };
    } else if (!this.points.size) {
      // Pointer capture targets the viewport, so detect title double-taps here too.
      if (e.type === "pointerup" && g?.card && !g.moved) {
        const now = performance.now();
        if (this.lastTap?.card === g.card && now - this.lastTap.time < 420) {
          this.focusCard(g.card);
          this.lastTap = null;
        } else this.lastTap = { card: g.card, time: now };
      } else this.lastTap = null;
      this.endGesture();
      this.remember();
    }
    e.stopPropagation();
  }
  endGesture() {
    const ids = [...this.points.keys()];
    this.points.clear();
    this.gesture = null;
    for (const id of ids)
      if (this.viewport.hasPointerCapture(id))
        this.viewport.releasePointerCapture(id);
    this.viewport.classList.remove("iw-grabbing");
  }
}

export function clearCanvas() {
  const world = document.getElementById("iwNodes");
  if (active?.world !== world) {
    active?.dispose();
    active = new GraphCanvas(world);
  }
  active.clear();
}
export function presentCanvas(key, edges) {
  active.show(key, edges);
}
export function focusCanvasNode(id) {
  active?.focusCard(active.cards.find((c) => c.dataset.card === id));
}

export function canvasPositions(key) {
  return structuredClone(viewFor(key).positions);
}

export function resetCanvasLayout(key, positions = {}) {
  const state = viewFor(key);
  Object.assign(state, { positions: structuredClone(positions), selected: null, mode: "auto" });
  active?.store(key, state);
}
