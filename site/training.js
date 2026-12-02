// The Pythia run's record (data/training.json): line charts in SVG.
const W = 720, H = 220, PAD = { l: 56, r: 16, t: 16, b: 34 };

function chart(title, note, series, opts = {}) {
  const box = document.createElement("div");
  box.className = "chart";
  const h = document.createElement("h2");
  h.textContent = title;
  const p = document.createElement("p");
  p.className = "muted";
  p.textContent = note;
  const xs = series.flatMap((s) => s.points.map((q) => q[0]));
  const ys = series.flatMap((s) => s.points.map((q) => q[1]));
  const x0 = 0, x1 = Math.max(...xs);
  let y0 = opts.zero ? 0 : Math.min(...ys), y1 = Math.max(...ys);
  if (y1 === y0) y1 = y0 + 1;
  const X = (x) => PAD.l + ((x - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
  const Y = (y) => H - PAD.b - ((y - y0) / (y1 - y0)) * (H - PAD.t - PAD.b);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "plot");
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.appendChild(e);
    return e;
  };
  for (let i = 0; i <= 4; i++) {
    const y = y0 + ((y1 - y0) * i) / 4;
    el("line", { x1: PAD.l, x2: W - PAD.r, y1: Y(y), y2: Y(y), class: "grid" });
    el("text", { x: PAD.l - 6, y: Y(y) + 4, "text-anchor": "end", class: "tick" }, +y.toPrecision(3));
  }
  for (let i = 0; i <= 6; i++) {
    const x = Math.round(x0 + ((x1 - x0) * i) / 6);
    el("text", { x: X(x), y: H - PAD.b + 16, "text-anchor": "middle", class: "tick" }, x);
  }
  el("text", { x: (PAD.l + W - PAD.r) / 2, y: H - 4, "text-anchor": "middle", class: "tick" }, "step");
  for (const s of series) {
    el("polyline", { points: s.points.map((q) => `${X(q[0])},${Y(q[1])}`).join(" "), fill: "none", stroke: s.color, "stroke-width": s.width || 1.5 });
    if (s.dots) for (const q of s.points) el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 3, fill: s.color });
  }
  const legend = document.createElement("p");
  legend.className = "muted";
  legend.innerHTML = series.map((s) => `<span style="color:${s.color}">&#9632;</span> ${s.name}`).join(" &nbsp; ");
  box.append(h, p, svg, legend);
  document.getElementById("charts").appendChild(box);
}

fetch("data/training.json").then((r) => r.json()).then((d) => {
  document.getElementById("source").textContent = d.source;
  const ev = d.eval;
  chart("Loss", "Training loss on each step's new batch (every " + d.log_every + "th step shown) and the loss on 500 held-out chunks, every 200 steps.", [
    { name: "training batch", color: "#9aa4ad", width: 1, points: d.log.map((r) => [r.step, r.loss]) },
    { name: "held out", color: "#6f42c1", width: 2, dots: true, points: ev.map((e) => [e.step, e.heldout_loss]) },
  ], { zero: true });
  chart("Effective rank of the held-out macrostates", "Out of 128 dimensions. A collapse would drive it toward 1.", [
    { name: "effective rank", color: "#2f81f7", width: 2, dots: true, points: ev.map((e) => [e.step, e.effective_rank]) },
  ], { zero: true });
  chart("Variance per macrostate dimension (held out)", "The mean over dimensions, and the smallest. LayerNorm fixes each macrostate's own spread across dimensions, not each dimension's spread across tokens.", [
    { name: "mean", color: "#2f81f7", width: 2, dots: true, points: ev.map((e) => [e.step, e.mean_variance]) },
    { name: "smallest", color: "#d1242f", width: 2, dots: true, points: ev.map((e) => [e.step, e.min_variance]) },
  ], { zero: true });
  chart("Learning rate", "Warmup over 300 steps, then a cosine to 10% of the peak (3e-4).", [
    { name: "learning rate", color: "#1a7f37", points: d.log.map((r) => [r.step, r.lr]) },
  ], { zero: true });
  const s = d.summary;
  const t = document.createElement("table");
  t.innerHTML = "<tr><th>Measurement</th><th>Value</th></tr>" + s.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join("");
  const h = document.createElement("h2");
  h.textContent = "The run";
  document.getElementById("summary").append(h, t);
});
