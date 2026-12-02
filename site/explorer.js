// The planted-scene explorer: tokens, then for two representations the
// paper's similarity matrix and a PCA path, linked by hover.
const SCENE = ["#2f81f7", "#d1242f", "#1a7f37", "#bf8700"];
let data, set = 0, cur = 0, hot = -1, right = "ret";

function stories() { return data.stories.filter((s) => s.set === data.sets[set]); }
function sceneOf(p, i) { let s = 0; p.boundaries.forEach((b, k) => { if (i >= b) s = k; }); return s; }

function color(v) {
  // cosine in [-1, 1] on a blue-white-red ramp (the paper's heatmaps: RdBu_r)
  const t = Math.max(-1, Math.min(1, v)), w = [247, 247, 247];
  const end = t < 0 ? [33, 102, 172] : [178, 24, 43];
  return `rgb(${w.map((x, k) => Math.round(x + (end[k] - x) * Math.abs(t))).join(",")})`;
}

function heat(c, p, r) {
  const g = c.getContext("2d"), n = p.tokens.length, s = c.width / n;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    g.fillStyle = color(r.similarity[i][j] / 100);
    g.fillRect(j * s, i * s, Math.ceil(s), Math.ceil(s));
  }
  g.strokeStyle = "#000"; g.lineWidth = 1;
  for (const b of p.boundaries.slice(1)) {
    g.beginPath(); g.moveTo(b * s, 0); g.lineTo(b * s, c.height); g.stroke();
    g.beginPath(); g.moveTo(0, b * s); g.lineTo(c.width, b * s); g.stroke();
  }
  if (hot >= 0) { g.strokeStyle = "#bf8700"; g.lineWidth = 2; g.strokeRect(0, hot * s, c.width, s); g.strokeRect(hot * s, 0, s, c.height); }
  c.onmousemove = (e) => { const b = c.getBoundingClientRect(); setHot(Math.floor((e.clientY - b.top) / (b.height / n))); };
}

function pca(c, p, name) {
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const all = data.stories.flatMap((q) => q.reps[name].pca);
  const xs = all.map((v) => v[0]), ys = all.map((v) => v[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const px = (v) => 16 + (v[0] - x0) / (x1 - x0) * (c.width - 32);
  const py = (v) => c.height - 16 - (v[1] - y0) / (y1 - y0) * (c.height - 32);
  const pts = p.reps[name].pca;
  g.strokeStyle = "#c9ced4"; g.lineWidth = 1;
  g.beginPath(); pts.forEach((v, k) => (k ? g.lineTo(px(v), py(v)) : g.moveTo(px(v), py(v)))); g.stroke();
  pts.forEach((v, i) => { g.fillStyle = SCENE[sceneOf(p, i)]; g.beginPath(); g.arc(px(v), py(v), i === hot ? 6 : 3, 0, 7); g.fill(); });
  c.onmousemove = (e) => {
    const b = c.getBoundingClientRect(), mx = (e.clientX - b.left) * c.width / b.width, my = (e.clientY - b.top) * c.height / b.height;
    let best = -1, d = 1e9;
    pts.forEach((v, i) => { const q = (px(v) - mx) ** 2 + (py(v) - my) ** 2; if (q < d) { d = q; best = i; } });
    if (d < 400) setHot(best);
  };
}

function panels(p) {
  const box = document.getElementById("panels");
  box.innerHTML = "";
  for (const name of ["raw", right]) {
    const rep = data.reps.find((r) => r.name === name), r = p.reps[name];
    const div = document.createElement("div");
    div.className = "panel";
    div.innerHTML = `<h3>${rep.label}</h3><p class="muted">Boundary contrast <strong>${r.contrast.toFixed(3)}</strong> for this story (mean over the set: ${rep.mean_contrast[p.set].toFixed(3)}).</p>`;
    const h = document.createElement("canvas"); h.width = h.height = 360;
    const q = document.createElement("canvas"); q.width = q.height = 360;
    div.append(h, Object.assign(document.createElement("p"), { className: "muted", textContent: "Cosine similarity between positions, centered on the story's median (red similar, blue opposite). Black lines: scene starts." }), q,
      Object.assign(document.createElement("p"), { className: "muted", textContent: "2-D PCA of the same centered, normalized rows (fitted on all twelve stories), joined in order, colored by scene." }));
    box.appendChild(div);
    heat(h, p, r); pca(q, p, name);
  }
}

function tokens(p) {
  const box = document.getElementById("tokens");
  box.innerHTML = "";
  p.tokens.forEach((t, i) => {
    const s = document.createElement("span");
    s.textContent = t;
    s.style.background = SCENE[sceneOf(p, i)] + "22";
    s.style.borderBottom = "2px solid " + SCENE[sceneOf(p, i)];
    if (i === hot) s.className = "hot";
    s.onmouseenter = () => setHot(i);
    box.appendChild(s);
  });
}

function setHot(i) { hot = i; draw(); }

function draw() {
  const p = stories()[cur];
  tokens(p); panels(p);
  const t = hot >= 0 ? ` Token ${hot + 1} "${p.tokens[hot]}", scene ${sceneOf(p, hot) + 1}.` : "";
  document.getElementById("stat").textContent = `${p.tokens.length} tokens${p.bos_dropped ? " (after the start-of-text token, which the metric drops)" : ""}; scenes start at tokens ${p.boundaries.map((b) => b + 1).join(", ")}.` + t;
}

function buttons(id, items, on, pick) {
  const bar = document.getElementById(id);
  bar.innerHTML = "";
  items.forEach((label, i) => {
    const b = document.createElement("button");
    b.textContent = label;
    if (i === on) b.classList.add("on");
    b.onclick = () => { pick(i); bar.querySelectorAll("button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); hot = -1; draw(); };
    bar.appendChild(b);
  });
}

function promptButtons() { buttons("prompts", stories().map((s) => s.id), cur, (i) => { cur = i; }); }

fetch("data/planted.json").then((r) => r.json()).then((d) => {
  data = d;
  data.sets = [...new Set(d.stories.map((s) => s.set))];
  buttons("sets", data.sets, 0, (i) => { set = i; cur = 0; promptButtons(); });
  promptButtons();
  const rets = d.reps.filter((r) => r.name !== "raw");
  if (rets.length > 1) buttons("reps", rets.map((r) => "Compare with: " + r.label), 0, (i) => { right = rets[i].name; });
  document.getElementById("prov").textContent = `${d.model} (revision ${String(d.revision).slice(0, 8)}), layer ${d.layer}: ${d.hook}; ${d.precision}. Measure: ${d.measure}.`;
  draw();
});
