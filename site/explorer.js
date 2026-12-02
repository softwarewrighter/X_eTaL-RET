// The planted-scene explorer: tokens, similarity heatmap, PCA path, linked by hover.
const SCENE = ["#2f81f7", "#d1242f", "#1a7f37", "#bf8700"];
let data, cur = 0, hot = -1;

function sceneOf(p, i) {
  let s = 0;
  p.boundaries.forEach((b, k) => { if (i >= b) s = k; });
  return s;
}

function color(v) {
  // similarity in [lo, 1] to a light-to-dark purple ramp
  const t = Math.max(0, Math.min(1, v));
  const a = [251, 250, 247], b = [63, 26, 120];
  return `rgb(${a.map((x, k) => Math.round(x + (b[k] - x) * t)).join(",")})`;
}

function drawHeat(p) {
  const c = document.getElementById("heat"), g = c.getContext("2d");
  const n = p.tokens.length, s = c.width / n;
  let lo = 1;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) lo = Math.min(lo, p.similarity[i][j]);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    g.fillStyle = color((p.similarity[i][j] - lo) / (1 - lo));
    g.fillRect(j * s, i * s, Math.ceil(s), Math.ceil(s));
  }
  g.strokeStyle = "#d1242f"; g.lineWidth = 1.5;
  for (const b of p.boundaries.slice(1)) {
    g.beginPath(); g.moveTo(b * s, 0); g.lineTo(b * s, c.height); g.stroke();
    g.beginPath(); g.moveTo(0, b * s); g.lineTo(c.width, b * s); g.stroke();
  }
  if (hot >= 0) { g.strokeStyle = "#000"; g.strokeRect(0, hot * s, c.width, s); g.strokeRect(hot * s, 0, s, c.height); }
  c.onmousemove = (e) => { const r = c.getBoundingClientRect(); setHot(Math.floor((e.clientY - r.top) / (r.height / n))); };
}

function drawPca(p) {
  const c = document.getElementById("pca"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const all = data.prompts.flatMap((q) => q.pca.filter((_, i) => !q.outliers.includes(i)));
  const xs = all.map((v) => v[0]), ys = all.map((v) => v[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const px = (v) => 20 + (v[0] - x0) / (x1 - x0) * (c.width - 40);
  const py = (v) => c.height - 20 - (v[1] - y0) / (y1 - y0) * (c.height - 40);
  g.strokeStyle = "#c9ced4"; g.lineWidth = 1;
  const shown = p.pca.map((v, i) => [v, i]).filter(([, i]) => !p.outliers.includes(i));
  g.beginPath(); shown.forEach(([v], k) => (k ? g.lineTo(px(v), py(v)) : g.moveTo(px(v), py(v)))); g.stroke();
  shown.forEach(([v, i]) => {
    g.fillStyle = SCENE[sceneOf(p, i)];
    g.beginPath(); g.arc(px(v), py(v), i === hot ? 6 : 3, 0, 7); g.fill();
  });
  c.onmousemove = (e) => {
    const r = c.getBoundingClientRect(), mx = (e.clientX - r.left) * c.width / r.width, my = (e.clientY - r.top) * c.height / r.height;
    let best = -1, d = 1e9;
    shown.forEach(([v, i]) => { const q = (px(v) - mx) ** 2 + (py(v) - my) ** 2; if (q < d) { d = q; best = i; } });
    if (d < 400) setHot(best);
  };
}

function drawTokens(p) {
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
  const p = data.prompts[cur];
  drawTokens(p); drawHeat(p); drawPca(p);
  const t = hot >= 0 ? ` Token ${hot + 1} "${p.tokens[hot]}", scene ${sceneOf(p, hot) + 1}.` : "";
  document.getElementById("stat").textContent = `${p.tokens.length} tokens, scenes start at tokens ${p.boundaries.map((b) => b + 1).join(", ")}. Within-scene minus between-scene similarity: ${p.within_minus_between}. Set aside as outliers (very large hidden states, ${data.outlier_rule}): ${p.outliers.map((i) => `token ${i + 1} "${p.tokens[i]}"`).join(", ")}.` + t;
}

fetch("data/planted.json").then((r) => r.json()).then((d) => {
  data = d;
  const bar = document.getElementById("prompts");
  d.prompts.forEach((p, i) => {
    const b = document.createElement("button");
    b.textContent = p.id;
    b.onclick = () => { cur = i; hot = -1; bar.querySelectorAll("button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); draw(); };
    if (i === 0) b.classList.add("on");
    bar.appendChild(b);
  });
  document.getElementById("prov").textContent = `${d.model} (revision ${String(d.revision).slice(0, 8)}), layer ${d.layer}: ${d.hook}; ${d.precision}. Measure: ${d.measure}.`;
  draw();
});
