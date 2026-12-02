// The replication page: tables built from data/replication.json.
function cell(x) { return x === null || x === undefined ? "" : (typeof x === "number" ? x.toFixed(3) : x); }

function table(head, rows) {
  const t = document.createElement("table");
  t.innerHTML = "<thead><tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr></thead>";
  const b = document.createElement("tbody");
  rows.forEach((r) => { const tr = document.createElement("tr"); tr.innerHTML = r.map((c) => `<td>${cell(c)}</td>`).join(""); b.appendChild(tr); });
  t.appendChild(b);
  return t;
}

function bar(v) {
  // a small inline bar for an R^2 or contrast in [0, 1]
  const w = Math.max(0, Math.min(1, v)) * 120;
  return `<span class="rbar" style="width:${w.toFixed(0)}px"></span> ${v.toFixed(3)}`;
}

fetch("data/replication.json").then((r) => r.json()).then((d) => {
  document.getElementById("paper-boundary").textContent = "The paper: " + d.paper.boundary;
  document.getElementById("paper-closure").textContent = "The paper: " + d.paper.closure + " " + d.paper.note;
  const bx = document.getElementById("boundary");
  const t = table(["Stories", "Representation", "Contrast (mean of 6)", "Per story", "Sharpness (drop)"],
    d.boundary.map((b) => [b.set, b.rep, "", b.stories.map((s) => `${s.id} ${s.contrast.toFixed(2)}`).join(", "), b.drop]));
  t.querySelectorAll("tbody tr").forEach((tr, i) => { tr.children[2].innerHTML = bar(d.boundary[i].contrast); });
  bx.appendChild(t);
  const cx = document.getElementById("closure");
  for (const set of d.closure) {
    const h = document.createElement("h3"); h.textContent = set.label; cx.appendChild(h);
    const rows = set.rows.map((r) => [r.label, "", r.paper ? r.paper.width : "", "", r.matched ? r.matched.test : "", r.collapse.effective_rank.toFixed(1)]);
    const tt = table(["Representation", "Paper's way (validation)", "Width", "Held-out (test)", "Matched, held-out", "Effective rank"], rows);
    tt.querySelectorAll("tbody tr").forEach((tr, i) => {
      const r = set.rows[i];
      if (r.paper) { tr.children[1].innerHTML = bar(r.paper.val); tr.children[3].innerHTML = bar(r.paper.test); }
    });
    cx.appendChild(tt);
    const p = document.createElement("p"); p.className = "muted";
    p.textContent = "Sources: " + set.rows.map((r) => r.source).join(", ") + ".";
    cx.appendChild(p);
  }
  document.getElementById("prov").textContent = `Protocol: ${d.protocol}. Every number comes from a recorded result file.`;
});
