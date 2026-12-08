// Experiment charts: each recorded table, one column at a time.
const TITLES = {
  "gas-main": "Gas (6 particles): RET against the baselines",
  "gas-sensitivity": "Gas: RET with one setting changed",
  "chain-main": "Chain of oscillators (4 masses): RET against the baselines",
  "chain-sensitivity": "Chain: RET with one setting changed",
  "collisions-disks": "16 colliding disks: RET at K 4, 8, 16 (3 seeds) against the baselines",
  "collisions-gas": "The same gas without collisions (the control)",
  "mlp-encoder-gas-first": "Gas (6 particles), again: RET with the MLP encoder beside the depth-0 encoder and the baselines",
  "mlp-encoder-disks": "16 colliding disks: RET with the MLP encoder beside the depth-0 encoder and the baselines",
  "mlp-encoder-gas": "The same gas without collisions: RET with the MLP encoder (the control)",
  "attention-encoder-gas-first": "Gas (6 particles), again: RET with the paper's encoder (one attention layer) beside the depth-0 and MLP encoders and the baselines",
  "attention-encoder-disks": "16 colliding disks: RET with the paper's encoder beside the depth-0 and MLP encoders and the baselines",
  "attention-encoder-gas": "The same gas without collisions: RET with the paper's encoder (the control)",
  "probes-revisited-gas": "Gas (6 particles): the first experiment's probes, with the ridge fixed at 1e-6 and chosen on validation",
  "probes-revisited-chain": "Chain: the first experiment's probes, with the ridge fixed at 1e-6 and chosen on validation",
  "probes-gas-100-split1": "Gas (6 particles), 100 trajectories, split seed 1: probes with the ridge chosen on validation",
  "probes-chain-100-split1": "Chain, 100 trajectories, split seed 1: probes with the ridge chosen on validation",
  "probes-gas-100-split2": "Gas (6 particles), 100 trajectories, split seed 2",
  "probes-chain-100-split2": "Chain, 100 trajectories, split seed 2",
  "probes-disks-split2": "16 colliding disks, split seed 2",
  "probes-gas-split2": "The same gas without collisions, split seed 2 (the control)",
};
const RANGED = (c) => !/rank|variance/.test(c);

function bars(box, table, col) {
  box.querySelectorAll(".bar").forEach((b) => b.remove());
  const vals = table.rows.map((r) => r.values[col]);
  const ranged = RANGED(table.columns[col]);
  const max = ranged ? 1 : Math.max(...vals.map(Math.abs), 1e-9);
  for (const r of table.rows) {
    const v = r.values[col];
    const row = document.createElement("div");
    row.className = "bar";
    const name = document.createElement("span");
    name.textContent = r.name;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    const f = Math.max(-1, Math.min(1, v / max));
    if (ranged) {
      const z = document.createElement("div");
      z.className = "zero";
      track.appendChild(z);
      fill.style.left = f >= 0 ? "50%" : 50 + 50 * f + "%";
      fill.style.width = 50 * Math.abs(f) + "%";
    } else {
      fill.style.left = "0";
      fill.style.width = 100 * Math.abs(f) + "%";
    }
    fill.style.background = /^RET MLP/.test(r.name) ? "#d2a8ff" : /^RET/.test(r.name) ? "#6f42c1" : /raw|squared|pairwise/.test(r.name) ? "#9aa4ad" : "#2f81f7";
    track.appendChild(fill);
    const num = document.createElement("span");
    num.textContent = v + (Math.abs(v) > max ? " (clipped)" : "");
    row.append(name, track, num);
    box.appendChild(row);
  }
}

fetch("data/experiments.json").then((r) => r.json()).then((data) => {
  const root = document.getElementById("tables");
  for (const [key, table] of Object.entries(data)) {
    const h = document.createElement("h2");
    h.textContent = TITLES[key] || key;
    const src = document.createElement("p");
    src.className = "muted";
    src.textContent = "Source: " + table.source + ". Purple: RET (light purple: RET with the MLP encoder); blue: baselines; gray: references (raw or quadratic features).";
    const controls = document.createElement("div");
    controls.className = "controls";
    const box = document.createElement("div");
    box.className = "bars";
    table.columns.forEach((c, i) => {
      const b = document.createElement("button");
      b.textContent = c;
      b.onclick = () => {
        controls.querySelectorAll("button").forEach((x) => x.classList.remove("on"));
        b.classList.add("on");
        bars(box, table, i);
      };
      controls.appendChild(b);
      if (i === 0) b.classList.add("on");
    });
    root.append(h, src, controls, box);
    bars(box, table, 0);
  }
});
