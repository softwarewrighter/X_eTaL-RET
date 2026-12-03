//! `ret phases fit` and `ret phases assign`: phases of macrostates as the
//! RET paper's code finds them (crates/ret-phases), fitted on macrostate
//! traces and assigned to the steps of another.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use ret_phases::{
    Mean, MiniBatchKMeans, Phases, Rng, dwells, normalize, occupancy, transition_counts,
};
use ret_trace::stream::Reader;
use serde_json::json;

pub struct FitArgs<'a> {
    pub traces: &'a [PathBuf],
    pub out: &'a Path,
    pub k: usize,
    pub groups: usize,
    pub seed: u64,
    pub batch_docs: usize,
    pub mean_docs: usize,
}

fn rows(r: &mut Reader, i: usize) -> anyhow::Result<(Vec<f32>, usize)> {
    let a = r.trajectory(i)?;
    let d = *a.shape.last().unwrap_or(&0);
    Ok((a.data.iter().map(|&x| x as f32).collect(), d))
}

/// Fit phases on every trajectory of `traces`, in one seeded shuffle of
/// all their documents: the mean over the first `mean_docs`, then one
/// streaming pass of mini-batch k-means, `batch_docs` documents a batch
/// (the reference's dataloader batch), then the groups.
pub fn fit(a: FitArgs) -> anyhow::Result<()> {
    let mut readers = a
        .traces
        .iter()
        .map(|t| Reader::open(t).with_context(|| format!("opening {}", t.display())))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut docs: Vec<(usize, usize)> = Vec::new();
    for (t, r) in readers.iter().enumerate() {
        docs.extend((0..r.index().len()).map(|i| (t, i)));
    }
    if docs.is_empty() {
        bail!("no trajectories to fit");
    }
    let mut rng = Rng::new(a.seed);
    rng.shuffle(&mut docs);
    let (_, dim) = rows(&mut readers[docs[0].0], docs[0].1)?;
    let mut mean = Mean::new(dim);
    for &(t, i) in docs.iter().take(a.mean_docs) {
        let (v, d) = rows(&mut readers[t], i)?;
        if d != dim {
            bail!("{}: rows of {d}, not {dim}", a.traces[t].display());
        }
        mean.add(&v);
    }
    let mu = mean.finish().map_err(anyhow::Error::msg)?;
    let mut km = MiniBatchKMeans::new(a.k, dim, a.seed);
    let mut tokens = 0;
    for batch in docs.chunks(a.batch_docs) {
        let mut x = Vec::new();
        for &(t, i) in batch {
            x.extend(rows(&mut readers[t], i)?.0);
        }
        tokens += x.len() / dim;
        km.partial_fit(&normalize(&x, &mu))
            .map_err(anyhow::Error::msg)?;
    }
    let first = readers[0].meta();
    let mut meta = vec![
        ("producer".to_string(), format!("ret phases fit {}", env!("CARGO_PKG_VERSION"))),
        (
            "what".to_string(),
            "phases as the RET paper's code finds them: macrostates less the training mean, L2-normalized; mini-batch k-means (scikit-learn's partial_fit rules) assigned by cosine; average linkage of the normalized centers, Euclidean, cut into groups".to_string(),
        ),
        (
            "fitted_on".to_string(),
            a.traces.iter().map(|t| t.display().to_string()).collect::<Vec<_>>().join(", "),
        ),
        ("documents".to_string(), docs.len().to_string()),
        ("tokens".to_string(), tokens.to_string()),
        ("mean_documents".to_string(), mean.count().to_string() + " tokens of the first " + &a.mean_docs.min(docs.len()).to_string() + " documents"),
        ("order".to_string(), format!("all documents shuffled (SplitMix64, seed {})", a.seed)),
        ("clusters".to_string(), a.k.to_string()),
        ("groups".to_string(), a.groups.to_string()),
        ("batch".to_string(), format!("{} documents", a.batch_docs)),
        ("seed".to_string(), a.seed.to_string()),
        ("reassigned".to_string(), km.reassigned.to_string()),
    ];
    for key in ["model", "source_model", "source_revision", "source_layer"] {
        if let Some(v) = first.get(key) {
            meta.push((key.to_string(), v.to_string()));
        }
    }
    let p = Phases::from_fit(meta, mu, &km, a.groups);
    if let Some(dir) = a.out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(a.out, p.to_json() + "\n")
        .with_context(|| format!("writing {}", a.out.display()))?;
    let sizes: Vec<usize> = (0..p.g())
        .map(|g| p.groups.iter().filter(|&&x| x == g).count())
        .collect();
    println!(
        "{}: {} clusters in {} groups (sizes {sizes:?}) from {} documents, {tokens} tokens; {} reassignments",
        a.out.display(),
        p.k(),
        p.g(),
        docs.len(),
        km.reassigned
    );
    Ok(())
}

/// Each step's phase in every trajectory of `trace`, with occupancy,
/// transitions and dwell times of clusters and groups, and, where the
/// trace marks scene boundaries, how often the group changes at one.
pub fn assign(phases: &Path, trace: &Path, out: Option<&Path>) -> anyhow::Result<()> {
    let text =
        std::fs::read_to_string(phases).with_context(|| format!("reading {}", phases.display()))?;
    let p = Phases::from_json(&text).map_err(anyhow::Error::msg)?;
    let mut r = Reader::open(trace)?;
    let index = r.index().to_vec();
    let (mut clusters, mut groups, mut stories) = (Vec::new(), Vec::new(), Vec::new());
    // Steps that start a scene and steps that do not, and of each, how
    // many change cluster and group: [cluster, group].
    let (mut n_b, mut n_else) = (0usize, 0usize);
    let (mut at_b, mut else_c) = ([0usize; 2], [0usize; 2]);
    for (i, line) in index.iter().enumerate() {
        let (v, d) = rows(&mut r, i)?;
        if d != p.dim {
            bail!("{}: rows of {d}, the phases {}", trace.display(), p.dim);
        }
        let ph = p.assign(&v);
        let c: Vec<usize> = ph.iter().map(|x| x.cluster).collect();
        let g: Vec<usize> = ph.iter().map(|x| x.group).collect();
        if let Some(b) = &line.boundaries {
            let off = usize::from(line.token_ids.as_ref().and_then(|t| t.first()) == Some(&0));
            let starts: Vec<usize> = b.iter().map(|x| x + off).filter(|&s| s > off).collect();
            // A step after the first (and after a BOS) either starts a
            // scene or does not; count group changes into it.
            for t in off + 1..g.len() {
                let changed = [c[t] != c[t - 1], g[t] != g[t - 1]].map(usize::from);
                let (n, k) = if starts.contains(&t) {
                    (&mut n_b, &mut at_b)
                } else {
                    (&mut n_else, &mut else_c)
                };
                *n += 1;
                k[0] += changed[0];
                k[1] += changed[1];
            }
        }
        stories.push(json!({"id": line.id, "source": line.source, "clusters": c, "groups": g}));
        clusters.push(c);
        groups.push(g);
    }
    let mean_dwell = |s: &[Vec<usize>]| {
        let d = dwells(s);
        d.iter().map(|x| x.1).sum::<usize>() as f64 / d.len().max(1) as f64
    };
    let entropy = |o: &[f64]| {
        -o.iter()
            .filter(|&&x| x > 0.0)
            .map(|x| x * x.log2())
            .sum::<f64>()
    };
    let (oc, og) = (occupancy(&clusters, p.k()), occupancy(&groups, p.g()));
    let mut res = json!({
        "producer": format!("ret phases assign {}", env!("CARGO_PKG_VERSION")),
        "phases": phases.display().to_string(),
        "trace": trace.display().to_string(),
        "trajectories": index.len(),
        "tokens": clusters.iter().map(Vec::len).sum::<usize>(),
        "mean_dwell_clusters": mean_dwell(&clusters),
        "mean_dwell_groups": mean_dwell(&groups),
        "clusters_used": oc.iter().filter(|&&x| x > 0.0).count(),
        "groups_used": og.iter().filter(|&&x| x > 0.0).count(),
        "cluster_entropy_bits": entropy(&oc),
        "group_occupancy": og,
        "group_transitions": transition_counts(&groups, p.g()),
        "stories": stories,
    });
    if n_b > 0 {
        let rate = |k: usize, n: usize| k as f64 / n.max(1) as f64;
        res["cluster_change_at_boundaries"] = json!(rate(at_b[0], n_b));
        res["cluster_change_elsewhere"] = json!(rate(else_c[0], n_else));
        res["group_change_at_boundaries"] = json!(rate(at_b[1], n_b));
        res["group_change_elsewhere"] = json!(rate(else_c[1], n_else));
        res["boundaries"] = json!(n_b);
    }
    let text = serde_json::to_string_pretty(&res)? + "\n";
    match out {
        Some(o) => {
            if let Some(dir) = o.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(o, &text)?;
            println!(
                "{}: {} tokens; mean dwell {:.2} (clusters), {:.2} (groups)",
                o.display(),
                res["tokens"],
                res["mean_dwell_clusters"].as_f64().unwrap_or(0.0),
                res["mean_dwell_groups"].as_f64().unwrap_or(0.0)
            );
        }
        None => print!("{text}"),
    }
    Ok(())
}
