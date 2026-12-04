//! `ret compare`: every pair of a trace's trajectories compared, for
//! responses to one question (data/prompts/two_responses.json). For each
//! pair: how many first tokens they share and how far apart their
//! states are there (none, for a causal model read teacher-forced);
//! after that, how alike their steps are (the boundary metric with the
//! two responses as its two scenes: within each against across) and how
//! close each step of one comes to the other; and, given phases, how
//! differently they share out the clusters and groups.

use std::path::Path;

use anyhow::{Context, Result};
use ret_phases::Phases;
use ret_trace::stream::Reader;
use ret_views::boundary::{contrast, similarity};
use ret_views::compare::{
    best_matches, cross_similarity, prefix_difference, shared_prefix, shares, total_variation,
};
use serde_json::{Value, json};

/// Pythia's BOS token: its step is dropped, as the boundary metric drops it.
const BOS: u32 = 0;

struct Seq {
    id: usize,
    source: Option<String>,
    tokens: Vec<u32>,
    starts: Vec<usize>,
    rows: Vec<Vec<f64>>,
    clusters: Vec<usize>,
    groups: Vec<usize>,
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    s / n.max(1) as f64
}

pub fn run(trace: &Path, phases: Option<&Path>, out: Option<&Path>) -> Result<()> {
    let p = phases
        .map(|f| -> Result<Phases> {
            let text = std::fs::read_to_string(f).with_context(|| f.display().to_string())?;
            Phases::from_json(&text).map_err(anyhow::Error::msg)
        })
        .transpose()?;
    let mut r = Reader::open(trace).with_context(|| trace.display().to_string())?;
    let index = r.index().to_vec();
    let mut seqs = Vec::new();
    for (i, line) in index.iter().enumerate() {
        let a = r.trajectory(i)?;
        let d = *a.shape.last().unwrap_or(&0);
        let ids = line.token_ids.clone().unwrap_or_default();
        let o = usize::from(ids.first() == Some(&BOS));
        let rows: Vec<Vec<f64>> = a.data.chunks(d).skip(o).map(<[f64]>::to_vec).collect();
        let (clusters, groups) = match &p {
            Some(p) if p.dim == d => {
                let v: Vec<f32> = rows.iter().flatten().map(|&x| x as f32).collect();
                let ph = p.assign(&v);
                (
                    ph.iter().map(|x| x.cluster).collect(),
                    ph.iter().map(|x| x.group).collect(),
                )
            }
            _ => (vec![], vec![]),
        };
        seqs.push(Seq {
            id: line.id,
            source: line.source.clone(),
            tokens: ids[o.min(ids.len())..].to_vec(),
            starts: line.boundaries.clone().unwrap_or_else(|| vec![0]),
            rows,
            clusters,
            groups,
        });
    }
    let mut pairs = Vec::new();
    for i in 0..seqs.len() {
        for j in i + 1..seqs.len() {
            let (a, b) = (&seqs[i], &seqs[j]);
            let n = shared_prefix(&a.tokens, &b.tokens);
            let (ra, rb) = (&a.rows[n..], &b.rows[n..]);
            let both: Vec<Vec<f64>> = ra.iter().chain(rb).cloned().collect();
            let c = contrast(&similarity(&both), &[0, ra.len()]);
            let cross = cross_similarity(ra, rb);
            let cross_t: Vec<Vec<f64>> = (0..rb.len())
                .map(|y| cross.iter().map(|row| row[y]).collect())
                .collect();
            let mut v = json!({
                "a": a.id, "b": b.id, "a_source": a.source, "b_source": b.source,
                "shared_tokens": n,
                "shared_max_difference": prefix_difference(&a.rows, &b.rows, n),
                "a_steps_after": ra.len(), "b_steps_after": rb.len(),
                "within": c.within, "across": c.cross, "contrast": c.contrast,
                "mean_best_match_a_in_b": mean(best_matches(&cross).into_iter().map(|m| m.1)),
                "mean_best_match_b_in_a": mean(best_matches(&cross_t).into_iter().map(|m| m.1)),
            });
            if let Some(p) = &p
                && !a.groups.is_empty()
            {
                let tv = |x: &[usize], y: &[usize], k: usize| {
                    total_variation(&shares(&x[n..], k), &shares(&y[n..], k))
                };
                v["group_share_distance"] = json!(tv(&a.groups, &b.groups, p.g()));
                v["cluster_share_distance"] = json!(tv(&a.clusters, &b.clusters, p.k()));
            }
            pairs.push(v);
        }
    }
    let seq_json: Vec<Value> = seqs
        .iter()
        .map(|s| {
            let mut v = json!({"id": s.id, "source": s.source, "steps": s.rows.len(), "boundaries": s.starts});
            if !s.groups.is_empty() {
                v["clusters"] = json!(s.clusters);
                v["groups"] = json!(s.groups);
            }
            v
        })
        .collect();
    let res = json!({
        "producer": format!("ret compare {}", env!("CARGO_PKG_VERSION")),
        "trace": trace.display().to_string(),
        "phases": phases.map(|f| f.display().to_string()),
        "what": "every pair of trajectories: the first tokens they share and the largest difference of their values there; after that, the boundary metric with the two as its two scenes (rows centered on the median of both, L2-normalized: within is the mean of each one's own mean similarity, across their mean similarity, contrast within minus across), each step's best cosine in the other, and with phases the total variation distance between their shares of groups and of clusters; the BOS dropped",
        "pairs": pairs,
        "sequences": seq_json,
    });
    let text = serde_json::to_string_pretty(&res)? + "\n";
    match out {
        Some(o) => {
            if let Some(d) = o.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(o, text)?
        }
        None => print!("{text}"),
    }
    Ok(())
}
