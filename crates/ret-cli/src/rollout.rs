//! `ret rollout`: a trained checkpoint's predictor rolled out on stories'
//! macrostates, against what actually followed. The checkpoint's student
//! encoder gives each story's macrostates (the trajectory the explorer
//! shows); from each step the predictor runs 1 to `horizons` steps
//! without re-observing, scored per horizon by R^2 pooled over the
//! stories, beside no change (`z_t` as the prediction) and against the
//! EMA teacher's macrostates (what the predictor was trained to match).
//! Each story's one-step errors, scene starts against elsewhere, and its
//! rollouts from its first step and each scene start in the explorer's
//! PCA plane, for the images (scripts/rollout_images.py); with
//! `--summary` those details are left out and only the scores kept.
//! Each set of horizons also gives the first horizon at which the
//! rollout falls below no change and below 0 (0: never).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_model::Params;
use ret_model::boundary::{medians, unit_rows, unit_rows_about};
use ret_model::dimension::{self, DimensionSettings};
use ret_model::dynamics::{self, DivergenceSettings, GeometrySettings};
use ret_model::forward::encode;
use ret_model::rollout::{Horizons, rollout, row_errors, score, spread};
use ret_model::systems::{self, Stack, first_below};
use ret_trace::native;
use ret_trace::stream::Reader;
use ret_views::Basis;
use serde_json::{Value, json};

use crate::replicate::load;

/// Pythia's BOS token: its step is dropped, as the boundary metric drops it.
const BOS: u32 = 0;

pub struct Args<'a> {
    pub traces: &'a [PathBuf],
    pub model: &'a Path,
    pub teacher: Option<&'a Path>,
    pub heads: usize,
    pub horizons: usize,
    pub path_horizon: usize,
    pub basis: &'a Path,
    pub basis_key: &'a str,
    pub device: &'a str,
    pub out: Option<&'a Path>,
    /// Leave out each story's details (errors, paths, rollouts).
    pub summary: bool,
    /// The dynamics at this many states (0: not).
    pub geometry: usize,
    /// And the stories in their principal plane.
    pub plane: bool,
    /// Nearby rollouts and returns from this many states (0: not).
    pub divergence: usize,
    /// Their horizons, and the returns' lags.
    pub divergence_horizons: &'a [usize],
    /// The dimension of the macrostates and of the raw states.
    pub dimension: bool,
}

/// A checkpoint file's parameters, checked to be the `dir` it should be.
fn params(path: &Path, dir: &str, heads: usize, dev: &Device) -> Result<Params> {
    let m = native::read_model(path).with_context(|| path.display().to_string())?;
    if m.dir != dir {
        bail!("{}: a {:?} file, not a {dir:?} file", path.display(), m.dir);
    }
    Params::from_model(&m, heads, dev, DType::F32)
}

/// The teacher file beside a model file (`model-X` -> `teacher-X`).
pub fn teacher_of(model: &Path) -> Result<PathBuf> {
    let name = model
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("model-"))
        .with_context(|| format!("{}: not a model-*.safetensors", model.display()))?;
    Ok(model.with_file_name(format!("teacher-{name}")))
}

/// A 2-D basis from the explorer's pca.json.
pub fn read_basis(path: &Path, key: &str) -> Result<Basis> {
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| path.display().to_string())?,
    )?;
    let b = &v["bases"][key];
    let f = |x: &Value| -> Result<Vec<f64>> {
        x.as_array()
            .with_context(|| format!("{}: bases.{key} incomplete", path.display()))?
            .iter()
            .map(|y| y.as_f64().context("not a number"))
            .collect()
    };
    Ok(Basis {
        mean: f(&b["mean"])?,
        components: [f(&b["components"][0])?, f(&b["components"][1])?],
    })
}

fn horizons(h: &Horizons, teacher: &Horizons) -> Value {
    json!({"pairs": h.pairs, "r2": h.r2, "persistence_r2": h.persistence, "r2_teacher_targets": teacher.r2,
           "below_no_change": first_below(&h.r2, &h.persistence),
           "below_zero": first_below(&h.r2, &vec![0.0; h.r2.len()])})
}

fn rows(z: &Tensor) -> Result<Vec<Vec<f64>>> {
    Ok(z.to_dtype(DType::F64)?.to_device(&Device::Cpu)?.to_vec2()?)
}

fn round(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| (x * 1e6).round() / 1e6).collect()
}

/// A story as the rollout sees it.
struct Story {
    set: String,
    id: usize,
    source: Option<String>,
    starts: Vec<usize>,
    tokens: Option<Vec<u32>>,
    z: Tensor,
    teacher: Tensor,
    /// The raw hidden states (the BOS dropped), kept for --dimension.
    h: Option<Tensor>,
}

/// Mean of `e` at targets that start a scene and elsewhere, with counts.
fn split(stories: &[(&Story, Vec<f64>)]) -> Value {
    let (mut a, mut b) = ((0.0, 0usize), (0.0, 0usize));
    for (s, e) in stories {
        for (i, x) in e.iter().enumerate() {
            let k = if s.starts.contains(&(i + 1)) {
                &mut a
            } else {
                &mut b
            };
            k.0 += x;
            k.1 += 1;
        }
    }
    json!({"at_scene_starts": a.0 / a.1.max(1) as f64, "starts": a.1,
           "elsewhere": b.0 / b.1.max(1) as f64, "others": b.1})
}

pub fn run(a: Args) -> Result<()> {
    let dev = crate::capture::device(a.device)?;
    let teacher_path = match a.teacher {
        Some(t) => t.to_path_buf(),
        None => teacher_of(a.model)?,
    };
    let m = params(a.model, "model", a.heads, &dev)?;
    let enc = m.encoder();
    let tm = params(&teacher_path, "teacher", a.heads, &dev)?;
    let basis = read_basis(a.basis, a.basis_key)?;
    let mut stories = Vec::new();
    for tr in a.traces {
        let set = Reader::open(tr)?
            .meta()
            .get("dataset_set")
            .map(str::to_string)
            .unwrap_or_else(|| tr.display().to_string());
        let (hs, index) = load(tr, &dev, DType::F32)?;
        for (h, line) in hs.iter().zip(&index) {
            let bos = line.token_ids.as_ref().and_then(|t| t.first()) == Some(&BOS);
            let o = usize::from(bos);
            let cut = |z: Tensor| -> Result<Tensor> {
                let z = z.squeeze(0)?;
                Ok(z.narrow(0, o, z.dim(0)? - o)?)
            };
            let x = h.unsqueeze(0)?;
            stories.push(Story {
                set: set.clone(),
                id: line.id,
                source: line.source.clone(),
                starts: line.boundaries.clone().unwrap_or_else(|| vec![0]),
                tokens: line.token_ids.as_ref().map(|t| t[o..].to_vec()),
                z: cut(encode(&enc, &x)?)?,
                teacher: cut(encode(&tm, &x)?)?,
                h: if a.dimension {
                    Some(cut(x.clone())?)
                } else {
                    None
                },
            });
        }
    }
    if stories.is_empty() {
        bail!("no stories in {:?}", a.traces);
    }
    let zs: Vec<Tensor> = stories.iter().map(|s| s.z.clone()).collect();
    let ts: Vec<Tensor> = stories.iter().map(|s| s.teacher.clone()).collect();
    let scored = |idx: &[usize]| -> Result<Value> {
        let z: Vec<Tensor> = idx.iter().map(|&i| zs[i].clone()).collect();
        let t: Vec<Tensor> = idx.iter().map(|&i| ts[i].clone()).collect();
        Ok(horizons(
            &score(&m, &z, &z, a.horizons)?,
            &score(&m, &z, &t, a.horizons)?,
        ))
    };
    let all: Vec<usize> = (0..stories.len()).collect();
    let mut sets: Vec<String> = stories.iter().map(|s| s.set.clone()).collect();
    sets.dedup();
    let mut by_set = Vec::new();
    for set in &sets {
        let idx: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&i| &stories[i].set == set)
            .collect();
        by_set.push(json!({"set": set, "stories": idx.len(), "horizons": scored(&idx)?}));
    }
    // One-step errors, normalized so that their mean over every target
    // is 1 - R^2 at horizon 1.
    let targets: Vec<Tensor> = zs
        .iter()
        .map(|z| Ok(z.narrow(0, 1, z.dim(0)? - 1)?))
        .collect::<Result<_>>()?;
    let scale = spread(&targets)?;
    let (mut one, mut still, mut out_stories) = (vec![], vec![], vec![]);
    for (s, y) in stories.iter().zip(&targets) {
        let n = y.dim(0)?;
        let r = rollout(&m, &s.z, a.path_horizon.max(1))?;
        let e = row_errors(&r[0], y, scale)?;
        let p = row_errors(&s.z.narrow(0, 0, n)?, y, scale)?;
        let actual = rows(&s.z)?;
        let med = medians(&actual);
        let place = |r: &[Vec<f64>]| basis.project(&unit_rows_about(r, &med));
        let mut froms: Vec<usize> = std::iter::once(0).chain(s.starts.iter().copied()).collect();
        froms.sort();
        froms.dedup();
        let mut branches = Vec::new();
        for &f in froms.iter().filter(|&&f| f < actual.len()) {
            let mut pts = vec![actual[f].clone()];
            for rk in &r {
                if f < rk.dim(0)? {
                    pts.push(rows(&rk.narrow(0, f, 1)?)?.remove(0));
                }
            }
            let xy: Vec<[f64; 2]> = place(&pts)
                .into_iter()
                .map(|q| [round(&q)[0], round(&q)[1]])
                .collect();
            branches.push(json!({"from": f, "points": xy}));
        }
        let path: Vec<[f64; 2]> = basis
            .project(&unit_rows(&actual))
            .into_iter()
            .map(|q| [round(&q)[0], round(&q)[1]])
            .collect();
        let mut top: Vec<usize> = (0..e.len()).collect();
        top.sort_by(|&i, &j| e[j].total_cmp(&e[i]));
        let largest: Vec<Value> = top
            .iter()
            .take(3)
            .map(|&i| json!({"step": i + 1, "token_id": s.tokens.as_ref().map(|t| t[i + 1]), "error": round(&[e[i]])[0]}))
            .collect();
        out_stories.push(json!({
            "set": s.set, "id": s.id, "source": s.source, "steps": actual.len(),
            "token_ids": s.tokens, "scene_starts": s.starts, "largest_one_step_errors": largest,
            "one_step_error": round(&e), "persistence_error": round(&p),
            "path": path, "rollouts": branches,
        }));
        one.push((s, e));
        still.push((s, p));
    }
    let res = json!({
        "producer": format!("ret rollout {}", env!("CARGO_PKG_VERSION")),
        "model": a.model.display().to_string(),
        "teacher": teacher_path.display().to_string(),
        "traces": a.traces.iter().map(|t| t.display().to_string()).collect::<Vec<_>>(),
        "what": "the checkpoint's predictor applied k times from each step's macrostate (its student encoder's, the BOS dropped) without re-observing, against the macrostate k steps later; R^2 pooled over every story and dimension (1 perfect, 0 the mean); persistence_r2: no change, z_t as the prediction; r2_teacher_targets: against the EMA teacher's macrostates, which the predictor was trained to match",
        "error": "one-step squared error per target step divided by the mean squared distance of every target to their mean: its mean over all targets is 1 - R^2 at horizon 1; index i is the prediction of step i + 1",
        "plane": format!("{} basis {:?}; predicted steps centered on the story's actual medians, L2-normalized, as the explorer places the actual steps", a.basis.display(), a.basis_key),
        "horizons": scored(&all)?,
        "sets": by_set,
        "one_step_by_position": {"predictor": split(&one), "persistence": split(&still)},
        "stories": out_stories,
    });
    let mut res = res;
    if a.geometry > 0 {
        let z: Vec<Vec<f64>> = zs.iter().map(host).collect::<Result<_>>()?;
        res["geometry"] = dynamics_of(&m, &z, a.geometry, a.plane)?;
    }
    if a.divergence > 0 {
        let z: Vec<Vec<f64>> = zs.iter().map(host).collect::<Result<_>>()?;
        let s = DivergenceSettings::experiments(a.divergence, a.divergence_horizons);
        res["divergence"] = divergence_on(&m, &z, &s)?;
    }
    if a.dimension {
        let z: Vec<Vec<f64>> = zs.iter().map(host).collect::<Result<_>>()?;
        let h: Vec<Vec<f64>> = stories
            .iter()
            .filter_map(|s| s.h.as_ref())
            .map(host)
            .collect::<Result<_>>()?;
        let kz = zs[0].dim(1)?;
        let kh = stories[0].h.as_ref().map_or(Ok(0), |h| h.dim(1))?;
        res["dimension"] = json!({
            "what": "the stories' states (the BOS dropped), all tokens: the participation ratio, (sum of the covariance's eigenvalues)^2 over the sum of their squares; TwoNN with a tenth of the ratios discarded, each state's two nearest neighbors among the other stories' states at the same token position (a position fewer than 3 stories reach left out)",
            "macrostates": dimension_of(&z, kz)?,
            "raw": dimension_of(&h, kh)?,
        });
    }
    if a.summary
        && let Some(o) = res.as_object_mut()
    {
        o.remove("stories");
        o.insert("stories_left_out".into(), json!(stories.len()));
    }
    let text = serde_json::to_string_pretty(&res)? + "\n";
    match a.out {
        Some(p) => {
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(p, text)?
        }
        None => print!("{text}"),
    }
    Ok(())
}

fn host(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1()?)
}

/// The dynamics the predictor defines on the stories' macrostates `z`
/// (each a story's rows), in f64 on the CPU: ret_model::dynamics with
/// the experiments' Newton settings, distances to the stories' own
/// states; with `plane`, every state, its field and the fixed points in
/// the stories' first two principal components.
fn dynamics_of(m: &Params, z: &[Vec<f64>], states: usize, plane: bool) -> Result<Value> {
    let cpu = Device::Cpu;
    let (p, k, stacks) = on_cpu(m, z)?;
    let data: Vec<f64> = z.iter().flatten().copied().collect();
    let s = GeometrySettings::experiments(states);
    let g = dynamics::geometry_of(&p, &stacks, &data, &s, None, &cpu, DType::F64)?;
    let mut v = crate::systems::geometry_json(&g);
    v["settings"] = json!(format!("{s:?}"));
    v["distance_to"] = json!(
        "the stories' own macrostates (their radius: the root mean square distance from their mean)"
    );
    if plane {
        let all = Stack::new(1, data.len() / k, k, data.clone())?;
        let (mean, comps) = systems::pca(2, &all)?;
        let place = |rows: &[f64]| -> Result<Vec<[f64; 2]>> {
            let q = systems::project(
                &mean,
                &comps,
                &Stack::new(1, rows.len() / k, k, rows.to_vec())?,
            );
            Ok(q.data
                .chunks(2)
                .map(|c| [round(&[c[0]])[0], round(&[c[1]])[0]])
                .collect())
        };
        let mut stories = Vec::new();
        for r in z {
            let f = dynamics::apply(&p, r, k, &cpu, DType::F64)?;
            stories.push(json!({"states": place(r)?, "next": place(&f)?}));
        }
        let pts: Vec<f64> = g.points.iter().flat_map(|q| q.z.iter().copied()).collect();
        let fixed = if pts.is_empty() { vec![] } else { place(&pts)? };
        v["plane"] = json!({
            "what": "each story's states and the predictor's next state from each (z + v(z)), and the fixed points, projected on the first two principal components of every state here",
            "stories": stories,
            "fixed_points": fixed,
        });
    }
    Ok(v)
}

/// The predictor in f64 on the CPU, its K, and each story's macrostates
/// as a stack of one trajectory.
fn on_cpu(m: &Params, z: &[Vec<f64>]) -> Result<(Params, usize, Vec<Stack>)> {
    let cpu = Device::Cpu;
    let p = m.with(
        m.tensors
            .iter()
            .map(|t| Ok(t.to_device(&cpu)?.to_dtype(DType::F64)?))
            .collect::<Result<Vec<_>>>()?,
    );
    let k = m.get("predictor.net.4.bias")?.dim(0)?;
    let stacks: Vec<Stack> = z
        .iter()
        .map(|r| Stack::new(1, r.len() / k, k, r.clone()))
        .collect::<Result<_>>()?;
    Ok((p, k, stacks))
}

/// The dimension of the stories' states `xs` (`k` values a state):
/// the participation ratio over every state, TwoNN over the states at
/// each token position (ret_model::dimension).
fn dimension_of(xs: &[Vec<f64>], k: usize) -> Result<Value> {
    let all: Vec<f64> = xs.iter().flatten().copied().collect();
    let trajs: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
    let mu = dimension::mus_steps(&trajs, k);
    let d = DimensionSettings::experiments();
    Ok(json!({
        "k": k,
        "points": all.len() / k,
        "participation": dimension::participation(&all, k),
        "two_nn": dimension::two_nn_of(&mu, d.discard)?,
        "ratios": mu.len(),
        "discard": d.discard,
    }))
}

/// Nearby rollouts and returns of the predictor on the stories'
/// macrostates `z`, in f64 on the CPU (ret_model::dynamics::divergence_of):
/// the radius and the returns those of the stories' own states, the
/// rollouts from each story's first state as long as the story.
fn divergence_on(m: &Params, z: &[Vec<f64>], s: &DivergenceSettings) -> Result<Value> {
    let (p, _, stacks) = on_cpu(m, z)?;
    let data: Vec<f64> = z.iter().flatten().copied().collect();
    let d = dynamics::divergence_of(&p, &stacks, &data, s, None, &Device::Cpu, DType::F64)?;
    let mut v = crate::systems::divergence_json(&d);
    v["settings"] = json!(format!("{s:?}"));
    v["radius_of"] =
        json!("the stories' own macrostates (the root mean square distance from their mean)");
    Ok(v)
}
