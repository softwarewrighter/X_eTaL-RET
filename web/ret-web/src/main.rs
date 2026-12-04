//! X_eTaL-RET's live explorer (docs/plan.md, Saga 3): the planted-scene
//! traces (site/data/traces, the browser form `ret trace to-browser`
//! writes) loaded in the browser, in three representations: Pythia's
//! raw hidden states and RET's macrostates at depth 1 and 0. Each is
//! viewed as the paper's similarity matrix, a path in a 2-D PCA (the
//! published basis, site/data/pca.json, projected here), a heatmap of
//! its values and its boundary contrast (views.rs, numbers from
//! crates/ret-views); Play moves the cursor through the story with every
//! view and the phase following it. Pick a set and a story, scrub its
//! tokens with the text shown and each scene colored, choose which
//! steps to take (the token, its scene, the story up to it, or all of
//! it), and run an X_eTaL expression on their RET macrostates with
//! X_eTaL's own engine (ret-play): the program is shown as it ran, `z`
//! bound to the selected steps exactly as stored. Each step's phase
//! (`ret phases`: a cluster of 64 and its group of 12, fitted on
//! TinyStories and NuminaMath macrostates, site/data/phases) is assigned
//! here by the same code as natively (ret-phases), and the story's
//! occupancy and transitions shown.
//! A trace of your own opens in the page (io.rs: the browser form, or
//! the text form read by X_eTaL's Trace library in the engine) and every
//! view replays it; the shown trajectory saves in text form and the set
//! as `.rtb`. Nothing is uploaded.
//! `?run` in the address runs the expression as soon as the traces load;
//! `?play` starts Play; `?compare` opens the responses to one question;
//! `?roundtrip` saves the first story in text form and opens it again.

mod io;
mod pair;
mod phase_view;
mod select;
mod views;

use std::collections::HashMap;
use std::rc::Rc;

use gloo_timers::callback::Timeout;
use phase_view::{Level, cluster_color, cluster_ink, group_color, group_ink, summarize};
use ret_pack::Pack;
use ret_phases::{Phase, Phases};
use ret_play::{NORM, Output, program, run};
use ret_views::Basis;
use ret_views::compare::{shares, total_variation};
use select::{Span, range, scene_of};
use views::{
    Canvas, Loaded, PAIR, PLANE, SCENE, bounds, draw_cross, draw_path, draw_similarity, draw_strip,
    draw_two_paths, draw_values, nearest,
};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{HtmlInputElement, HtmlTextAreaElement};
use yew::prelude::*;

/// The story sets: trace, label.
const SETS: [(&str, &str); 3] = [
    ("paper-stories", "The paper's stories"),
    ("planted-scenes", "This project's stories"),
    ("two-responses", "Responses to one question"),
];
/// The sets with rollout images (the first ROLLED; runs/rollout).
const ROLLED: usize = 2;
/// The set of responses to one question, compared pair by pair.
const COMPARED: usize = 2;
/// A trace of your own, opened in the page (io.rs): the set after SETS.
const USER: usize = SETS.len();
/// The representations: trace suffix, label, name in pca.json. A set's
/// trace in one is site/data/traces/<trace><suffix>.rtb.
const REPS: [(&str, &str, &str); 3] = [
    ("", "Raw hidden states (768)", "raw"),
    ("-pythia160m-l6", "RET macrostates, depth 1 (128)", "ret"),
    (
        "-pythia160m-l6-d0",
        "RET macrostates, depth 0 (128)",
        "ret_d0",
    ),
];
/// The representation the phases were fitted on.
const PHASED: usize = 1;

fn file(s: usize, r: usize) -> String {
    format!("{}{}", SETS[s].0, REPS[r].0)
}
/// The phases (`ret phases fit`), under site/data/phases/.
const PHASES: &str = "pythia160m-l6";

fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<App>::new().render();
}

/// Fetch a trace's browser form from the site and read it.
async fn fetch(name: &str) -> Result<Pack, String> {
    let w = web_sys::window().ok_or("no window")?;
    let url = format!("../data/traces/{name}.rtb");
    let js = |e: wasm_bindgen::JsValue| format!("{url}: {e:?}");
    let r: web_sys::Response = JsFuture::from(w.fetch_with_str(&url))
        .await
        .map_err(js)?
        .dyn_into()
        .map_err(js)?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()));
    }
    let buf = JsFuture::from(r.array_buffer().map_err(js)?)
        .await
        .map_err(js)?;
    Pack::decode(&js_sys::Uint8Array::new(&buf).to_vec()).map_err(|e| format!("{url}: {e}"))
}

/// Fetch a text file of the site's data.
async fn fetch_text(url: &str) -> Result<String, String> {
    let w = web_sys::window().ok_or("no window")?;
    let js = |e: wasm_bindgen::JsValue| format!("{url}: {e:?}");
    let r: web_sys::Response = JsFuture::from(w.fetch_with_str(url))
        .await
        .map_err(js)?
        .dyn_into()
        .map_err(js)?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()));
    }
    let text = JsFuture::from(r.text().map_err(js)?).await.map_err(js)?;
    Ok(text.as_string().unwrap_or_default())
}

/// Fetch the PCA bases (scripts/site_data.py), by representation.
async fn fetch_bases() -> Result<HashMap<String, Basis>, String> {
    let url = "../data/pca.json";
    let v: serde_json::Value =
        serde_json::from_str(&fetch_text(url).await?).map_err(|e| format!("{url}: {e}"))?;
    let f = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_f64())
            .collect()
    };
    let mut out = HashMap::new();
    for (name, b) in v["bases"].as_object().ok_or(format!("{url}: no bases"))? {
        out.insert(
            name.clone(),
            Basis {
                mean: f(&b["mean"]),
                components: [f(&b["components"][0]), f(&b["components"][1])],
            },
        );
    }
    Ok(out)
}

/// Fetch the published phases.
async fn fetch_phases() -> Result<Phases, String> {
    let w = web_sys::window().ok_or("no window")?;
    let url = format!("../data/phases/{PHASES}.json");
    let js = |e: wasm_bindgen::JsValue| format!("{url}: {e:?}");
    let r: web_sys::Response = JsFuture::from(w.fetch_with_str(&url))
        .await
        .map_err(js)?
        .dyn_into()
        .map_err(js)?;
    if !r.ok() {
        return Err(format!("{url}: HTTP {}", r.status()));
    }
    let text = JsFuture::from(r.text().map_err(js)?).await.map_err(js)?;
    Phases::from_json(&text.as_string().unwrap_or_default()).map_err(|e| format!("{url}: {e}"))
}

/// Whether the address's query has the bare key `k` (`?run`, `?play`).
fn query(k: &str) -> bool {
    web_sys::window()
        .and_then(|w| w.location().search().ok())
        .unwrap_or_default()
        .trim_start_matches('?')
        .split('&')
        .any(|x| x == k)
}

/// A trace opened (or not): shown as your own, from its first
/// trajectory's first step, or the reason it was refused.
fn opened(
    res: Result<io::Opened, String>,
    user: &UseStateHandle<Option<(Rc<Loaded>, String)>>,
    msg: &UseStateHandle<Option<Result<String, String>>>,
    set: &UseStateHandle<usize>,
    story: &UseStateHandle<usize>,
    cursor: &UseStateHandle<usize>,
    ran: &UseStateHandle<Ran>,
) {
    match res {
        Ok(o) => {
            let basis = io::basis(&o.pack);
            msg.set(Some(Ok(o.what.clone())));
            user.set(Some((Rc::new(Loaded::new(o.pack, Some(&basis))), o.what)));
            set.set(USER);
            story.set(0);
            cursor.set(0);
            ran.set(Ran::Not);
        }
        Err(e) => msg.set(Some(Err(e))),
    }
}

/// Read the files chosen in a file input, in the page.
async fn read_files(files: web_sys::FileList) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut out = Vec::new();
    for k in 0..files.length() {
        let Some(f) = files.get(k) else { continue };
        let buf = JsFuture::from(f.array_buffer())
            .await
            .map_err(|e| format!("{}: {e:?}", f.name()))?;
        out.push((f.name(), js_sys::Uint8Array::new(&buf).to_vec()));
    }
    Ok(out)
}

/// Save bytes as a file the browser downloads: made here, from memory,
/// sent nowhere.
fn download(name: &str, bytes: &[u8], mime: &str) -> Result<(), String> {
    let js = |e: wasm_bindgen::JsValue| format!("{name}: {e:?}");
    let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type(mime);
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts).map_err(js)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(js)?;
    let doc = web_sys::window()
        .and_then(|w| w.document())
        .ok_or("no document")?;
    let a: web_sys::HtmlAnchorElement = doc.create_element("a").map_err(js)?.unchecked_into();
    a.set_href(&url);
    a.set_download(name);
    a.click();
    web_sys::Url::revoke_object_url(&url).map_err(js)
}

#[derive(Clone, PartialEq)]
enum Ran {
    Not,
    Running,
    /// The program as it ran, and what it printed.
    Done(String, Output),
}

#[function_component(App)]
fn app() -> Html {
    let packs = use_state(|| vec![None::<Result<Rc<Loaded>, String>>; SETS.len() * REPS.len()]);
    let pca_err = use_state(|| None::<String>);
    let rep = use_state(|| PHASED);
    // `?play` in the address starts Play on opening.
    let playing = use_state(|| query("play"));
    // `?compare` in the address opens the responses to one question.
    let set = use_state(|| if query("compare") { COMPARED } else { 0usize });
    let other = use_state(|| 1usize);
    let story = use_state(|| 0usize);
    let cursor = use_state(|| 0usize);
    let span = use_state(|| Span::Scene);
    let expr = use_state(|| NORM.to_string());
    let ran = use_state(|| Ran::Not);
    let phases = use_state(|| None::<Result<Phases, String>>);
    let level = use_state(|| Level::Cluster);
    let autorun = use_state(|| query("run"));
    // A trace of your own: what was opened, and the last open's or
    // save's message.
    let user = use_state(|| None::<(Rc<Loaded>, String)>);
    let io_msg = use_state(|| None::<Result<String, String>>);
    // `?roundtrip`: the first story saved in text form and opened again
    // as your own, once the traces are loaded (the smoke test's check of
    // the page's Trace library round trip).
    let roundtrip = use_state(|| query("roundtrip"));
    {
        let (packs, phases, pca_err) = (packs.clone(), phases.clone(), pca_err.clone());
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                let bases = fetch_bases().await;
                let mut all = Vec::new();
                for s in 0..SETS.len() {
                    for (r, (_, _, name)) in REPS.iter().enumerate() {
                        let basis = bases.as_ref().ok().and_then(|b| b.get(*name));
                        all.push(Some(
                            fetch(&file(s, r))
                                .await
                                .map(|p| Rc::new(Loaded::new(p, basis))),
                        ));
                    }
                }
                packs.set(all);
                pca_err.set(bases.err());
                phases.set(Some(fetch_phases().await));
            });
        });
    }
    // The trace shown: a set's, in a representation, or your own.
    let slot = |s: usize, r: usize| -> Option<Result<Rc<Loaded>, String>> {
        if s == USER {
            (*user).as_ref().map(|(l, _)| Ok(l.clone()))
        } else {
            packs[s * REPS.len() + r].clone()
        }
    };
    // Play: the cursor steps through the story until its end.
    let limit = slot(*set, *rep).and_then(|r| r.ok()).map_or(0, |l| {
        l.pack.entries[(*story).min(l.pack.entries.len() - 1)].length
    });
    {
        let (cursor, playing) = (cursor.clone(), playing.clone());
        use_effect_with((*playing, *cursor, limit), move |&(on, c, lim)| {
            let t = on.then(|| {
                Timeout::new(180, move || {
                    if c + 1 < lim {
                        cursor.set(c + 1);
                    } else {
                        playing.set(false);
                    }
                })
            });
            move || drop(t)
        });
    }
    let header = html! {
        <header>
            <a class="brand" href="../index.html">{ "X_eTaL-RET" }</a>
            <nav>
                <a href="../docs/phases.html">{ "Phases" }</a>
                <a href="../docs/experiments.html">{ "Experiments" }</a>
                <a href="../docs/results.html">{ "Results" }</a>
                <a href="https://github.com/softwarewrighter/X_eTaL-RET">{ "Source" }</a>
            </nav>
        </header>
    };
    let loaded = |s: usize, r: usize| -> Option<Rc<Loaded>> { slot(s, r).and_then(|x| x.ok()) };
    let mine = *set == USER;
    // The phases apply to the representation they were fitted on, and to
    // a trace of your own of their width.
    let phased = |r: usize| if mine { true } else { r == PHASED };
    let rep_label = |r: usize| -> String {
        match &*user {
            Some((l, _)) if mine => format!("Your trace ({} values a step)", l.pack.dim),
            _ => REPS[r].1.to_string(),
        }
    };
    let set_label = if mine {
        "Your trace".to_string()
    } else {
        SETS[*set].1.to_string()
    };
    if *roundtrip && let Some(Ok(l)) = &packs[PHASED] {
        roundtrip.set(false);
        let name = format!("{}.rtb", file(0, PHASED));
        let res = io::save_text(&l.pack, 0, "macrostates", &name).and_then(|(text, meta)| {
            io::open(&[
                ("macrostates.txt".to_string(), text.into_bytes()),
                ("meta.txt".to_string(), meta.into_bytes()),
            ])
        });
        opened(res, &user, &io_msg, &set, &story, &cursor, &ran);
    }
    let cur = match &slot(*set, *rep) {
        None => {
            return html! { <>{ header }<main><p class="hint">{ "Loading the traces..." }</p></main></> };
        }
        Some(Err(e)) => return html! { <>{ header }<main><p class="err">{ e }</p></main></> },
        Some(Ok(l)) => l.clone(),
    };
    let p = &cur.pack;
    let i = (*story).min(p.entries.len() - 1);
    let e = &p.entries[i];
    let t = (*cursor).min(e.length - 1);
    let (from, to) = range(p, i, t, *span);
    let starts = p.scene_starts(i);
    // Each step's phase, assigned here as `ret phases assign` does.
    let ph: Option<Vec<Phase>> = match &*phases {
        Some(Ok(f)) if phased(*rep) && f.dim == p.dim => Some(f.assign(&p.values[i])),
        _ => None,
    };
    let state = |x: &Phase| match *level {
        Level::Group => x.group,
        _ => x.cluster,
    };
    let tokens = e.tokens.clone().unwrap_or_else(|| {
        e.token_ids
            .iter()
            .flatten()
            .map(|x| format!("[{x}]"))
            .collect()
    });

    let pick_set = |k: usize| {
        let (set, story, cursor, ran) = (set.clone(), story.clone(), cursor.clone(), ran.clone());
        {
            Callback::from(move |_| {
                set.set(k);
                story.set(0);
                cursor.set(0);
                ran.set(Ran::Not);
            })
        }
    };
    let pick_story = |k: usize| {
        let (story, cursor, ran) = (story.clone(), cursor.clone(), ran.clone());
        {
            Callback::from(move |_| {
                story.set(k);
                cursor.set(0);
                ran.set(Ran::Not);
            })
        }
    };
    let move_to = |k: usize| {
        let cursor = cursor.clone();
        Callback::from(move |_| cursor.set(k))
    };
    // Pointing at a token moves the cursor, unless Play is moving it.
    let hover = |k: usize| {
        let (cursor, on) = (cursor.clone(), *playing);
        Callback::from(move |_: MouseEvent| {
            if !on {
                cursor.set(k)
            }
        })
    };
    let pick_rep = |r: usize| {
        let rep = rep.clone();
        Callback::from(move |_| rep.set(r))
    };
    let play = {
        let (playing, cursor, on) = (playing.clone(), cursor.clone(), *playing);
        let at_end = t + 1 >= e.length;
        Callback::from(move |_| {
            if !on && at_end {
                cursor.set(0);
            }
            playing.set(!on);
        })
    };
    let scrub = {
        let cursor = cursor.clone();
        Callback::from(move |ev: InputEvent| {
            let v: HtmlInputElement = ev.target_unchecked_into();
            cursor.set(v.value().parse().unwrap_or(0));
        })
    };
    let pick_span = |s: Span| {
        let span = span.clone();
        Callback::from(move |_| span.set(s))
    };
    let edit = {
        let expr = expr.clone();
        Callback::from(move |ev: InputEvent| {
            let a: HtmlTextAreaElement = ev.target_unchecked_into();
            expr.set(a.value());
        })
    };
    let what = format!(
        "{}, {}, steps {}..{} of {}",
        set_label,
        e.source
            .clone()
            .unwrap_or_else(|| format!("story {}", e.id)),
        from,
        to - 1,
        e.length
    );
    let source = program(&what, p.rows(i, from, to), p.dim, &expr);
    let go = {
        let ran = ran.clone();
        let source = source.clone();
        Callback::from(move |_| {
            ran.set(Ran::Running);
            let ran = ran.clone();
            let source = source.clone();
            // Let the page show "Running" before the program takes the thread.
            Timeout::new(20, move || {
                let o = run(&source);
                ran.set(Ran::Done(source, o));
            })
            .forget();
        })
    };
    if *autorun {
        // `?run`: run once, as soon as the traces are loaded.
        autorun.set(false);
        go.emit(MouseEvent::new("click").unwrap());
    }
    let reset = {
        let expr = expr.clone();
        Callback::from(move |_| expr.set(NORM.to_string()))
    };

    let sets: Html = SETS
        .iter()
        .map(|(_, label)| label.to_string())
        .chain((*user).as_ref().map(|_| "Your trace".to_string()))
        .enumerate()
        .map(|(k, label)| html! { <button class={classes!((k == *set).then_some("on"))} onclick={pick_set(k)}>{ label }</button> })
        .collect();
    let stories: Html = p
        .entries
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let name = s.source.clone().unwrap_or_else(|| format!("story {}", s.id));
            html! { <button class={classes!((k == i).then_some("on"))} onclick={pick_story(k)}>{ name }</button> }
        })
        .collect();
    let strip: Html = tokens
        .iter()
        .enumerate()
        .map(|(k, text)| {
            let color = if starts.first().is_some_and(|&s| k < s) { "#8c959f" } else { SCENE[scene_of(p, i, k) % SCENE.len()] };
            let mut c = classes!();
            if k == t {
                c.push("hot");
            }
            if (from..to).contains(&k) {
                c.push("sel");
            }
            let bg = match (&ph, *level) {
                (Some(ph), Level::Cluster) => format!("; background: {}", cluster_color(ph[k].cluster)),
                (Some(ph), Level::Group) => format!("; background: {}", group_color(ph[k].group)),
                _ => String::new(),
            };
            let style = format!("border-bottom: 3px solid {color}{bg}");
            let boundary = starts.contains(&k).then(|| html! { <span class="bound" title="a scene begins">{ "|" }</span> });
            html! { <>{ for boundary }<span class={c} style={style} onclick={move_to(k)} onmouseenter={hover(k)} title={format!("step {k}")}>{ text }</span></> }
        })
        .collect();
    let token_info = format!(
        "Step {t} of {}: {:?}{}{}{}",
        e.length,
        tokens.get(t).cloned().unwrap_or_default(),
        e.token_ids
            .as_ref()
            .map(|ids| format!(", token id {}", ids[t]))
            .unwrap_or_default(),
        if starts.first().is_some_and(|&s| t < s) {
            ", before the first scene (BOS)".to_string()
        } else {
            format!(", scene {}", scene_of(p, i, t) + 1)
        },
        ph.as_ref()
            .map(|ph| format!(
                "; cluster {} (group {}), cosine {:.3}, margin {:.3}",
                ph[t].cluster, ph[t].group, ph[t].cosine, ph[t].margin
            ))
            .unwrap_or_default()
    );
    let pick_level = |l: Level| {
        let level = level.clone();
        Callback::from(move |_| level.set(l))
    };
    let levels: Html = Level::ALL
        .iter()
        .map(|&l| html! { <button class={classes!((l == *level).then_some("on"))} onclick={pick_level(l)}>{ l.label() }</button> })
        .collect();
    let phase_section = match (&*phases, &ph) {
        (None, _) => html! { <p class="hint">{ "Loading the phases..." }</p> },
        (Some(Err(err)), _) => html! { <p class="err">{ err }</p> },
        (Some(Ok(f)), None) if mine => {
            html! { <p class="hint">{ format!("The phases are of {} values a step (RET macrostates of Pythia-160M's layer 6, depth 1); your trace has {}, so none are assigned.", f.dim, p.dim) }</p> }
        }
        (Some(Ok(_)), None) if *rep != PHASED => {
            html! { <p class="hint">{ format!("The phases were fitted on the {}; choose it above to see them.", REPS[PHASED].1) }</p> }
        }
        (Some(Ok(f)), None) => {
            html! { <p class="err">{ format!("The phases are of {} values a step, the trace {}.", f.dim, p.dim) }</p> }
        }
        (Some(Ok(f)), Some(ph)) => {
            let by_group = *level == Level::Group;
            let states: Vec<usize> = ph.iter().map(state).collect();
            let first = starts.first().copied().unwrap_or(0);
            let sm = summarize(&states, &starts, first);
            let name = if by_group { "Group" } else { "Cluster" };
            let swatch = |s: usize| {
                if by_group {
                    group_color(s).to_string()
                } else {
                    cluster_color(s)
                }
            };
            let n = states.len() as f64;
            let occ: Html = sm.used.iter().map(|&(s, c)| html! {
                <tr>
                    <th><span class="swatch" style={format!("background: {}", swatch(s))}></span>{ format!("{name} {s}") }</th>
                    <td class="num">{ c }</td>
                    <td><span class="bar" style={format!("width: {:.1}%", 100.0 * c as f64 / n)}></span>{ format!("{:.1}%", 100.0 * c as f64 / n) }</td>
                </tr>
            }).collect();
            let max = sm
                .transitions
                .iter()
                .flatten()
                .copied()
                .max()
                .unwrap_or(1)
                .max(1) as f64;
            let head: Html = sm
                .used
                .iter()
                .map(
                    |&(s, _)| html! { <th style={format!("background: {}", swatch(s))}>{ s }</th> },
                )
                .collect();
            let rows: Html = sm.used.iter().zip(&sm.transitions).map(|(&(s, _), r)| {
                let cells: Html = r.iter().map(|&c| {
                    let a = c as f64 / max;
                    html! { <td class="num" style={format!("background: rgba(47, 129, 247, {a:.2})")}>{ if c > 0 { c.to_string() } else { String::new() } }</td> }
                }).collect();
                html! { <tr><th style={format!("background: {}", swatch(s))}>{ s }</th>{ cells }</tr> }
            }).collect();
            let rate = |(k, n): (usize, usize)| {
                if n == 0 {
                    "-".to_string()
                } else {
                    format!("{k} of {n} ({:.0}%)", 100.0 * k as f64 / n as f64)
                }
            };
            html! {
                <>
                <p>{ format!(
                    "This story uses {} of the {} {}s. Where a scene starts, the {} changes at {}; at other steps, at {}.",
                    sm.used.len(),
                    if by_group { f.g() } else { f.k() },
                    name.to_lowercase(),
                    name.to_lowercase(),
                    rate(sm.at_starts),
                    rate(sm.elsewhere)
                ) }</p>
                <div class="phases">
                    <table class="occ"><tr><th>{ name }</th><th>{ "Steps" }</th><th>{ "Share" }</th></tr>{ occ }</table>
                    <table class="trans"><caption>{ "Transitions: from (rows) to (columns), counts" }</caption><tr><th></th>{ head }</tr>{ rows }</table>
                </div>
                </>
            }
        }
    };
    // The views: the raw states beside the chosen representation (as the
    // JavaScript explorer this one replaced showed them), each as its similarity matrix, its
    // PCA path and its contrast; then the chosen one's values.
    let off = p.offset(i);
    let hot = t.checked_sub(off);
    let reps_shown: Vec<usize> = if *rep == 0 || mine {
        vec![*rep]
    } else {
        vec![0, *rep]
    };
    let panels: Html = reps_shown
        .iter()
        .map(|&r| {
            let Some(l) = loaded(*set, r) else {
                return html! { <div class="panel"><p class="err">{ format!("{}: not loaded", rep_label(r)) }</p></div> };
            };
            let sim = Rc::new(l.similarity(i));
            let n = sim.len();
            let starts_rel = e.boundaries.clone().unwrap_or_default();
            let (size, draw) = draw_similarity(sim, starts_rel, hot);
            let pick_sim = {
                let cursor = cursor.clone();
                Callback::from(move |(_, fy): (f64, f64)| cursor.set(off + ((fy * n as f64) as usize).min(n.saturating_sub(1))))
            };
            let pts = Rc::new(l.points[i].clone());
            let plane = if pts.is_empty() {
                html! { <p class="err">{ format!("No PCA basis: {}", (*pca_err).clone().unwrap_or_default()) }</p> }
            } else {
                let b = bounds((if mine { USER..USER + 1 } else { 0..SETS.len() }).filter_map(|s| loaded(s, r)).collect::<Vec<_>>().iter().flat_map(|l| l.points.iter().flatten().copied().collect::<Vec<_>>()).collect::<Vec<_>>().iter());
                let colors: Vec<String> = (0..pts.len())
                    .map(|k| match (&ph, *level) {
                        (Some(ph), Level::Cluster) if phased(r) => cluster_ink(ph[k + off].cluster),
                        (Some(ph), Level::Group) if phased(r) => group_ink(ph[k + off].group).to_string(),
                        _ => SCENE[scene_of(p, i, k + off) % SCENE.len()].to_string(),
                    })
                    .collect();
                let pick_pt = {
                    let (cursor, pts) = (cursor.clone(), pts.clone());
                    Callback::from(move |f: (f64, f64)| {
                        if let Some(k) = nearest(b, &pts, f) {
                            cursor.set(k + off)
                        }
                    })
                };
                let by = if phased(r) && ph.is_some() && *level != Level::Off { "its phase" } else { "scene" };
                html! {
                    <>
                    <Canvas width={PLANE as u32} height={PLANE as u32} draw={draw_path(b, pts, Rc::new(colors), hot)} onpick={pick_pt} label={format!("{}: the story's path in a 2-D PCA", rep_label(r))}/>
                    <p class="muted">{ format!("2-D PCA of the same centered, normalized rows ({}), joined in order, colored by {by}.", if mine { "the basis fitted here, in your browser, on every trajectory of your trace" } else { "the basis fitted on all twelve stories, natively" }) }</p>
                    </>
                }
            };
            html! {
                <div class="panel">
                    <h3>{ rep_label(r) }</h3>
                    <p class="muted">{ "Boundary contrast " }<strong>{ format!("{:.3}", l.contrast[i]) }</strong>{ format!(" for this story (mean over the set: {:.3}).", l.mean_contrast()) }</p>
                    <Canvas width={size} height={size} draw={draw} onpick={pick_sim} class={classes!("square")} label={format!("{}: cosine similarity between positions", rep_label(r))}/>
                    <p class="muted">{ "Cosine similarity between positions, centered on the story's median (red similar, blue opposite). Black lines: scene starts. Orange: the cursor." }</p>
                    { plane }
                </div>
            }
        })
        .collect();
    let heat = {
        let values = Rc::new(p.values[i].clone());
        let (w, h, draw) = draw_values(values, p.dim, t);
        let steps = e.length;
        let pick = {
            let cursor = cursor.clone();
            Callback::from(move |(_, fy): (f64, f64)| {
                cursor.set(((fy * steps as f64) as usize).min(steps - 1))
            })
        };
        html! { <Canvas width={w} height={h} draw={draw} onpick={pick} class={classes!("wide")} label={format!("{}: every step's values", rep_label(*rep))}/> }
    };
    let compare_section = if (*set == COMPARED || mine) && p.entries.len() > 1 {
        let n = p.entries.len();
        let j = if (*other).min(n - 1) == i {
            (i + 1) % n
        } else {
            (*other).min(n - 1)
        };
        let f = p.entries[j].clone();
        let name = |x: &ret_pack::Entry| {
            x.source
                .clone()
                .unwrap_or_else(|| format!("response {}", x.id))
        };
        let toks = |x: usize| -> Vec<u32> {
            p.entries[x].token_ids.clone().unwrap_or_default()[p.offset(x)..].to_vec()
        };
        let rows_of = |x: usize| ret_views::rows(&p.values[x], p.dim, p.offset(x) == 1);
        let pr = pair::compare(&toks(i), &rows_of(i), &toks(j), &rows_of(j));
        let at = |starts: Vec<usize>| -> Vec<usize> {
            starts
                .into_iter()
                .filter_map(|b| b.checked_sub(pr.shared))
                .collect()
        };
        let hot_a = hot.and_then(|h| h.checked_sub(pr.shared));
        let (cw, chh, cdraw) = draw_cross(
            Rc::new(pr.cross.clone()),
            at(e.boundaries.clone().unwrap_or_default()),
            at(f.boundaries.clone().unwrap_or_default()),
            hot_a,
        );
        let pick_cross = {
            let (cursor, rows, base) = (cursor.clone(), pr.cross.len(), off + pr.shared);
            Callback::from(move |(_, fy): (f64, f64)| {
                cursor.set(base + ((fy * rows as f64) as usize).min(rows.saturating_sub(1)))
            })
        };
        let pick_other = |k: usize| {
            let other = other.clone();
            Callback::from(move |_| other.set(k))
        };
        let others: Html = p.entries.iter().enumerate().filter(|&(k, _)| k != i).map(|(k, x)| {
            html! { <button class={classes!((k == j).then_some("on"))} onclick={pick_other(k)}>{ name(x) }</button> }
        }).collect();
        let plane = {
            let pa = Rc::new(cur.points[i].clone());
            let pb = Rc::new(cur.points[j].clone());
            if pa.is_empty() {
                html! {}
            } else {
                let all: Vec<[f64; 2]> = pa.iter().chain(pb.iter()).copied().collect();
                let b = bounds(all.iter());
                html! { <Canvas width={PLANE as u32} height={PLANE as u32} draw={draw_two_paths(b, pa, pb, PAIR, hot)} label={"both responses' paths in the 2-D PCA".to_string()}/> }
            }
        };
        let strips = match &*phases {
            Some(Ok(fp)) if phased(*rep) && fp.dim == p.dim => {
                let (ga, gb) = (fp.assign(&p.values[i]), fp.assign(&p.values[j]));
                let ink = |x: &Phase| match *level {
                    Level::Cluster => cluster_ink(x.cluster),
                    _ => group_ink(x.group).to_string(),
                };
                let by = if *level == Level::Cluster {
                    "cluster"
                } else {
                    "group"
                };
                let (oa, ob) = (p.offset(i) + pr.shared, p.offset(j) + pr.shared);
                let lab = |v: &[Phase]| -> Vec<usize> {
                    v.iter()
                        .map(|x| {
                            if *level == Level::Cluster {
                                x.cluster
                            } else {
                                x.group
                            }
                        })
                        .collect()
                };
                let kk = if *level == Level::Cluster {
                    fp.k()
                } else {
                    fp.g()
                };
                let tv = total_variation(
                    &shares(&lab(&ga)[oa.min(ga.len())..], kk),
                    &shares(&lab(&gb)[ob.min(gb.len())..], kk),
                );
                let (wa, ha, da) = draw_strip(ga.iter().map(ink).collect(), Some(t));
                let (wb, hb, db) = draw_strip(gb.iter().map(ink).collect(), None);
                html! {
                    <>
                    <p class="muted">{ format!("Each token's {by}, {} above, {} below; the strips start together and part after token {}.", name(e), name(&f), pr.shared) }</p>
                    <Canvas width={wa} height={ha} draw={da} class={classes!("wide")} label={format!("{}: each step's {by}", name(e))}/>
                    <Canvas width={wb} height={hb} draw={db} class={classes!("wide")} label={format!("{}: each step's {by}", name(&f))}/>
                    <p>{ format!("After the shared tokens, the two share out the {by}s with a total variation distance of ") }<strong>{ format!("{tv:.3}") }</strong>{ " (0 the same shares, 1 none in common)." }</p>
                    </>
                }
            }
            _ if mine => html! {},
            _ => {
                html! { <p class="hint">{ format!("Phases: choose the {} above.", REPS[PHASED].1) }</p> }
            }
        };
        html! {
            <>
            <h2>{ if mine { "Two trajectories compared" } else { "Two responses compared" } }</h2>
            if mine {
            <p class="muted">{ "Your trace's trajectories compared two at a time, as ret compare compares them: the first tokens they share (when their token ids are known), then the boundary metric with the two as its two scenes." }</p>
            } else {
            <p class="muted">{ "These responses were written for this project, by hand, as examples; Pythia-160M reads each whole (teacher-forced) and did not write them. Their scenes are segments: the question, then the method, the working (with a backtrack in one), the answer. Each response's macrostates here are the same as natively (ret compare, runs/two-responses). " }<a href="../docs/experiments.html#4-pythia-160m-responses-to-one-question">{ "What the comparison found" }</a></p>
            }
            <div class="controls"><span class="muted">{ format!("{} against:", name(e)) }</span>{ others }</div>
            if pr.shared == 0 {
            <p>{ "They share no first tokens (or their token ids are not known), so the whole of both is compared." }</p>
            } else {
            <p>{ format!("They share the first {} tokens, and over those their states are {} (largest difference {}){}. They part after that.", pr.shared, if pr.difference == 0.0 { "identical" } else { "not identical" }, if pr.difference == 0.0 { "0".to_string() } else { format!("{:.1e}", pr.difference) }, if pr.difference == 0.0 { ": a causal model reading the same text" } else { "" }) }</p>
            }
            <p>{ format!("After the shared tokens ({} steps of {}, {} of {}), in {}: within the two, mean similarity {:.3}; across them, {:.3}; contrast ", pr.cross.len(), name(e), pr.cross.first().map_or(0, Vec::len), name(&f), if mine { "your trace".to_string() } else { format!("the {}", REPS[*rep].1) }, pr.within, pr.across) }<strong>{ format!("{:.3}", pr.contrast) }</strong>{ format!(". Each step's best cosine in the other: {:.3} ({} in {}), {:.3} ({} in {}).", pr.best[0], name(e), name(&f), pr.best[1], name(&f), name(e)) }</p>
            <div class="panels">
                <div class="panel">
                    <h3>{ "Cross-similarity after the shared tokens" }</h3>
                    <Canvas width={cw} height={chh} draw={cdraw} onpick={pick_cross} label={"cosine similarity between the two responses' steps".to_string()}/>
                    <p class="muted">{ format!("Rows: {}; columns: {}; both centered on the median of all their steps (red similar, blue opposite). Black lines: segment starts. Orange: the cursor.", name(e), name(&f)) }</p>
                </div>
                <div class="panel">
                    <h3>{ "Both paths" }</h3>
                    { plane }
                    <p class="muted">{ format!("The 2-D PCA of each response's centered, normalized rows: {} in purple (the cursor's point larger), {} in orange.", name(e), name(&f)) }</p>
                </div>
            </div>
            { strips }
            </>
        }
    } else {
        html! {}
    };
    let reps: Html = REPS
        .iter()
        .enumerate()
        .filter(|_| !mine)
        .map(|(r, (_, label, _))| html! { <button class={classes!((r == *rep).then_some("on"))} onclick={pick_rep(r)}>{ *label }</button> })
        .collect();
    let spans: Html = Span::ALL
        .iter()
        .map(|&s| html! { <button class={classes!((s == *span).then_some("on"))} onclick={pick_span(s)}>{ s.label() }</button> })
        .collect();
    let running = *ran == Ran::Running;
    let result = match &*ran {
        Ran::Not => {
            html! { <p class="hint">{ "Run evaluates the expression on z, here in your browser, with X_eTaL's own engine." }</p> }
        }
        Ran::Running => html! { <p class="hint">{ "Running..." }</p> },
        Ran::Done(src, o) => html! {
            <>
            <pre class="out">{ &o.out }<span class="err">{ &o.err }</span></pre>
            <details>
                <summary>{ format!("The program as it ran ({} lines, {} characters)", src.lines().count(), src.len()) }</summary>
                <pre class="src">{ src }</pre>
            </details>
            </>
        },
    };
    // Your own trace: open one; save the shown trajectory in text form
    // (the Trace library writes it) or the shown set in the browser form.
    let choose = {
        let (user, io_msg, set, story, cursor, ran) = (
            user.clone(),
            io_msg.clone(),
            set.clone(),
            story.clone(),
            cursor.clone(),
            ran.clone(),
        );
        Callback::from(move |ev: Event| {
            let input: HtmlInputElement = ev.target_unchecked_into();
            let Some(files) = input.files() else { return };
            let (user, io_msg, set, story, cursor, ran) = (
                user.clone(),
                io_msg.clone(),
                set.clone(),
                story.clone(),
                cursor.clone(),
                ran.clone(),
            );
            io_msg.set(Some(Ok("Reading...".into())));
            wasm_bindgen_futures::spawn_local(async move {
                let res = match read_files(files).await {
                    Ok(fs) => io::open(&fs),
                    Err(e) => Err(e),
                };
                opened(res, &user, &io_msg, &set, &story, &cursor, &ran);
            });
        })
    };
    let array_name = if mine {
        if p.layer == "macrostates" {
            "macrostates"
        } else {
            "hidden"
        }
    } else if *rep == 0 {
        "hidden"
    } else {
        "macrostates"
    };
    let from_file = match &*user {
        Some((_, what)) if mine => what.split(':').next().unwrap_or("your trace").to_string(),
        _ => format!("{}.rtb", file(*set, *rep)),
    };
    let save = |kind: u8| {
        let (l, io_msg, from) = (cur.clone(), io_msg.clone(), from_file.clone());
        let rtb = if mine {
            "your-trace.rtb".to_string()
        } else {
            from.clone()
        };
        Callback::from(move |_| {
            let p = &l.pack;
            let res = match kind {
                0 => io::save_array(p, i, array_name).and_then(|t| {
                    download(&format!("{array_name}.txt"), t.as_bytes(), "text/plain")
                }),
                1 => io::save_meta(p, i, &from)
                    .and_then(|t| download("meta.txt", t.as_bytes(), "text/plain")),
                _ => p
                    .encode()
                    .and_then(|b| download(&rtb, &b, "application/octet-stream")),
            };
            io_msg.set(Some(
                res.map(|_| "Saved; your browser has the file.".to_string()),
            ));
        })
    };
    let io_line = match &*io_msg {
        None => html! {},
        Some(Ok(m)) => html! { <p class="hint">{ m }</p> },
        Some(Err(e)) => html! { <p class="err">{ e }</p> },
    };
    // A raw trace names its model as `model`; a macrostate trace as
    // `source_model` (and the same for the other source fields).
    let meta = |k: &str| {
        let get = |k: &str| p.meta.iter().find(|(m, _)| m == k).map(|(_, v)| v.clone());
        get(k)
            .or_else(|| k.strip_prefix("source_").and_then(get))
            .unwrap_or_default()
    };
    html! {
        <>
        { header }
        <main>
            <h1>{ "Live explorer" }</h1>
            <p>{ "Twelve short stories of three abruptly changing scenes, and four responses to one question, written here, run through Pythia-160M: its layer-6 hidden states (768 values a token) and the RET macrostates (128) of the paper's encoder trained here, and of this project's depth-0 ablation, replayed below. Scrub or play the tokens: the phases, the similarity matrices, the paths and the values follow the cursor. Then compute on the values in X_eTaL, run by its own engine in your browser. Every number is measured from the published traces, not illustrated." }</p>
            <div class="controls">{ sets }</div>
            <div class="controls">{ stories }</div>
            if !mine { <div class="controls"><span class="muted">{ "Representation:" }</span>{ reps }</div> }
            <div class="controls"><span class="muted">{ "Color by phase:" }</span>{ levels }</div>
            <div class="tokens">{ strip }</div>
            <p class="scrub">
                <button class="on" onclick={play}>{ if *playing { "Pause" } else { "Play" } }</button>
                <input type="range" min="0" max={(e.length - 1).to_string()} value={t.to_string()} oninput={scrub} aria-label="the cursor's step"/>
                <span>{ token_info }</span>
            </p>
            <h2>{ "Phases" }</h2>
            <p class="muted">{ "Phases as the paper's code finds them: each macrostate less a training mean and normalized, assigned by cosine to one of 64 k-means clusters, which average linkage gathers into 12 groups; fitted on 4,000 TinyStories and NuminaMath documents (ret phases fit). Numbers, not names: no group is named here. " }<a href="../docs/phases.html">{ "How, and how it was checked" }</a></p>
            { phase_section }
            <h2>{ "Views" }</h2>
            <p class="muted">{ format!("{} tokens; the metric drops the start-of-text token. Point at a matrix row or a point to move the cursor.", e.length) }</p>
            <div class="panels">{ panels }</div>
            <h3>{ format!("The values: {} steps by {} dimensions", e.length, p.dim) }</h3>
            { heat }
            <p class="muted">{ "Each step's stored values, divided by the story's 99th-percentile magnitude (red positive, blue negative); the cursor's step outlined." }</p>
            { compare_section }
            if *set < ROLLED {
            <h2>{ "Predicted against actual" }</h2>
            <p class="muted">{ "The trained predictors (step 3,000, depth 1 and depth 0) rolled out from each step's macrostate without re-observing, against what followed. Computed natively (ret rollout) and drawn from the recorded results; the predictor does not run in this page and its weights are not published. " }<a href="../docs/experiments.html#3-pythia-160m-predicted-against-actual">{ "The numbers and what they say" }</a></p>
            <figure>
                <img src={views::rollout_image(SETS[*set].0, e.id)} alt={format!("Story {}: its path in the PCA plane for each predictor with rollouts from its first step and each scene start, and each step's one-step error", e.id)} loading="lazy"/>
                <figcaption class="muted">{ "Top: the story's path (points colored by scene) and 8-step rollouts (black, dashed) from its first step and each scene start (circled). Bottom: each step's one-step error, 1 being as far off as the mean; dashed, no change (the step before as the prediction)." }</figcaption>
            </figure>
            <figure>
                <img src="../images/rollout/horizons.svg" alt="R^2 per horizon of both predictors and of no change over the twelve stories" loading="lazy"/>
                <figcaption class="muted">{ "R^2 per horizon over all twelve stories, beside no change." }</figcaption>
            </figure>
            }
            <h2>{ "Compute on the values" }</h2>
            <div class="controls">{ spans }<span class="muted">{ format!("z: steps {from}..{} ({} by {})", to - 1, to - from, p.dim) }</span></div>
            <textarea value={(*expr).clone()} oninput={edit} rows="3" spellcheck="false" autocomplete="off" aria-label="an X_eTaL expression on z"/>
            <p class="controls">
                <button class="on" onclick={go} disabled={running}>{ "Run" }</button>
                <button onclick={reset} disabled={running || *expr == NORM}>{ "Reset" }</button>
                <span class="muted">{ "The expression starts as each step's norm. Libraries are at hand: \"rt:\" u_se< \"Ret\", \"tn:\" u_se< \"Tensor\"." }</span>
            </p>
            <section class="result">{ result }</section>
            <h2>{ "Your own trace" }</h2>
            <p class="muted">{ "Open a trace of your own, hidden states or macrostates, and every view above replays it: the tokens (as step numbers unless it has token ids), the similarity matrix, a 2-D PCA fitted here on its rows, the values, its phases if it has the published phases' 128 values a step, two of its trajectories compared, and X_eTaL on its values. The file is read in this page and goes nowhere: nothing is uploaded. " }<a href="../docs/trace-format.html">{ "The formats" }</a></p>
            <ul class="muted">
                <li>{ "The browser form, one .rtb file: from a native trace (meta.json, index.jsonl, safetensors), ret trace to-browser DIR FILE.rtb (one layer, f16 or f32)." }</li>
                <li>{ "The text form: one array, hidden.txt or macrostates.txt, of shape [N, T, D] (N trajectories of T steps) or [T, D], with its meta.txt if you like (choose both together). X_eTaL's Trace library reads it, here, with the site's engine; from a native trace, ret trace to-text DIR OUT writes it. For small traces: a large one opens faster as .rtb." }</li>
            </ul>
            <p class="controls"><input type="file" multiple=true accept=".rtb,.txt" onchange={choose} aria-label="open a trace file"/></p>
            { io_line }
            <p class="controls">
                <span class="muted">{ format!("Save {}:", e.source.clone().unwrap_or_else(|| format!("trajectory {}", e.id))) }</span>
                <button onclick={save(0)}>{ format!("{array_name}.txt") }</button>
                <button onclick={save(1)}>{ "meta.txt" }</button>
                <span class="muted">{ "(the text form, written by the Trace library);" }</span>
                <button onclick={save(2)}>{ format!("the whole set, {}", if mine { "your-trace.rtb".to_string() } else { from_file.clone() }) }</button>
            </p>
            <h2>{ "The trace" }</h2>
            if mine {
            <table>
                <tr><th>{ "File" }</th><td>{ (*user).as_ref().map(|(_, w)| w.clone()).unwrap_or_default() }</td></tr>
                <tr><th>{ "Shape" }</th><td>{ format!("{} {}, {} values a step, held as f32", p.entries.len(), if p.entries.len() == 1 { "trajectory" } else { "trajectories" }, p.dim) }</td></tr>
                { for p.meta.iter().map(|(k, v)| html! { <tr><th>{ k }</th><td>{ v }</td></tr> }) }
            </table>
            } else {
            <table>
                <tr><th>{ "Model" }</th><td>{ format!("{} at {}, layer {}", meta("source_model"), meta("source_revision").get(..8).unwrap_or(""), meta("source_layer")) }</td></tr>
                <tr><th>{ "Values" }</th><td>{ if meta("what").is_empty() { format!("the hidden states: {}; {}", meta("hook"), meta("precision")) } else { meta("what") } }</td></tr>
                <tr><th>{ "Stories" }</th><td>{ meta("source_dataset_source") }{ ", " }{ meta("source_dataset_license") }</td></tr>
                <tr><th>{ "PCA" }</th><td><a href="../data/pca.json">{ "pca.json" }</a>{ ": the bases, fitted natively (numpy, scripts/site_data.py) and projected here. X_eTaL's own PCA (bl:p_ca) takes 3.4 s natively on the RET rows of all twelve stories and far longer on the raw ones, so it is not run in the page." }</td></tr>
                <tr><th>{ "Phases" }</th><td>{
                    match &*phases {
                        Some(Ok(f)) => {
                            let m = |k: &str| f.meta.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone()).unwrap_or_default();
                            html! { <><a href={format!("../data/phases/{PHASES}.json")}>{ format!("{PHASES}.json") }</a>{ format!(": {} clusters in {} groups, fitted on {} documents ({} tokens) of {}", f.k(), f.g(), m("documents"), m("tokens"), m("fitted_on")) }</> }
                        }
                        _ => html! {},
                    }
                }</td></tr>
                <tr><th>{ "File" }</th><td><a href={format!("../data/traces/{}.rtb", file(*set, *rep))}>{ format!("{}.rtb", file(*set, *rep)) }</a>{ format!(": {} stories, {} values a step, {:?} (docs/trace-format.md, the browser form)", p.entries.len(), p.dim, p.dtype) }</td></tr>
            </table>
            }
        </main>
        </>
    }
}
