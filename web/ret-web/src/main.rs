//! X_eTaL-RET's live explorer (docs/plan.md, Saga 3): the planted-scene
//! traces (site/data/traces, the browser form `ret trace to-browser`
//! writes) loaded in the browser. Pick a set and a story, scrub its
//! tokens with the text shown and each scene colored, choose which
//! steps to take (the token, its scene, the story up to it, or all of
//! it), and run an X_eTaL expression on their RET macrostates with
//! X_eTaL's own engine (ret-play): the program is shown as it ran, `z`
//! bound to the selected steps exactly as stored.
//! `?run` in the address runs the expression as soon as the traces load.

mod select;

use gloo_timers::callback::Timeout;
use ret_pack::Pack;
use ret_play::{NORM, Output, program, run};
use select::{Span, range, scene_of};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{HtmlInputElement, HtmlTextAreaElement};
use yew::prelude::*;

/// The traces: file, label.
const SETS: [(&str, &str); 2] = [
    ("paper-stories-pythia160m-l6", "The paper's stories"),
    ("planted-scenes-pythia160m-l6", "This project's stories"),
];
/// Scene colors (the static explorer's).
const SCENE: [&str; 4] = ["#2f81f7", "#d1242f", "#1a7f37", "#bf8700"];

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

#[derive(Clone, PartialEq)]
enum Ran {
    Not,
    Running,
    /// The program as it ran, and what it printed.
    Done(String, Output),
}

#[function_component(App)]
fn app() -> Html {
    let packs = use_state(|| vec![None::<Result<Pack, String>>; SETS.len()]);
    let set = use_state(|| 0usize);
    let story = use_state(|| 0usize);
    let cursor = use_state(|| 0usize);
    let span = use_state(|| Span::Scene);
    let expr = use_state(|| NORM.to_string());
    let ran = use_state(|| Ran::Not);
    let autorun = use_state(|| {
        let search = web_sys::window()
            .and_then(|w| w.location().search().ok())
            .unwrap_or_default();
        search
            .trim_start_matches('?')
            .split('&')
            .any(|k| k == "run")
    });
    {
        let packs = packs.clone();
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                let mut all = Vec::new();
                for (name, _) in SETS {
                    all.push(Some(fetch(name).await));
                }
                packs.set(all);
            });
        });
    }
    let header = html! {
        <header>
            <a class="brand" href="../index.html">{ "X_eTaL-RET" }</a>
            <nav>
                <a href="../explorer.html">{ "Static explorer" }</a>
                <a href="../docs/experiments.html">{ "Experiments" }</a>
                <a href="../docs/results.html">{ "Results" }</a>
                <a href="https://github.com/softwarewrighter/X_eTaL-RET">{ "Source" }</a>
            </nav>
        </header>
    };
    let p = match &packs[*set] {
        None => {
            return html! { <>{ header }<main><p class="hint">{ "Loading the traces..." }</p></main></> };
        }
        Some(Err(e)) => return html! { <>{ header }<main><p class="err">{ e }</p></main></> },
        Some(Ok(p)) => p.clone(),
    };
    let i = (*story).min(p.entries.len() - 1);
    let e = &p.entries[i];
    let t = (*cursor).min(e.length - 1);
    let (from, to) = range(&p, i, t, *span);
    let starts = p.scene_starts(i);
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
        SETS[*set].1,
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
        .enumerate()
        .map(|(k, (_, label))| html! { <button class={classes!((k == *set).then_some("on"))} onclick={pick_set(k)}>{ *label }</button> })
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
            let color = if starts.first().is_some_and(|&s| k < s) { "#8c959f" } else { SCENE[scene_of(&p, i, k) % SCENE.len()] };
            let mut c = classes!();
            if k == t {
                c.push("hot");
            }
            if (from..to).contains(&k) {
                c.push("sel");
            }
            let style = format!("border-bottom: 3px solid {color}");
            let boundary = starts.contains(&k).then(|| html! { <span class="bound" title="a scene begins">{ "|" }</span> });
            html! { <>{ for boundary }<span class={c} style={style} onclick={move_to(k)} title={format!("step {k}")}>{ text }</span></> }
        })
        .collect();
    let token_info = format!(
        "Step {t} of {}: {:?}{}{}",
        e.length,
        tokens.get(t).cloned().unwrap_or_default(),
        e.token_ids
            .as_ref()
            .map(|ids| format!(", token id {}", ids[t]))
            .unwrap_or_default(),
        if starts.first().is_some_and(|&s| t < s) {
            ", before the first scene (BOS)".to_string()
        } else {
            format!(", scene {}", scene_of(&p, i, t) + 1)
        }
    );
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
    let meta = |k: &str| {
        p.meta
            .iter()
            .find(|(m, _)| m == k)
            .map(|(_, v)| v.clone())
            .unwrap_or_default()
    };
    html! {
        <>
        { header }
        <main>
            <h1>{ "Live explorer" }</h1>
            <p>{ "Twelve short stories of three abruptly changing scenes, run through Pythia-160M; each token's RET macrostate (the paper's encoder, trained here; 128 values) is replayed below. Scrub the tokens, choose the steps, and compute on their macrostates in X_eTaL, run by its own engine in your browser." }</p>
            <div class="controls">{ sets }</div>
            <div class="controls">{ stories }</div>
            <div class="tokens">{ strip }</div>
            <p class="scrub">
                <input type="range" min="0" max={(e.length - 1).to_string()} value={t.to_string()} oninput={scrub} aria-label="the cursor's step"/>
                <span>{ token_info }</span>
            </p>
            <h2>{ "Compute on the macrostates" }</h2>
            <div class="controls">{ spans }<span class="muted">{ format!("z: steps {from}..{} ({} by {})", to - 1, to - from, p.dim) }</span></div>
            <textarea value={(*expr).clone()} oninput={edit} rows="3" spellcheck="false" autocomplete="off" aria-label="an X_eTaL expression on z"/>
            <p class="controls">
                <button class="on" onclick={go} disabled={running}>{ "Run" }</button>
                <button onclick={reset} disabled={running || *expr == NORM}>{ "Reset" }</button>
                <span class="muted">{ "The expression starts as each step's norm. Libraries are at hand: \"rt:\" u_se< \"Ret\", \"tn:\" u_se< \"Tensor\"." }</span>
            </p>
            <section class="result">{ result }</section>
            <h2>{ "The trace" }</h2>
            <table>
                <tr><th>{ "Model" }</th><td>{ format!("{} at {}, layer {}", meta("source_model"), meta("source_revision").get(..8).unwrap_or(""), meta("source_layer")) }</td></tr>
                <tr><th>{ "Macrostates" }</th><td>{ meta("what") }</td></tr>
                <tr><th>{ "Stories" }</th><td>{ meta("source_dataset_source") }{ ", " }{ meta("source_dataset_license") }</td></tr>
                <tr><th>{ "File" }</th><td><a href={format!("../data/traces/{}.rtb", SETS[*set].0)}>{ format!("{}.rtb", SETS[*set].0) }</a>{ format!(": {} stories, {} values a step, {:?} (docs/trace-format.md, the browser form)", p.entries.len(), p.dim, p.dtype) }</td></tr>
            </table>
        </main>
        </>
    }
}
