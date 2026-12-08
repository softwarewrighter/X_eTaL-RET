//! The Run button of X_eTaL-RET's demo pages (scripts/pages.py writes
//! them): a page whose `#demo-run` element names a numbered demo
//! (`data-demo="03-closure"`) gets the demo run in the browser by
//! X_eTaL's own engine (ret-play, the libraries embedded) when its
//! button is pressed. The files the demo reads (the site's published
//! traces and phase fit) are fetched into the engine's store first; the
//! output is shown with the time it took and whether it equals the
//! recorded output, which ret-play embeds (demos/baselines/). `?run` in
//! the address presses the button when the page opens. The runner's own
//! page (run/index.html) runs any numbered demo named in its address
//! (`run/?demo=07-baselines&run`), the slow ones included, which is how
//! scripts/demo-times.sh times them. Nothing leaves the page.

use gloo_timers::callback::Timeout;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Document, Element, HtmlButtonElement};

fn main() {
    console_error_panic_hook::set_once();
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let Some(root) = doc.get_element_by_id("demo-run") else {
        return;
    };
    let query = web_sys::window()
        .and_then(|w| w.location().search().ok())
        .unwrap_or_default();
    let params: Vec<&str> = query.trim_start_matches('?').split('&').collect();
    // The runner's own page (run/) names the demo in its address.
    let Some(name) = root.get_attribute("data-demo").or_else(|| {
        params
            .iter()
            .find_map(|p| p.strip_prefix("demo="))
            .map(str::to_string)
    }) else {
        return;
    };
    let _ = root.set_attribute("data-demo", &name);
    let Some(button) = root
        .query_selector("button")
        .ok()
        .flatten()
        .and_then(|b| b.dyn_into::<HtmlButtonElement>().ok())
    else {
        return;
    };
    if ret_play::numbered(&name).is_none() {
        say(&doc, "status", &format!("{name} is not a demo here"));
        return;
    }
    button.set_disabled(false);
    let b = button.clone();
    let press = Closure::<dyn Fn()>::new(move || {
        b.set_disabled(true);
        let name = name.clone();
        let b = b.clone();
        wasm_bindgen_futures::spawn_local(async move {
            press(&name).await;
            b.set_disabled(false);
        });
    });
    button.set_onclick(Some(press.as_ref().unchecked_ref()));
    press.forget();
    if params.contains(&"run") {
        button.click();
    }
}

/// The element `#demo-run-<what>`.
fn part(doc: &Document, what: &str) -> Option<Element> {
    doc.get_element_by_id(&format!("demo-run-{what}"))
}

fn say(doc: &Document, what: &str, text: &str) {
    if let Some(e) = part(doc, what) {
        e.set_text_content(Some(text));
    }
}

fn now() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or_default()
}

/// Fetch a file of the site (relative to the page) as bytes.
async fn fetch(url: &str) -> Result<Vec<u8>, String> {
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
    let buf = JsFuture::from(r.array_buffer().map_err(js)?)
        .await
        .map_err(js)?;
    Ok(js_sys::Uint8Array::new(&buf).to_vec())
}

/// Wait `ms` milliseconds, so the page paints what was said before the
/// engine takes the thread.
async fn pause(ms: u32) {
    let (tx, rx) = futures_channel();
    Timeout::new(ms, move || tx(())).forget();
    rx.await;
}

/// A one-shot channel from a callback to a future, by a JS promise.
fn futures_channel() -> (
    impl FnOnce(()) + 'static,
    impl std::future::Future<Output = ()>,
) {
    let mut resolve = None;
    let p = js_sys::Promise::new(&mut |r, _| resolve = Some(r));
    let r = resolve.expect("the promise ran its executor");
    let send = move |()| {
        let _ = r.call0(&wasm_bindgen::JsValue::NULL);
    };
    let wait = async move {
        let _ = JsFuture::from(p).await;
    };
    (send, wait)
}

/// Run the demo: its files fetched into the store, then the program.
async fn press(name: &str) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let root = doc.get_element_by_id("demo-run");
    let mark = |r: &str| {
        if let Some(e) = &root {
            let _ = e.set_attribute("data-result", r);
        }
    };
    mark("running");
    if let Some(out) = part(&doc, "out") {
        out.set_text_content(Some(""));
        let _ = out.set_attribute("hidden", "");
    }
    let files = ret_play::files(name);
    if !files.is_empty() {
        say(
            &doc,
            "status",
            &format!("Fetching {} file(s)...", files.len()),
        );
        for f in files {
            // The demos name site/data/ from demos/; the site serves it
            // as data/, beside this page's directory.
            let url = f.replacen("../site/", "../", 1);
            match fetch(&url).await.and_then(|b| ret_play::put_bytes(f, &b)) {
                Ok(()) => {}
                Err(e) => {
                    say(&doc, "status", &format!("Could not fetch a file: {e}"));
                    mark("error");
                    return;
                }
            }
        }
    }
    say(&doc, "status", "Running...");
    pause(30).await;
    let Some((src, recorded)) = ret_play::numbered(name) else {
        return;
    };
    let t = now();
    let got = ret_play::run(src);
    let secs = (now() - t) / 1000.0;
    let verdict = if got.err.is_empty() {
        ret_play::compare(&got.out, recorded)
    } else {
        ret_play::Verdict::Different
    };
    if let Some(out) = part(&doc, "out") {
        out.set_text_content(Some(&format!("{}{}", got.out, got.err)));
        let _ = out.remove_attribute("hidden");
    }
    let says = match verdict {
        ret_play::Verdict::Same => "the recorded output above, character for character",
        ret_play::Verdict::Close => {
            "the recorded output above, every number to 12 significant digits (not character for character: the WebAssembly build can round the last digit of a full-precision number otherwise)"
        }
        ret_play::Verdict::Different => "DIFFERENT from the recorded output above",
    };
    say(
        &doc,
        "status",
        &format!("Ran in {secs:.1} s in your browser; its output is {says}."),
    );
    if let Some(e) = &root {
        let _ = e.set_attribute("data-seconds", &format!("{secs:.2}"));
    }
    mark(verdict.word());
}
