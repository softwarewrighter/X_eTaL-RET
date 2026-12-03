//! `ret trace to-browser` and `from-browser`: native to browser to native
//! gives back the same files (metadata, index, shards) in f16 and f32;
//! tokens get their text from a tokenizer; traces with no browser form
//! are refused. With Pythia's tokenizer in the Hugging Face cache, the
//! planted-scene stories' token text is the site's (site/data/planted.json,
//! written by Hugging Face's own decode).
use std::path::Path;
use std::process::Command;

use ret_pack::Pack;
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine};
use ret_trace::stream::ShardWriter;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// A native trace of two stories, the first starting with BOS.
fn native(dir: &Path, dtype: Dtype) {
    let mut w = ShardWriter::new(dir, "z", dtype, 1 << 20).unwrap();
    let d = 4;
    for (k, ids) in [vec![0u32, 1, 2, 3], vec![3, 4, 1]].into_iter().enumerate() {
        let t = ids.len();
        let v: Vec<f32> = (0..t * d)
            .map(|i| (i as f32 - 5.0) * 0.25 + k as f32)
            .collect();
        let line = IndexLine {
            id: 0,
            shard: String::new(),
            tensor: String::new(),
            length: t,
            source: Some(format!("story-{k}")),
            token_ids: Some(ids),
            boundaries: Some(vec![0, 1]),
        };
        w.push(&v, t, d, line).unwrap();
    }
    w.finish(&Meta(vec![
        ("producer".into(), "test".into()),
        ("model".into(), "work/runs/x/model.safetensors".into()),
        ("source_model".into(), "EleutherAI/pythia-160m".into()),
    ]))
    .unwrap();
}

const TOKENIZER: &str = r#"{"added_tokens": [{"id": 0, "content": "<|endoftext|>"}],
  "model": {"vocab": {"<|endoftext|>": 0, "Once": 1, "Ġupon": 2, "Ċ": 3, ".": 4}}}"#;

#[test]
fn native_to_browser_to_native_is_the_same_files() {
    for dtype in [Dtype::F16, Dtype::F32] {
        let d = tempfile::tempdir().unwrap();
        let (a, file, b, tok) = (
            d.path().join("a"),
            d.path().join("a.rtb"),
            d.path().join("b"),
            d.path().join("tokenizer.json"),
        );
        native(&a, dtype);
        std::fs::write(&tok, TOKENIZER).unwrap();
        let o = ret(&[
            "trace",
            "to-browser",
            s(&a),
            s(&file),
            "--tokenizer",
            s(&tok),
        ]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let o = ret(&["trace", "from-browser", s(&file), s(&b)]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        for f in ["meta.json", "index.jsonl", "hidden-00000.safetensors"] {
            assert_eq!(
                std::fs::read(a.join(f)).unwrap(),
                std::fs::read(b.join(f)).unwrap(),
                "{f} {dtype:?}"
            );
        }
        let p = Pack::decode(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(p.layer, "z");
        assert_eq!(p.dim, 4);
        assert_eq!(p.meta[0], ("producer".to_string(), "test".to_string()));
        let tokens = p.entries[0].tokens.clone().unwrap();
        assert_eq!(tokens, ["<|endoftext|>", "Once", " upon", "\n"]);
        assert_eq!(p.scene_starts(0), vec![1, 2]);
        assert_eq!(p.scene_starts(1), vec![0, 1]);
    }
}

#[test]
fn without_a_tokenizer_there_is_no_text() {
    let d = tempfile::tempdir().unwrap();
    let (a, file) = (d.path().join("a"), d.path().join("a.rtb"));
    native(&a, Dtype::F32);
    assert!(
        ret(&["trace", "to-browser", s(&a), s(&file)])
            .status
            .success()
    );
    let p = Pack::decode(&std::fs::read(&file).unwrap()).unwrap();
    assert!(
        p.entries
            .iter()
            .all(|e| e.tokens.is_none() && e.token_ids.is_some())
    );
}

#[test]
fn f64_traces_and_damaged_files_are_refused() {
    let d = tempfile::tempdir().unwrap();
    let (a, file) = (d.path().join("a"), d.path().join("a.rtb"));
    native(&a, Dtype::F64);
    let o = ret(&["trace", "to-browser", s(&a), s(&file)]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("no browser form"));
    std::fs::write(&file, b"ret-trace-browser 1\n\x05\x00").unwrap();
    let o = ret(&["trace", "from-browser", s(&file), s(&d.path().join("b"))]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("truncated"));
}

#[test]
fn the_site_shows_the_tokenizers_own_text() {
    // Needs Pythia's tokenizer at the traces' revision in the Hugging Face
    // cache, and the site's data; skipped (and said so) without them.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let home = std::env::var("HOME").unwrap_or_default();
    let tok = std::env::var("HF_HUB_CACHE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| Path::new(&home).join(".cache/huggingface/hub"))
        .join("models--EleutherAI--pythia-160m/snapshots/50f5173d932e8e61f858120bcb800b97af589f46/tokenizer.json");
    let site = root.join("site/data/planted.json");
    if !tok.exists() || !site.exists() {
        eprintln!("skipped: no cached Pythia tokenizer or site data");
        return;
    }
    let v = ret_pack::Vocab::from_tokenizer_json(&std::fs::read_to_string(&tok).unwrap()).unwrap();
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(&site).unwrap()).unwrap();
    let stories = data["stories"].as_array().unwrap();
    assert_eq!(stories.len(), 12);
    let mut n = 0;
    for st in stories {
        // planted.json drops the BOS; its ids come from the traces' index.
        let set = if st["set"].as_str().unwrap().contains("paper") {
            "paper-stories"
        } else {
            "planted-scenes"
        };
        let index = root.join("work/traces").join(set).join("index.jsonl");
        let Ok(text) = std::fs::read_to_string(&index) else {
            eprintln!("skipped: no {}", index.display());
            return;
        };
        let line = text
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .find(|l| l["source"] == st["id"])
            .unwrap();
        let ids: Vec<u32> = line["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let ids = if ids[0] == 0 { &ids[1..] } else { &ids[..] };
        let want: Vec<&str> = st["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_str().unwrap())
            .collect();
        let got: Vec<String> = ids.iter().map(|&i| v.piece(i)).collect();
        assert_eq!(got, want, "{}", st["id"]);
        n += got.len();
    }
    assert!(n > 1000);
}
