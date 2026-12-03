//! The browser form: what is written is read back exactly, in both
//! precisions; damaged files are errors that say what is wrong; a
//! byte-level BPE vocabulary decodes token ids into their text.
use ret_pack::{Dtype, Entry, Pack, Vocab};

fn entry(id: usize, length: usize) -> Entry {
    Entry {
        id,
        length,
        source: Some(format!("story-{id}")),
        token_ids: Some((0..length as u32).map(|i| i * 7 + id as u32).collect()),
        boundaries: Some(vec![0, length / 2]),
        tokens: Some((0..length).map(|i| format!(" t{i}")).collect()),
    }
}

fn pack(dtype: Dtype) -> Pack {
    let dim = 3;
    let entries = vec![entry(1, 4), entry(2, 2)];
    // Values a half holds exactly when dtype is f16; awkward f32s otherwise.
    let values: Vec<Vec<f32>> = entries
        .iter()
        .map(|e| {
            (0..e.length * dim)
                .map(|i| match dtype {
                    Dtype::F16 => (i as f32 - 3.0) * 0.125,
                    Dtype::F32 => (i as f32 + 0.1).powf(1.7) * -1e-3 + 1e7 * (i % 2) as f32,
                })
                .collect()
        })
        .collect();
    Pack {
        meta: vec![
            ("producer".into(), "test".into()),
            ("model".into(), "none".into()),
        ],
        dtype,
        dim,
        layer: "z".into(),
        entries,
        values,
    }
}

#[test]
fn a_pack_reads_back_exactly() {
    for dtype in [Dtype::F16, Dtype::F32] {
        let p = pack(dtype);
        let bytes = p.encode().unwrap();
        assert!(bytes.starts_with(b"ret-trace-browser 1\n"));
        let q = Pack::decode(&bytes).unwrap();
        assert_eq!(p, q, "{dtype:?}");
        // The meta keeps its order.
        assert_eq!(q.meta[0].0, "producer");
    }
}

#[test]
fn values_take_their_dtype_width() {
    let (a, b) = (
        pack(Dtype::F16).encode().unwrap(),
        pack(Dtype::F32).encode().unwrap(),
    );
    // 6 rows of 3 values: 36 bytes as f16, 72 as f32; the headers match
    // but for the dtype's name.
    assert_eq!(b.len() - a.len(), 36);
}

#[test]
fn f16_values_that_a_half_cannot_hold_are_refused() {
    let mut p = pack(Dtype::F16);
    p.values[0][0] = 0.1;
    let e = p.encode().unwrap_err();
    assert!(e.contains("not exact in f16"), "{e}");
}

#[test]
fn rows_and_steps() {
    let p = pack(Dtype::F32);
    assert_eq!(p.row(0, 1), &p.values[0][3..6]);
    assert_eq!(p.rows(0, 1, 3).len(), 6);
    assert_eq!(p.offset(1), 0, "story 2 has no BOS");
}

#[test]
fn a_bos_shifts_the_boundaries() {
    let mut p = pack(Dtype::F32);
    p.entries[0].token_ids.as_mut().unwrap()[0] = 0;
    p.entries[0].source = Some("abrupt_01".into());
    assert_eq!(p.offset(0), 1);
    assert_eq!(p.scene_starts(0), vec![1, 3]);
    assert_eq!(p.scene_starts(1), vec![0, 1]);
}

#[test]
fn damaged_files_say_what_is_wrong() {
    let good = pack(Dtype::F32).encode().unwrap();
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (b"ret-trace-native 1\n".to_vec(), "not a browser trace"),
        (
            [b"ret-trace-browser 2\n".as_slice(), &good[20..]].concat(),
            "version",
        ),
        (good[..22].to_vec(), "truncated"),
        (good[..good.len() - 1].to_vec(), "values"),
        ([good.as_slice(), &[0, 0, 0, 0]].concat(), "values"),
    ];
    for (bytes, says) in cases {
        let e = Pack::decode(&bytes).unwrap_err();
        assert!(e.contains(says), "{e} (expected {says})");
    }
    let mut p = pack(Dtype::F32);
    p.entries[1].tokens = Some(vec!["one".into()]);
    let e = p.encode().unwrap_err();
    assert!(e.contains("1 tokens for 2 steps"), "{e}");
    let mut p = pack(Dtype::F32);
    p.values[1][0] = f32::NAN;
    assert!(p.encode().unwrap_err().contains("not finite"));
}

/// A byte-level BPE vocabulary as tokenizer.json holds one: GPT-2's
/// byte-to-character map, so a space is "\u{120}" and a newline "\u{10a}".
const TOKENIZER: &str = r#"{
  "added_tokens": [{"id": 0, "content": "<|endoftext|>"}],
  "model": {"type": "BPE", "vocab": {"<|endoftext|>": 0, "L": 1, "ily": 2, "Ġpacked": 3,
    "Ċ": 4, "âĢ": 5, "Ļ": 6, "Ã©": 7}}
}"#;

#[test]
fn a_vocabulary_decodes_ids_into_text() {
    let v = Vocab::from_tokenizer_json(TOKENIZER).unwrap();
    let pieces: Vec<String> = [1, 2, 3, 4, 7, 0].iter().map(|&i| v.piece(i)).collect();
    assert_eq!(
        pieces,
        ["L", "ily", " packed", "\n", "\u{e9}", "<|endoftext|>"]
    );
    // Half a character's bytes, as a tokenizer's decode shows them.
    assert_eq!(v.piece(5), "\u{fffd}");
    assert_eq!(v.piece(99), "\u{fffd}");
}
