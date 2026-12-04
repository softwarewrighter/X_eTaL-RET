//! A trace of your own, opened in the explorer, and the explorer's
//! traces saved (docs/trace-format.md). Files are read in the page and
//! never sent anywhere.
//!
//! Opened: the browser form (`.rtb`, as `ret trace to-browser` writes it
//! from a native trace) read by ret-pack, or the text form (one array,
//! `hidden.txt` or `macrostates.txt`, of shape `[N, T, D]` or `[T, D]`,
//! and its `meta.txt` if you like) read by X_eTaL's Trace library in the
//! site's engine (ret-play). Its shape is checked for the views: at least
//! one trajectory, two steps each, a value a step at least, every value
//! finite in f32 (the page holds values as the browser form does).
//! Saved: a trajectory in text form, written by the Trace library, with
//! its metadata, and the whole set in the browser form. Plain functions,
//! tested natively.

use ret_pack::{Dtype, Entry, Pack};
use ret_play::{Array, read_array, read_meta, write_array, write_meta};
use ret_views::boundary::unit_rows;
use ret_views::{Basis, rows};

/// The largest text file opened (the text form is for small traces; a
/// large one is read faster as `.rtb`).
pub const MAX_TEXT: usize = 16 << 20;

/// What a file is, by its first line.
#[derive(Debug, PartialEq)]
enum Kind {
    Browser,
    Array,
    Meta,
}

fn kind(name: &str, bytes: &[u8]) -> Result<Kind, String> {
    let head = &bytes[..bytes.len().min(64)];
    let first = head.split(|&b| b == b'\n').next().unwrap_or_default();
    match first {
        b"ret-trace-array 1" => Ok(Kind::Array),
        b"ret-trace-meta 1" => Ok(Kind::Meta),
        f if f.starts_with(b"ret-trace-browser") => Ok(Kind::Browser),
        _ if name.ends_with(".safetensors")
            || name.ends_with(".jsonl")
            || name.ends_with(".json") =>
        {
            Err(format!(
                "{name}: a native trace's file. Convert the trace first: ret trace to-browser DIR FILE.rtb (one layer, f16 or f32), or ret trace to-text DIR OUT for its text form."
            ))
        }
        _ => Err(format!(
            "{name}: not a trace file (its first line is neither ret-trace-browser, ret-trace-array 1 nor ret-trace-meta 1)"
        )),
    }
}

/// The text form's array as a pack: `[N, T, D]` as N trajectories of T
/// steps, `[T, D]` as one; the metadata less its `format`.
pub fn pack_of(a: &Array, meta: Vec<(String, String)>) -> Result<Pack, String> {
    let (n, t, d) = match a.shape[..] {
        [n, t, d] => (n, t, d),
        [t, d] => (1, t, d),
        _ => {
            return Err(format!(
                "{}: an array of shape {:?}; the views take hidden states or macrostates of shape [N, T, D] (N trajectories of T steps) or [T, D]",
                a.name, a.shape
            ));
        }
    };
    let values: Vec<Vec<f32>> = a
        .values
        .chunks((t * d).max(1))
        .map(|c| c.iter().map(|&x| x as f32).collect())
        .collect();
    // One trajectory saved here (save_text) carries its token ids and
    // scene starts in its metadata: given back to it.
    let list = |k: &str| -> Option<Vec<usize>> {
        let v = meta.iter().find(|(m, _)| m == k)?;
        v.1.split_whitespace().map(|x| x.parse().ok()).collect()
    };
    let (ids, starts) = if n == 1 {
        (
            list("token_ids")
                .filter(|v| v.len() == t)
                .map(|v| v.into_iter().map(|x| x as u32).collect()),
            list("boundaries"),
        )
    } else {
        (None, None)
    };
    let p = Pack {
        meta: meta.into_iter().filter(|(k, _)| k != "format").collect(),
        dtype: Dtype::F32,
        dim: d,
        layer: a.name.clone(),
        entries: (1..=n)
            .map(|id| Entry {
                id,
                length: t,
                source: Some(format!("{} {id}", a.name)),
                token_ids: ids.clone(),
                boundaries: starts.clone(),
                tokens: None,
            })
            .collect(),
        values: if n * t * d == 0 {
            vec![vec![]; n]
        } else {
            values
        },
    };
    viewable(&p)?;
    Ok(p)
}

/// A pack the views can show: a trajectory at least, each of two steps
/// after its BOS at least, a value a step at least, every value finite.
pub fn viewable(p: &Pack) -> Result<(), String> {
    if p.entries.is_empty() {
        return Err("no trajectories".into());
    }
    if p.dim == 0 {
        return Err("no values a step (D is 0)".into());
    }
    for (i, e) in p.entries.iter().enumerate() {
        if e.length < 2 + p.offset(i) {
            return Err(format!(
                "trajectory {}: {} step(s); the views need 2 at least",
                e.id, e.length
            ));
        }
        if let Some(b) = p.scene_starts(i).into_iter().find(|&b| b >= e.length) {
            return Err(format!(
                "trajectory {}: a scene starts at step {b}, past its end",
                e.id
            ));
        }
        if let Some(k) = p.values[i].iter().position(|x| !x.is_finite()) {
            return Err(format!(
                "trajectory {}: value {} is not finite (in f32, as the page holds values)",
                e.id,
                k + 1
            ));
        }
    }
    Ok(())
}

/// What was opened: the pack, and a line saying what it is.
pub struct Opened {
    pub pack: Pack,
    pub what: String,
}

/// Open files (name, bytes) chosen together: one `.rtb`, or one array
/// in text form with its `meta.txt` or without.
pub fn open(files: &[(String, Vec<u8>)]) -> Result<Opened, String> {
    let (mut browser, mut arrays, mut metas) = (vec![], vec![], vec![]);
    for (name, bytes) in files {
        match kind(name, bytes)? {
            Kind::Browser => browser.push((name, bytes)),
            Kind::Array => arrays.push((name, bytes)),
            Kind::Meta => metas.push((name, bytes)),
        }
    }
    match (browser.len(), arrays.len(), metas.len()) {
        (1, 0, 0) => {
            let (name, bytes) = browser[0];
            let pack = Pack::decode(bytes).map_err(|e| format!("{name}: {e}"))?;
            viewable(&pack).map_err(|e| format!("{name}: {e}"))?;
            let what = format!(
                "{name}: the browser form, {} trajectories of {} values a step ({:?})",
                pack.entries.len(),
                pack.dim,
                pack.dtype
            );
            Ok(Opened { pack, what })
        }
        (0, 1, m) if m <= 1 => {
            let text = |name: &str, bytes: &[u8]| -> Result<String, String> {
                if bytes.len() > MAX_TEXT {
                    return Err(format!(
                        "{name}: {} MB of text; the text form is for small traces (at most {} MB here). Convert it to the browser form: ret trace to-native, then ret trace to-browser.",
                        bytes.len() >> 20,
                        MAX_TEXT >> 20
                    ));
                }
                String::from_utf8(bytes.to_vec()).map_err(|_| format!("{name}: not UTF-8 text"))
            };
            let (name, bytes) = arrays[0];
            let a = read_array(&text(name, bytes)?).map_err(|e| format!("{name}: {e}"))?;
            let meta = match metas.first() {
                Some((mname, mb)) => {
                    read_meta(&text(mname, mb)?).map_err(|e| format!("{mname}: {e}"))?
                }
                None => vec![],
            };
            let pack = pack_of(&a, meta).map_err(|e| format!("{name}: {e}"))?;
            let what = format!(
                "{name}: the text form, read by X_eTaL's Trace library: {} of shape {:?}{}",
                a.name,
                a.shape,
                if metas.is_empty() {
                    String::new()
                } else {
                    format!(", with {}", metas[0].0)
                }
            );
            Ok(Opened { pack, what })
        }
        (0, 0, _) => Err("choose a trace: a .rtb file, or an array in text form (hidden.txt or macrostates.txt) with its meta.txt if you have one".into()),
        _ => Err("one trace at a time: a single .rtb, or a single array in text form with at most one meta.txt".into()),
    }
}

/// A 2-D PCA of the pack's own rows, for a trace with no published
/// basis: every trajectory's unit rows (the BOS dropped), as
/// scripts/site_data.py fits the published ones on the stories.
pub fn basis(p: &Pack) -> Basis {
    let all: Vec<Vec<f64>> = (0..p.entries.len())
        .flat_map(|i| unit_rows(&rows(&p.values[i], p.dim, p.offset(i) == 1)))
        .collect();
    Basis::fit(&all)
}

/// Trajectory `i` as an array in text form (`[T, D]`, named `name`),
/// written by the Trace library.
pub fn save_array(p: &Pack, i: usize, name: &str) -> Result<String, String> {
    write_array(&Array {
        name: name.to_string(),
        shape: vec![p.entries[i].length, p.dim],
        values: p.values[i].iter().map(|&x| x as f64).collect(),
    })
}

/// Trajectory `i`'s metadata in text form, written by the Trace
/// library: the pack's own (each key as `from_KEY`), less what no
/// longer holds, with what was taken and from where, and its token ids
/// and scene starts (which [`pack_of`] gives back to it).
pub fn save_meta(p: &Pack, i: usize, from: &str) -> Result<String, String> {
    let e = &p.entries[i];
    let mut meta = vec![
        (
            "producer".to_string(),
            "the X_eTaL-RET live explorer".to_string(),
        ),
        (
            "taken_from".to_string(),
            format!(
                "{from}, trajectory {} ({})",
                e.id,
                e.source.clone().unwrap_or_default()
            ),
        ),
        ("trajectories".to_string(), "1".to_string()),
        ("steps".to_string(), e.length.to_string()),
        ("hidden_dim".to_string(), p.dim.to_string()),
        (
            "precision".to_string(),
            format!("stored {:?}, written as f64 decimals (exact)", p.dtype).to_lowercase(),
        ),
    ];
    let skip = [
        "producer",
        "trajectories",
        "steps",
        "tokens",
        "hidden_dim",
        "precision",
        "token_ids",
        "boundaries",
    ];
    meta.extend(
        p.meta
            .iter()
            .filter(|(k, _)| !skip.contains(&k.as_str()))
            .map(|(k, v)| {
                let k = if k.starts_with("from_") {
                    k.clone()
                } else {
                    format!("from_{k}")
                };
                (k, v.clone())
            }),
    );
    if let Some(ids) = &e.token_ids {
        let s: Vec<String> = ids.iter().map(u32::to_string).collect();
        meta.push(("token_ids".to_string(), s.join(" ")));
    }
    if let Some(b) = &e.boundaries {
        let s: Vec<String> = b.iter().map(usize::to_string).collect();
        meta.push(("boundaries".to_string(), s.join(" ")));
    }
    meta.insert(0, ("format".to_string(), "ret-trace-text 1".to_string()));
    write_meta(&meta)
}

/// Both: the array and its metadata.
pub fn save_text(p: &Pack, i: usize, name: &str, from: &str) -> Result<(String, String), String> {
    Ok((save_array(p, i, name)?, save_meta(p, i, from)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn text_shapes_become_trajectories() {
        let a = Array {
            name: s("macrostates"),
            shape: vec![2, 3, 2],
            values: (0..12).map(f64::from).collect(),
        };
        let p = pack_of(
            &a,
            vec![(s("format"), s("ret-trace-text 1")), (s("model"), s("m"))],
        )
        .unwrap();
        assert_eq!((p.entries.len(), p.dim, p.entries[1].length), (2, 2, 3));
        assert_eq!(p.values[1], [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        assert_eq!(p.meta, [(s("model"), s("m"))]);
        assert_eq!(p.entries[0].source.as_deref(), Some("macrostates 1"));
        let one = Array {
            shape: vec![6, 2],
            ..a.clone()
        };
        assert_eq!(pack_of(&one, vec![]).unwrap().entries.len(), 1);
        for (shape, want) in [
            (vec![12], "of shape [12]"),
            (vec![12, 1, 1, 1], "of shape [12, 1, 1, 1]"),
            (vec![1, 12], "1 step(s)"),
            (vec![6, 2, 0], "no values a step"),
            (vec![0, 2, 6], "no trajectories"),
        ] {
            let n = shape.iter().product::<usize>();
            let b = Array {
                shape,
                values: vec![0.5; n],
                ..a.clone()
            };
            let e = pack_of(&b, vec![]).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        let big = Array {
            shape: vec![2, 1],
            values: vec![1e300, 0.0],
            ..a.clone()
        };
        assert!(
            pack_of(&big, vec![])
                .unwrap_err()
                .contains("not finite (in f32")
        );
    }

    #[test]
    fn opened_in_both_forms_and_refused_with_a_reason() {
        let a = Array {
            name: s("hidden"),
            shape: vec![3, 2],
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5],
        };
        let text = write_array(&a).unwrap().into_bytes();
        let meta = write_meta(&[(s("format"), s("ret-trace-text 1")), (s("model"), s("toy"))])
            .unwrap()
            .into_bytes();
        let o = open(&[
            (s("hidden.txt"), text.clone()),
            (s("meta.txt"), meta.clone()),
        ])
        .unwrap();
        assert_eq!(o.pack.values[0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);
        assert_eq!(o.pack.meta, [(s("model"), s("toy"))]);
        assert!(
            o.what.contains("Trace library") && o.what.contains("meta.txt"),
            "{}",
            o.what
        );
        // Its browser form, opened again: the same pack.
        let rtb = o.pack.encode().unwrap();
        let back = open(&[(s("mine.rtb"), rtb)]).unwrap();
        assert_eq!(back.pack, o.pack);
        let err = |files: &[(String, Vec<u8>)]| open(files).err().unwrap();
        assert!(err(&[(s("meta.json"), b"{}".to_vec())]).contains("ret trace to-browser"));
        assert!(err(&[(s("x.txt"), b"hello".to_vec())]).contains("not a trace file"));
        assert!(err(&[(s("meta.txt"), meta.clone())]).contains("choose a trace"));
        assert!(
            err(&[(s("a.txt"), text.clone()), (s("b.txt"), text.clone())])
                .contains("one trace at a time")
        );
        let damaged = b"ret-trace-array 1\nname x\nshape 2 2\ndata\n1 2 3\n".to_vec();
        assert!(err(&[(s("x.txt"), damaged)]).contains("x.txt: "));
        assert!(
            err(&[(s("t.rtb"), b"ret-trace-browser 1\n\x01".to_vec())])
                .contains("t.rtb: truncated")
        );
    }

    #[test]
    fn the_gas_fixture_opens_in_text_form() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gas");
        let f = |n: &str| (s(n), std::fs::read(dir.join(n)).unwrap());
        let o = open(&[f("hidden.txt"), f("meta.txt")]).unwrap();
        assert_eq!(
            (o.pack.entries.len(), o.pack.entries[0].length, o.pack.dim),
            (20, 30, 24)
        );
        assert!(
            o.pack
                .meta
                .iter()
                .any(|(k, v)| k == "system" && v == "systems/gas")
        );
        assert_eq!(basis(&o.pack).components[0].len(), 24);
    }

    #[test]
    fn a_trajectory_saved_in_text_form_opens_as_itself() {
        let p = Pack {
            meta: vec![(s("model"), s("toy")), (s("trajectories"), s("2"))],
            dtype: Dtype::F32,
            dim: 2,
            layer: s("z"),
            entries: vec![Entry {
                id: 7,
                length: 3,
                source: Some(s("story")),
                token_ids: Some(vec![0, 5, 6]),
                boundaries: Some(vec![1]),
                tokens: None,
            }],
            values: vec![vec![0.1, -2.0, 3.25, 1e-7, 5.0, 6.0]],
        };
        let (text, meta) = save_text(&p, 0, "macrostates", "toy.rtb").unwrap();
        let o = open(&[
            (s("macrostates.txt"), text.into_bytes()),
            (s("meta.txt"), meta.into_bytes()),
        ])
        .unwrap();
        assert_eq!(o.pack.values, p.values, "f32 values come back exactly");
        let m = |k: &str| {
            o.pack
                .meta
                .iter()
                .find(|(a, _)| a == k)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(
            m("taken_from").as_deref(),
            Some("toy.rtb, trajectory 7 (story)")
        );
        assert_eq!(m("trajectories").as_deref(), Some("1"));
        assert_eq!(m("from_model").as_deref(), Some("toy"));
        assert_eq!(m("token_ids").as_deref(), Some("0 5 6"));
        assert_eq!(m("boundaries").as_deref(), Some("1"));
    }
}
