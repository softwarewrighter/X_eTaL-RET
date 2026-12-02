//! The native form: the fixtures converted from text to native and back
//! unchanged (exactly in f64, within the precision otherwise), shards,
//! macrostates tied to their model, and malformed files as errors.
use std::path::{Path, PathBuf};

use ret_trace::native::{self, Dtype};
use ret_trace::{Array, Trace};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn worst(a: &Array, b: &Array) -> f64 {
    assert_eq!((&a.name, &a.shape), (&b.name, &b.shape));
    a.data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| (x - y).abs() / x.abs().max(1e-3))
        .fold(0.0, f64::max)
}

#[test]
fn f64_round_trips_the_fixtures_exactly() {
    for name in ["gas", "chain"] {
        let t = Trace::read_text(&fixture(name)).unwrap();
        let dir = tempfile::tempdir().unwrap();
        native::write(dir.path(), &t, Dtype::F64, 1 << 30).unwrap();
        let back = native::read(dir.path()).unwrap();
        assert_eq!(back, t, "{name}");
        let text = tempfile::tempdir().unwrap();
        back.write_text(text.path()).unwrap();
        assert_eq!(
            Trace::read_text(text.path()).unwrap(),
            t,
            "{name} back to text"
        );
    }
}

#[test]
fn lower_precisions_round_within_their_epsilon() {
    let t = Trace::read_text(&fixture("gas")).unwrap();
    for (d, eps) in [(Dtype::F32, 1e-6), (Dtype::F16, 1e-3), (Dtype::BF16, 8e-3)] {
        let dir = tempfile::tempdir().unwrap();
        native::write(dir.path(), &t, d, 1 << 30).unwrap();
        let back = native::read(dir.path()).unwrap();
        let w = worst(&t.hidden, &back.hidden);
        assert!(w < eps, "{d:?}: {w}");
    }
}

#[test]
fn small_shards_split_and_read_back_the_same() {
    let t = Trace::read_text(&fixture("chain")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    native::write(dir.path(), &t, Dtype::F64, 6000).unwrap();
    let shards = std::fs::read_dir(dir.path())
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("hidden-")
        })
        .count();
    assert!(shards > 1, "{shards} shards");
    assert_eq!(native::read(dir.path()).unwrap(), t);
}

#[test]
fn macrostates_and_teacher_carry_the_models_hash() {
    let t = Trace::read_text(&fixture("gas")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    native::write(dir.path(), &t, Dtype::F64, 1 << 30).unwrap();
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    let model = names.iter().find(|n| n.starts_with("model-")).unwrap();
    let sha8 = &model["model-".len()..model.len() - ".safetensors".len()];
    assert_eq!(sha8.len(), 8);
    assert!(names.contains(&format!("teacher-{sha8}.safetensors")));
    assert!(names.contains(&format!("macrostates-{sha8}-00000.safetensors")));
}

#[test]
fn checkpoints_round_trip_and_need_a_model() {
    let t = Trace::read_text(&fixture("gas")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let step = dir.path().join("step-00003");
    let sha8 = native::write_checkpoint(&step, &t.models, Dtype::F64).unwrap();
    for m in &t.models {
        let back = native::read_model(&step.join(format!("{}-{sha8}.safetensors", m.dir))).unwrap();
        assert_eq!(back.dir, m.dir);
        let mut want = m.arrays.clone();
        want.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(back.arrays, want);
    }
    let teacher: Vec<_> = t
        .models
        .iter()
        .filter(|m| m.dir != "model")
        .cloned()
        .collect();
    assert!(native::write_checkpoint(&step, &teacher, Dtype::F64).is_err());
}

#[test]
fn damaged_native_traces_are_errors() {
    let t = Trace::read_text(&fixture("gas")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    native::write(dir.path(), &t, Dtype::F64, 1 << 30).unwrap();
    std::fs::write(
        dir.path().join("hidden-00000.safetensors"),
        b"not safetensors",
    )
    .unwrap();
    assert!(native::read(dir.path()).is_err());
    let dir = tempfile::tempdir().unwrap();
    native::write(dir.path(), &t, Dtype::F64, 1 << 30).unwrap();
    std::fs::write(dir.path().join("index.jsonl"), "{\"id\":1,\"shard\":\"hidden-00000.safetensors\",\"tensor\":\"traj.99.layer.0\",\"length\":30}\n").unwrap();
    assert!(
        native::read(dir.path())
            .unwrap_err()
            .to_string()
            .contains("traj.99")
    );
    std::fs::write(
        dir.path().join("meta.json"),
        "{\"format\": \"something else\"}",
    )
    .unwrap();
    assert!(
        native::read(dir.path())
            .unwrap_err()
            .to_string()
            .contains("ret-trace-native 1")
    );
    assert!(Dtype::parse("f8").is_err());
}
