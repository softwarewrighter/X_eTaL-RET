//! `ret systems` end to end: on the gas that experiments/gas/main.xtl
//! runs (fixtures/gas, with the density fixtures/scores.xtl wrote), the
//! table it prints is the one Tier A recorded
//! (experiments/gas/baselines/main.out), line for line; its JSON keeps
//! the unrounded scores; a target that is not in the trace is an error.
use std::path::{Path, PathBuf};
use std::process::Command;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// fixtures/gas's hidden states, targets and metadata, with the density.
fn gas(dir: &Path) {
    for f in ["meta", "hidden", "temperature", "momentum", "wall_impulse"] {
        let name = format!("{f}.txt");
        std::fs::copy(root().join("fixtures/gas").join(&name), dir.join(&name)).unwrap();
    }
    std::fs::copy(
        root().join("fixtures/scores/gas/density.txt"),
        dir.join("density.txt"),
    )
    .unwrap();
}

#[test]
fn the_table_is_tier_a_s() {
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let json = d.path().join("scores.json");
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature,momentum,wall_impulse,density",
        "--device",
        "cpu",
        "--out",
        json.to_str().unwrap(),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = String::from_utf8(o.stdout).unwrap();
    let want = std::fs::read_to_string(root().join("experiments/gas/baselines/main.out")).unwrap();
    // Tier A's lines from the RET row on (its first lines say what it ran).
    let rows: Vec<&str> = want
        .lines()
        .skip_while(|l| !l.starts_with("RET ("))
        .collect();
    let got_rows: Vec<&str> = got
        .lines()
        .skip_while(|l| !l.starts_with("RET ("))
        .collect();
    assert_eq!(got_rows, rows);
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let first = v["rows"][0]["scores"][0].as_f64().unwrap();
    assert!((first - 0.8665384629692721).abs() < 1e-9, "{first}");
    assert_eq!(v["split"]["test"], serde_json::json!([2, 6, 15, 20]));
}

#[test]
fn a_missing_target_is_an_error() {
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "pressure",
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("pressure"));
}

#[test]
fn the_chain_preset_gives_tier_a_s_columns() {
    // fixtures/chain has the mode energies, not the total energy or the
    // displacement experiments/chain/main.xtl also probes: its columns
    // 1 to 3 and 6 to 7 are this run's 1 to 5.
    let chain = root().join("fixtures/chain");
    let o = ret(&[
        "systems",
        chain.to_str().unwrap(),
        "--preset",
        "chain",
        "--targets",
        "mode_energies",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = String::from_utf8(o.stdout).unwrap();
    let want =
        std::fs::read_to_string(root().join("experiments/chain/baselines/main.out")).unwrap();
    let rows = |t: &str| -> Vec<(String, Vec<String>)> {
        t.lines()
            .skip_while(|l| !l.starts_with("RET ("))
            .map(|l| {
                let (name, v) = l.split_at(23);
                (name.to_string(), v.split(' ').map(str::to_string).collect())
            })
            .collect()
    };
    let (g, w) = (rows(&got), rows(&want));
    assert_eq!(g.len(), 7);
    for ((gn, gv), (wn, wv)) in g.iter().zip(&w) {
        assert_eq!(gn, wn);
        let keep: Vec<&String> = [0, 1, 2, 5, 6].iter().map(|&i| &wv[i]).collect();
        assert_eq!(gv.iter().collect::<Vec<_>>(), keep, "{gn}");
    }
}
