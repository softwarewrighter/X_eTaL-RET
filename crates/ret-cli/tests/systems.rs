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

/// The lines after "columns: rollout" in a Tier A rollouts program's
/// output, or after the same header in `ret systems --horizons`'s.
fn curve_rows(t: &str) -> Vec<String> {
    t.lines()
        .skip_while(|l| !l.starts_with("columns: rollout"))
        .skip(1)
        .map(str::to_string)
        .collect()
}

#[test]
fn the_long_rollouts_are_tier_a_s() {
    // experiments/gas/rollouts.xtl: every representation's predictor
    // rolled 1 to 29 steps beside no change, and the horizons where it
    // falls below no change and below 0, line for line.
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature,momentum,wall_impulse,density",
        "--horizons",
        "29",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = String::from_utf8(o.stdout).unwrap();
    let want =
        std::fs::read_to_string(root().join("experiments/gas/baselines/rollouts.out")).unwrap();
    assert_eq!(curve_rows(&want).len(), 7);
    assert_eq!(curve_rows(&got), curve_rows(&want));
    // The score table is printed before them, unchanged.
    let main = std::fs::read_to_string(root().join("experiments/gas/baselines/main.out")).unwrap();
    let table = |t: &str| -> Vec<String> {
        t.lines()
            .skip_while(|l| !l.starts_with("RET ("))
            .take(7)
            .map(str::to_string)
            .collect()
    };
    assert_eq!(table(&got), table(&main));
}

#[test]
fn the_chain_s_long_rollouts_are_tier_a_s() {
    let chain = root().join("fixtures/chain");
    let o = ret(&[
        "systems",
        chain.to_str().unwrap(),
        "--preset",
        "chain",
        "--targets",
        "mode_energies",
        "--horizons",
        "39",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = String::from_utf8(o.stdout).unwrap();
    let want =
        std::fs::read_to_string(root().join("experiments/chain/baselines/rollouts.out")).unwrap();
    assert_eq!(curve_rows(&want).len(), 7);
    assert_eq!(curve_rows(&got), curve_rows(&want));
}

#[test]
fn a_horizon_as_long_as_the_trajectories_is_an_error() {
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature",
        "--horizons",
        "30",
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("30"));
}

/// The dynamics lines: from the columns line on.
fn geometry_rows(text: &str) -> Vec<String> {
    text.lines()
        .skip_while(|l| !l.starts_with("columns: spectral radius"))
        .map(str::to_string)
        .collect()
}

#[test]
fn the_dynamics_are_tier_a_s() {
    // experiments/gas/field.xtl: every representation's predictor's
    // Jacobian at 24 test states, its field along the test trajectories
    // and its fixed points by Newton's method, line for line.
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature,momentum,wall_impulse,density",
        "--geometry",
        "24",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = geometry_rows(&String::from_utf8(o.stdout).unwrap());
    let want = geometry_rows(
        &std::fs::read_to_string(root().join("experiments/gas/baselines/field.out")).unwrap(),
    );
    assert_eq!(want.len(), 8);
    assert_eq!(got, want);
}

#[test]
fn the_chain_s_dynamics_and_propagator_are_tier_a_s() {
    // experiments/chain/field.xtl, and the raw states' Jacobian against
    // the chain's propagator.
    let o = ret(&[
        "systems",
        root().join("fixtures/chain").to_str().unwrap(),
        "--preset",
        "chain",
        "--targets",
        "mode_energies",
        "--geometry",
        "24",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = geometry_rows(&String::from_utf8(o.stdout).unwrap());
    let want = geometry_rows(
        &std::fs::read_to_string(root().join("experiments/chain/baselines/field.out")).unwrap(),
    );
    assert_eq!(want.len(), 10);
    assert_eq!(got, want);
}

/// The nearby-rollout lines: from their columns line on.
fn divergence_rows(text: &str) -> Vec<String> {
    text.lines()
        .skip_while(|l| !l.starts_with("columns: per-step exponents"))
        .map(str::to_string)
        .collect()
}

#[test]
fn nearby_rollouts_and_returns_are_tier_a_s() {
    // experiments/gas/divergence.xtl: every representation's predictor's
    // perturbation exponents from 24 test states and its returns, line
    // for line.
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature,momentum,wall_impulse,density",
        "--divergence",
        "24",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = divergence_rows(&String::from_utf8(o.stdout).unwrap());
    let want = divergence_rows(
        &std::fs::read_to_string(root().join("experiments/gas/baselines/divergence.out")).unwrap(),
    );
    assert_eq!(want.len(), 8);
    assert_eq!(got, want);
}

#[test]
fn the_chain_s_nearby_rollouts_and_its_own_exponents_are_tier_a_s() {
    // experiments/chain/divergence.xtl, and the propagator's largest
    // exponents.
    let o = ret(&[
        "systems",
        root().join("fixtures/chain").to_str().unwrap(),
        "--preset",
        "chain",
        "--targets",
        "mode_energies",
        "--divergence",
        "24",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = divergence_rows(&String::from_utf8(o.stdout).unwrap());
    let want = divergence_rows(
        &std::fs::read_to_string(root().join("experiments/chain/baselines/divergence.out"))
            .unwrap(),
    );
    assert_eq!(want.len(), 9);
    assert_eq!(got, want);
}

/// The dimension lines: from the columns line on.
fn dimension_rows(t: &str) -> Vec<String> {
    t.lines()
        .skip_while(|l| !l.starts_with("columns: over all"))
        .map(str::to_string)
        .collect()
}

#[test]
fn the_dimension_of_each_representation_is_tier_a_s() {
    // experiments/gas/dimension.xtl: every representation's
    // participation ratio and TwoNN over all 20 trajectories.
    let d = tempfile::tempdir().unwrap();
    gas(d.path());
    let o = ret(&[
        "systems",
        d.path().to_str().unwrap(),
        "--targets",
        "temperature,momentum,wall_impulse,density",
        "--dimension",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = dimension_rows(&String::from_utf8(o.stdout).unwrap());
    let want = dimension_rows(
        &std::fs::read_to_string(root().join("experiments/gas/baselines/dimension.out")).unwrap(),
    );
    assert_eq!(want.len(), 8);
    assert_eq!(got, want);
}

#[test]
fn the_chain_s_dimension_is_tier_a_s() {
    // experiments/chain/dimension.xtl: the raw states near their 8.
    let o = ret(&[
        "systems",
        root().join("fixtures/chain").to_str().unwrap(),
        "--preset",
        "chain",
        "--targets",
        "mode_energies",
        "--dimension",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let got = dimension_rows(&String::from_utf8(o.stdout).unwrap());
    let want = dimension_rows(
        &std::fs::read_to_string(root().join("experiments/chain/baselines/dimension.out")).unwrap(),
    );
    assert_eq!(want.len(), 8);
    assert_eq!(got, want);
}
