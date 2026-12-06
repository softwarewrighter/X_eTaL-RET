//! The sweep's probe with the ridge chosen on validation
//! (`sweep::probe`) against Tier A's `cl:p_robeChosen` (fixtures/probes.xtl):
//! on the first experiment's gas and chain, for the raw states, a random
//! projection and the quadratic reference, every target, the chosen
//! ridge is Tier A's and every ridge's validation and test R^2 agree to
//! 1e-9 (largest difference over largest magnitude, the tolerance of
//! tests/parity.rs). In 7 of the 21 probes the ridge best on test data
//! is not the one chosen, so a choice made on test data fails here.
use std::path::Path;

use ret_model::sweep;
use ret_model::systems::{Reference, Stack, apply, random_projection};
use ret_model::xetal;
use ret_trace::{Array, Trace};

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn read(path: &str) -> Array {
    ret_trace::text::read(&root().join(path)).unwrap()
}

/// A trace's hidden states and the named targets.
fn system(dir: &str, names: &[&str]) -> (Stack, Vec<Stack>) {
    let t = Trace::read_text(&root().join(dir)).unwrap();
    let targets = names
        .iter()
        .map(|n| Stack::from_array(t.array(n).unwrap()).unwrap())
        .collect();
    (Stack::from_array(&t.hidden).unwrap(), targets)
}

/// Every probe of fixtures/probes.xtl, in its order: per system, per
/// representation, per target.
fn probes() -> Vec<(String, Stack, Stack)> {
    let (gas, mut gt) = system("fixtures/gas", &["temperature", "momentum", "wall_impulse"]);
    gt.push(Stack::from_array(&read("fixtures/scores/gas/density.txt")).unwrap());
    let (chain, ct) = system("fixtures/chain", &["mode_energies"]);
    let total = Stack::from_array(&read("fixtures/probes/chain_total.txt")).unwrap();
    let x1 = chain.map_rows(1, |r, o| o.push(r[0]));
    let ct = vec![ct[0].clone(), total, x1];
    let gas_reps = [
        ("gas raw", gas.clone()),
        (
            "gas random projection",
            apply(&random_projection(24, 8, 5).unwrap(), &gas),
        ),
        ("gas squares", Reference::Squares.apply(&gas)),
    ];
    let chain_reps = [
        ("chain raw", chain.clone()),
        (
            "chain random projection",
            apply(&random_projection(8, 4, 5).unwrap(), &chain),
        ),
        ("chain products", Reference::Products.apply(&chain)),
    ];
    let mut out = Vec::new();
    for (reps, targets) in [(&gas_reps, &gt), (&chain_reps, &ct)] {
        for (name, r) in reps.iter() {
            for (i, y) in targets.iter().enumerate() {
                out.push((format!("{name}, target {}", i + 1), r.clone(), y.clone()));
            }
        }
    }
    out
}

fn close(got: f64, want: f64, scale: f64) -> bool {
    (got - want).abs() <= 1e-9 * scale.max(1e-300)
}

#[test]
fn the_chosen_ridge_and_every_score_are_tier_a_s() {
    let ridges = [1e-6, 1e-4, 1e-2, 1.0, 100.0];
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let chosen = read("fixtures/probes/chosen.txt");
    let grid = read("fixtures/probes/grid.txt");
    let all = probes();
    assert_eq!(all.len(), 21);
    let scale = grid.data.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let mut worst = 0.0f64;
    let mut test_best_differs = 0;
    for (i, (name, r, y)) in all.iter().enumerate() {
        let p = sweep::probe(&ridges, (r, y), (&tr, &va, &te)).unwrap();
        let want = &chosen.data[i * 3..i * 3 + 3];
        assert_eq!(p.ridge, want[0], "{name}: the chosen ridge");
        for (j, g) in p.grid.iter().enumerate() {
            let w = &grid.data[(i * 5 + j) * 2..(i * 5 + j) * 2 + 2];
            for (got, want) in [(g.validation, w[0]), (g.test, w[1])] {
                assert!(
                    close(got, want, scale),
                    "{name}, ridge {}: {got} against {want}",
                    g.ridge
                );
                worst = worst.max((got - want).abs() / scale);
            }
        }
        assert!(
            close(p.validation, want[1], scale) && close(p.test, want[2], scale),
            "{name}"
        );
        let test_best = p
            .grid
            .iter()
            .fold(p.grid[0], |b, g| if g.test > b.test { *g } else { b });
        if test_best.ridge != p.ridge {
            test_best_differs += 1;
        }
    }
    println!(
        "largest difference {worst:.1e}; test-best ridge not chosen in {test_best_differs} of 21"
    );
    assert!(
        test_best_differs > 0,
        "no probe where the choice on test data would differ"
    );
}
