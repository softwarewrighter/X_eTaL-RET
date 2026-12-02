//! Streaming native traces: trajectories of different lengths written
//! one at a time across shards and read back one at a time, the index's
//! extra fields kept, bad input refused.
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine};
use ret_trace::stream::{Reader, ShardWriter};

fn traj(t: usize, d: usize, seed: f32) -> Vec<f32> {
    (0..t * d).map(|i| seed + i as f32 * 0.25 - 3.0).collect()
}

#[test]
fn ragged_trajectories_round_trip_across_shards() {
    for (dtype, eps) in [(Dtype::F32, 0.0), (Dtype::F16, 1e-3), (Dtype::F64, 0.0)] {
        let dir = tempfile::tempdir().unwrap();
        let mut w = ShardWriter::new(dir.path(), "6", dtype, 64).unwrap();
        let lengths = [3, 5, 2, 7];
        for (k, &t) in lengths.iter().enumerate() {
            let line = IndexLine {
                source: Some(format!("doc {k}")),
                token_ids: Some((0..t as u32).collect()),
                boundaries: Some(vec![0, 1]),
                ..Default::default()
            };
            w.push(&traj(t, 4, k as f32), t, 4, line).unwrap();
        }
        let index = w
            .finish(&Meta(vec![("model".into(), "test".into())]))
            .unwrap();
        assert!(
            index
                .iter()
                .map(|l| &l.shard)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                > 1,
            "{dtype:?}: one shard"
        );
        let mut r = Reader::open(dir.path()).unwrap();
        assert_eq!(r.meta().get("model"), Some("test"));
        assert_eq!(
            r.meta().get("dtype"),
            Some(format!("{dtype:?}").to_lowercase().as_str())
        );
        for (k, &t) in lengths.iter().enumerate() {
            let line = r.index()[k].clone();
            assert_eq!(
                (line.id, line.length, line.tensor.as_str()),
                (k + 1, t, format!("traj.{}.layer.6", k + 1).as_str())
            );
            assert_eq!(line.source.as_deref(), Some(format!("doc {k}").as_str()));
            assert_eq!(line.token_ids.as_ref().map(Vec::len), Some(t));
            let a = r.trajectory(k).unwrap();
            assert_eq!(a.shape, vec![t, 4]);
            let want = traj(t, 4, k as f32);
            let worst = a
                .data
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - *y as f64).abs() / (*y as f64).abs().max(1.0))
                .fold(0.0, f64::max);
            assert!(worst <= eps, "{dtype:?}: {worst}");
        }
        assert!(r.trajectory(9).is_err());
    }
}

#[test]
fn bad_trajectories_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = ShardWriter::new(dir.path(), "6", Dtype::F32, 1 << 20).unwrap();
    assert!(
        w.push(&[1.0, 2.0, 3.0], 2, 2, IndexLine::default())
            .unwrap_err()
            .to_string()
            .contains("needs 4 values")
    );
    assert!(
        w.push(&[1.0, f32::NAN], 1, 2, IndexLine::default())
            .unwrap_err()
            .to_string()
            .contains("not finite")
    );
    assert!(Reader::open(dir.path()).is_err());
}
