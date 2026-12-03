//! What the explorer selects: a span of steps around the cursor, and the
//! scene a step belongs to. Plain functions, tested natively.

use ret_pack::Pack;

/// The steps an expression sees, relative to the cursor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Span {
    /// The cursor's step alone.
    Token,
    /// Every step of the cursor's scene.
    Scene,
    /// From the story's start to the cursor.
    UpTo,
    /// The whole story.
    Story,
}

impl Span {
    pub const ALL: [Span; 4] = [Span::Token, Span::Scene, Span::UpTo, Span::Story];

    pub fn label(self) -> &'static str {
        match self {
            Span::Token => "This token",
            Span::Scene => "Its scene",
            Span::UpTo => "Up to it",
            Span::Story => "The whole story",
        }
    }
}

/// The scene step `t` of story `i` is in: 0 before the first boundary
/// (a BOS), else the number of scene starts at or before it, less one.
pub fn scene_of(p: &Pack, i: usize, t: usize) -> usize {
    p.scene_starts(i)
        .iter()
        .filter(|&&s| s <= t)
        .count()
        .saturating_sub(1)
}

/// Steps `from..to` of story `i` that `span` takes around step `t`.
pub fn range(p: &Pack, i: usize, t: usize, span: Span) -> (usize, usize) {
    let n = p.entries[i].length;
    match span {
        Span::Token => (t, t + 1),
        Span::UpTo => (0, t + 1),
        Span::Story => (0, n),
        Span::Scene => {
            let starts = p.scene_starts(i);
            let from = starts.iter().rev().find(|&&s| s <= t).copied().unwrap_or(0);
            let to = starts.iter().find(|&&s| s > t).copied().unwrap_or(n);
            (from, to)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ret_pack::{Dtype, Entry};

    /// A story of 7 steps starting with BOS, scenes at 0, 2, 4 after it.
    fn pack() -> Pack {
        Pack {
            meta: vec![],
            dtype: Dtype::F32,
            dim: 1,
            layer: "z".into(),
            entries: vec![Entry {
                id: 1,
                length: 7,
                source: None,
                token_ids: Some(vec![0, 5, 6, 7, 8, 9, 10]),
                boundaries: Some(vec![0, 2, 4]),
                tokens: None,
            }],
            values: vec![(0..7).map(|x| x as f32).collect()],
        }
    }

    #[test]
    fn scenes_count_from_after_the_bos() {
        let p = pack();
        let scenes: Vec<usize> = (0..7).map(|t| scene_of(&p, 0, t)).collect();
        assert_eq!(scenes, [0, 0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn spans() {
        let p = pack();
        assert_eq!(range(&p, 0, 3, Span::Token), (3, 4));
        assert_eq!(range(&p, 0, 3, Span::Scene), (3, 5));
        assert_eq!(range(&p, 0, 6, Span::Scene), (5, 7));
        assert_eq!(range(&p, 0, 0, Span::Scene), (0, 1));
        assert_eq!(range(&p, 0, 3, Span::UpTo), (0, 4));
        assert_eq!(range(&p, 0, 3, Span::Story), (0, 7));
    }
}
