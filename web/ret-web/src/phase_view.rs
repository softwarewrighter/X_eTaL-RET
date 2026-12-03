//! What the explorer shows of a story's phases: which states it uses and
//! how often, its transitions among them, and how often the state
//! changes where a scene starts against elsewhere. Plain functions,
//! tested natively.

/// Which phase a token is colored by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Cluster,
    Group,
    Off,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Cluster, Level::Group, Level::Off];

    pub fn label(self) -> &'static str {
        match self {
            Level::Cluster => "Clusters",
            Level::Group => "Groups",
            Level::Off => "Scenes only",
        }
    }
}

/// A story's states, in order of first use, with their step counts; the
/// transition counts among them (rows: from, columns: to, in the same
/// order); and of the steps after `first`, how many change state, split
/// by whether a scene starts there.
#[derive(Debug, PartialEq)]
pub struct Summary {
    pub used: Vec<(usize, usize)>,
    pub transitions: Vec<Vec<usize>>,
    pub at_starts: (usize, usize),
    pub elsewhere: (usize, usize),
}

/// The summary of `states` (one per step), scene starts `starts`, counted
/// from step `first` (after a BOS).
pub fn summarize(states: &[usize], starts: &[usize], first: usize) -> Summary {
    let mut used: Vec<(usize, usize)> = Vec::new();
    for &s in states {
        match used.iter_mut().find(|u| u.0 == s) {
            Some(u) => u.1 += 1,
            None => used.push((s, 1)),
        }
    }
    let at = |s: usize| used.iter().position(|u| u.0 == s).unwrap();
    let mut transitions = vec![vec![0; used.len()]; used.len()];
    for w in states.windows(2) {
        transitions[at(w[0])][at(w[1])] += 1;
    }
    let (mut at_starts, mut elsewhere) = ((0, 0), (0, 0));
    for t in first + 1..states.len() {
        let c = usize::from(states[t] != states[t - 1]);
        let k = if starts.contains(&t) {
            &mut at_starts
        } else {
            &mut elsewhere
        };
        k.0 += c;
        k.1 += 1;
    }
    Summary {
        used,
        transitions,
        at_starts,
        elsewhere,
    }
}

/// A light background for cluster `c` of 64 (golden-angle hues).
pub fn cluster_color(c: usize) -> String {
    format!("hsl({:.0}, 70%, 84%)", (c as f64 * 137.508) % 360.0)
}

/// A light background for group `g` (12 well-separated hues, then repeats).
pub fn group_color(g: usize) -> &'static str {
    const G: [&str; 12] = [
        "#cfe2ff", "#ffd8a8", "#c3fae8", "#ffc9c9", "#e5dbff", "#fff3bf", "#d3f9d8", "#fcc2d7",
        "#dee2e6", "#99e9f2", "#ffe066", "#b2f2bb",
    ];
    G[g % G.len()]
}

/// A strong color for cluster `c`: its hue, dark enough for a point.
pub fn cluster_ink(c: usize) -> String {
    format!("hsl({:.0}, 70%, 42%)", (c as f64 * 137.508) % 360.0)
}

/// A strong color for group `g` (the same hues as `group_color`).
pub fn group_ink(g: usize) -> &'static str {
    const G: [&str; 12] = [
        "#1c7ed6", "#e8590c", "#0ca678", "#e03131", "#7048e8", "#f08c00", "#2f9e44", "#d6336c",
        "#495057", "#1098ad", "#c99a00", "#37b24d",
    ];
    G[g % G.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_story_summarized() {
        // BOS, then scenes starting at 1 and 4.
        let s = summarize(&[7, 3, 3, 5, 9, 9, 3], &[1, 4], 1);
        assert_eq!(s.used, [(7, 1), (3, 3), (5, 1), (9, 2)]);
        // 7->3, 3->3, 3->5, 5->9, 9->9, 9->3.
        assert_eq!(s.transitions[1], [0, 1, 1, 0]);
        assert_eq!(s.transitions[3], [0, 1, 0, 1]);
        assert_eq!(s.transitions.iter().flatten().sum::<usize>(), 6);
        // Steps 2..7: step 4 starts a scene and changes; of 2, 3, 5, 6,
        // steps 3 and 6 change.
        assert_eq!(s.at_starts, (1, 1));
        assert_eq!(s.elsewhere, (2, 4));
    }

    #[test]
    fn colors_differ() {
        assert_ne!(cluster_color(0), cluster_color(1));
        assert_ne!(group_color(0), group_color(1));
        assert_eq!(group_color(12), group_color(0));
        assert_ne!(cluster_ink(3), cluster_color(3));
        assert_eq!(group_ink(13), group_ink(1));
    }
}
