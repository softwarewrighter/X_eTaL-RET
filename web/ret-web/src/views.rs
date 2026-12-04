//! The explorer's views of one representation of a story: the paper's
//! similarity matrix (median-centered cosines, scene starts drawn), the
//! story's path in a 2-D PCA (the published basis, site/data/pca.json),
//! the tokens-by-dimensions heatmap of its values, and its boundary
//! contrast. The numbers come from crates/ret-views, the code the native
//! tools run (tested there against the recorded results); this module
//! only draws them, on canvases that report where they are pointed at.

use std::rc::Rc;

use ret_pack::Pack;
use ret_views::boundary::{contrast, similarity, unit_rows};
use ret_views::{Basis, diverging, rows, scale};

/// The responses' colors in the compare view: the one shown, the other.
pub const PAIR: [&str; 2] = ["#6f42c1", "#e8590c"];
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};
use yew::prelude::*;

/// Scene colors (as the JavaScript explorer this one replaced drew them).
pub const SCENE: [&str; 4] = ["#2f81f7", "#d1242f", "#1a7f37", "#bf8700"];

/// A trace as the explorer holds it: the pack, and per story its
/// boundary contrast and its path in the representation's PCA plane
/// (the BOS dropped, as the metric drops it).
pub struct Loaded {
    pub pack: Pack,
    pub contrast: Vec<f64>,
    pub points: Vec<Vec<[f64; 2]>>,
}

impl Loaded {
    pub fn new(pack: Pack, basis: Option<&Basis>) -> Loaded {
        let (mut c, mut pts) = (Vec::new(), Vec::new());
        for (i, e) in pack.entries.iter().enumerate() {
            let rs = rows(&pack.values[i], pack.dim, pack.offset(i) == 1);
            let starts = e.boundaries.clone().unwrap_or_else(|| vec![0]);
            c.push(contrast(&similarity(&rs), &starts).contrast);
            pts.push(
                basis
                    .map(|b| b.project(&unit_rows(&rs)))
                    .unwrap_or_default(),
            );
        }
        Loaded {
            pack,
            contrast: c,
            points: pts,
        }
    }

    /// The mean contrast over the set's stories.
    pub fn mean_contrast(&self) -> f64 {
        self.contrast.iter().sum::<f64>() / self.contrast.len().max(1) as f64
    }

    /// The similarity matrix of story `i`'s rows after the BOS.
    pub fn similarity(&self, i: usize) -> Vec<Vec<f64>> {
        let p = &self.pack;
        similarity(&rows(&p.values[i], p.dim, p.offset(i) == 1))
    }
}

pub type Draw = Rc<dyn Fn(&CanvasRenderingContext2d)>;

#[derive(Properties)]
pub struct CanvasProps {
    pub width: u32,
    pub height: u32,
    pub draw: Draw,
    /// Where the pointer is, as fractions of the width and height.
    #[prop_or_default]
    pub onpick: Option<Callback<(f64, f64)>>,
    pub label: AttrValue,
    #[prop_or_default]
    pub class: Classes,
}

impl PartialEq for CanvasProps {
    fn eq(&self, _: &Self) -> bool {
        false
    }
}

/// A canvas redrawn on every render.
#[function_component(Canvas)]
pub fn canvas(p: &CanvasProps) -> Html {
    let node = use_node_ref();
    {
        let (node, draw) = (node.clone(), p.draw.clone());
        use_effect(move || {
            if let Some(c) = node.cast::<HtmlCanvasElement>()
                && let Ok(Some(ctx)) = c.get_context("2d")
            {
                let ctx: CanvasRenderingContext2d = ctx.unchecked_into();
                ctx.clear_rect(0.0, 0.0, c.width() as f64, c.height() as f64);
                draw(&ctx);
            }
        });
    }
    let pick = p.onpick.clone().map(|cb| {
        let node = node.clone();
        Callback::from(move |e: MouseEvent| {
            if let Some(c) = node.cast::<HtmlCanvasElement>() {
                let r = c.get_bounding_client_rect();
                cb.emit((
                    (e.client_x() as f64 - r.left()) / r.width(),
                    (e.client_y() as f64 - r.top()) / r.height(),
                ));
            }
        })
    });
    html! {
        <canvas ref={node} width={p.width.to_string()} height={p.height.to_string()} class={p.class.clone()}
            onmousemove={pick.clone()} onclick={pick} role="img" aria-label={p.label.clone()}/>
    }
}

/// Cells (`rows` by `cols`, row-major RGB) drawn as blocks of `kx` by
/// `ky` pixels.
fn cells(ctx: &CanvasRenderingContext2d, rgb: &[[u8; 3]], cols: usize, kx: usize, ky: usize) {
    let r = rgb.len() / cols.max(1);
    let (w, h) = (cols * kx, r * ky);
    let mut px = vec![255u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let c = rgb[(y / ky) * cols + x / kx];
            let o = (y * w + x) * 4;
            px[o..o + 3].copy_from_slice(&c);
        }
    }
    if let Ok(img) = ImageData::new_with_u8_clamped_array_and_sh(Clamped(&px), w as u32, h as u32) {
        let _ = ctx.put_image_data(&img, 0.0, 0.0);
    }
}

/// The block size that makes `n` cells about `target` pixels.
pub fn block(n: usize, target: usize) -> usize {
    (target / n.max(1)).max(1)
}

/// The similarity matrix of `n` steps, scene starts at `starts`, the
/// cursor's row and column outlined (`hot`, a row of the matrix).
pub fn draw_similarity(
    sim: Rc<Vec<Vec<f64>>>,
    starts: Vec<usize>,
    hot: Option<usize>,
) -> (u32, Draw) {
    let n = sim.len();
    let k = block(n, 360);
    let size = (n * k) as u32;
    let draw: Draw = Rc::new(move |ctx| {
        let rgb: Vec<[u8; 3]> = sim.iter().flatten().map(|&v| diverging(v)).collect();
        cells(ctx, &rgb, n, k, k);
        ctx.set_stroke_style_str("#000");
        ctx.set_line_width(1.0);
        for &b in starts.iter().filter(|&&b| b > 0) {
            let x = (b * k) as f64;
            ctx.begin_path();
            ctx.move_to(x, 0.0);
            ctx.line_to(x, size as f64);
            ctx.move_to(0.0, x);
            ctx.line_to(size as f64, x);
            ctx.stroke();
        }
        if let Some(h) = hot.filter(|&h| h < n) {
            ctx.set_stroke_style_str("#bf8700");
            ctx.set_line_width(2.0);
            let y = (h * k) as f64;
            ctx.stroke_rect(0.0, y, size as f64, k as f64);
            ctx.stroke_rect(y, 0.0, k as f64, size as f64);
        }
    });
    (size, draw)
}

/// The values of every step (`dim` each) as a heatmap, steps down,
/// dimensions across, each divided by the story's 99th-percentile
/// magnitude; the cursor's step outlined.
pub fn draw_values(values: Rc<Vec<f32>>, dim: usize, hot: usize) -> (u32, u32, Draw) {
    let steps = values.len() / dim.max(1);
    let (kx, ky) = (block(dim, 760), block(steps, 420));
    let (w, h) = ((dim * kx) as u32, (steps * ky) as u32);
    let draw: Draw = Rc::new(move |ctx| {
        let v: Vec<f64> = values.iter().map(|&x| x as f64).collect();
        let s = scale(&v);
        let rgb: Vec<[u8; 3]> = v.iter().map(|&x| diverging(x / s)).collect();
        cells(ctx, &rgb, dim, kx, ky);
        ctx.set_stroke_style_str("#bf8700");
        ctx.set_line_width(2.0);
        ctx.stroke_rect(0.0, (hot * ky) as f64, w as f64, ky as f64);
    });
    (w, h, draw)
}

/// Two trajectories' cross-similarity (`cross[a][b]`: rows one, columns
/// the other), segment starts of each drawn (`ra`, `rb`, relative to the
/// matrix), the cursor's row outlined.
pub fn draw_cross(
    cross: Rc<Vec<Vec<f64>>>,
    ra: Vec<usize>,
    rb: Vec<usize>,
    hot: Option<usize>,
) -> (u32, u32, Draw) {
    let (n, m) = (cross.len(), cross.first().map_or(0, Vec::len));
    let k = block(n.max(m), 360);
    let (w, h) = ((m * k) as u32, (n * k) as u32);
    let draw: Draw = Rc::new(move |ctx| {
        let rgb: Vec<[u8; 3]> = cross.iter().flatten().map(|&v| diverging(v)).collect();
        cells(ctx, &rgb, m, k, k);
        ctx.set_stroke_style_str("#000");
        ctx.set_line_width(1.0);
        for &b in ra.iter().filter(|&&b| b > 0 && b < n) {
            let y = (b * k) as f64;
            ctx.begin_path();
            ctx.move_to(0.0, y);
            ctx.line_to(w as f64, y);
            ctx.stroke();
        }
        for &b in rb.iter().filter(|&&b| b > 0 && b < m) {
            let x = (b * k) as f64;
            ctx.begin_path();
            ctx.move_to(x, 0.0);
            ctx.line_to(x, h as f64);
            ctx.stroke();
        }
        if let Some(r) = hot.filter(|&r| r < n) {
            ctx.set_stroke_style_str("#bf8700");
            ctx.set_line_width(2.0);
            ctx.stroke_rect(0.0, (r * k) as f64, w as f64, k as f64);
        }
    });
    (w, h, draw)
}

/// Two paths in one plane, each in its own color, the first's cursor
/// point larger.
pub fn draw_two_paths(
    b: [f64; 4],
    pa: Rc<Vec<[f64; 2]>>,
    pb: Rc<Vec<[f64; 2]>>,
    colors: [&'static str; 2],
    hot: Option<usize>,
) -> Draw {
    let one = |pts: Rc<Vec<[f64; 2]>>, c: &'static str, hot: Option<usize>| {
        draw_path(b, pts.clone(), Rc::new(vec![c.to_string(); pts.len()]), hot)
    };
    let (da, db) = (one(pa, colors[0], hot), one(pb, colors[1], None));
    Rc::new(move |ctx| {
        db(ctx);
        da(ctx);
    })
}

/// A strip of one cell per step colored by `colors`, `hot` outlined.
pub fn draw_strip(colors: Vec<String>, hot: Option<usize>) -> (u32, u32, Draw) {
    let n = colors.len();
    let k = block(n, 760);
    let (w, h) = ((n * k) as u32, 18u32);
    let draw: Draw = Rc::new(move |ctx| {
        for (i, c) in colors.iter().enumerate() {
            ctx.set_fill_style_str(c);
            ctx.fill_rect((i * k) as f64, 0.0, k as f64, h as f64);
        }
        if let Some(t) = hot.filter(|&t| t < n) {
            ctx.set_stroke_style_str("#000");
            ctx.set_line_width(2.0);
            ctx.stroke_rect((t * k) as f64, 0.0, k as f64, h as f64);
        }
    });
    (w, h, draw)
}

/// The plane's bounds over `all` points (every story of both sets).
pub fn bounds<'a>(all: impl Iterator<Item = &'a [f64; 2]>) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in all {
        b = [
            b[0].min(p[0]),
            b[1].max(p[0]),
            b[2].min(p[1]),
            b[3].max(p[1]),
        ];
    }
    b
}

pub const PLANE: f64 = 360.0;

/// A point's place on the PCA canvas.
pub fn place(b: [f64; 4], p: [f64; 2]) -> (f64, f64) {
    let (dx, dy) = ((b[1] - b[0]).max(1e-12), (b[3] - b[2]).max(1e-12));
    (
        16.0 + (p[0] - b[0]) / dx * (PLANE - 32.0),
        PLANE - 16.0 - (p[1] - b[2]) / dy * (PLANE - 32.0),
    )
}

/// The story's path in the plane, joined in order; each point colored
/// by `colors` (its scene or phase); the cursor's point larger.
pub fn draw_path(
    b: [f64; 4],
    pts: Rc<Vec<[f64; 2]>>,
    colors: Rc<Vec<String>>,
    hot: Option<usize>,
) -> Draw {
    Rc::new(move |ctx| {
        ctx.set_stroke_style_str("#c9ced4");
        ctx.set_line_width(1.0);
        ctx.begin_path();
        for (k, &p) in pts.iter().enumerate() {
            let (x, y) = place(b, p);
            if k == 0 {
                ctx.move_to(x, y);
            } else {
                ctx.line_to(x, y);
            }
        }
        ctx.stroke();
        for (k, &p) in pts.iter().enumerate() {
            let (x, y) = place(b, p);
            ctx.set_fill_style_str(colors.get(k).map_or("#57606a", String::as_str));
            ctx.begin_path();
            let r = if Some(k) == hot { 7.0 } else { 3.0 };
            let _ = ctx.arc(x, y, r, 0.0, std::f64::consts::TAU);
            ctx.fill();
            if Some(k) == hot {
                ctx.set_stroke_style_str("#000");
                ctx.stroke();
            }
        }
    })
}

/// The point of `pts` nearest the pointer (fractions of the canvas),
/// within 20 pixels.
pub fn nearest(b: [f64; 4], pts: &[[f64; 2]], f: (f64, f64)) -> Option<usize> {
    let (mx, my) = (f.0 * PLANE, f.1 * PLANE);
    pts.iter()
        .enumerate()
        .map(|(k, &p)| {
            let (x, y) = place(b, p);
            (k, (x - mx).powi(2) + (y - my).powi(2))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|&(_, d)| d < 400.0)
        .map(|(k, _)| k)
}

/// The rollout image of story `id` of set `set` (scripts/rollout_images.py,
/// drawn from runs/rollout/).
pub fn rollout_image(set: &str, id: usize) -> String {
    format!("../images/rollout/{set}-{id}.svg")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollout_images_by_set_and_story() {
        assert_eq!(
            rollout_image("planted-scenes", 3),
            "../images/rollout/planted-scenes-3.svg"
        );
    }

    #[test]
    fn the_plane() {
        let b = bounds([[0.0, 0.0], [1.0, 2.0]].iter());
        assert_eq!(b, [0.0, 1.0, 0.0, 2.0]);
        assert_eq!(place(b, [0.0, 0.0]), (16.0, PLANE - 16.0));
        assert_eq!(place(b, [1.0, 2.0]), (PLANE - 16.0, 16.0));
        let pts = [[0.0, 0.0], [1.0, 2.0]];
        assert_eq!(nearest(b, &pts, (0.96, 0.04)), Some(1));
        assert_eq!(nearest(b, &pts, (0.5, 0.5)), None);
    }

    #[test]
    fn blocks() {
        assert_eq!(block(100, 360), 3);
        assert_eq!(block(768, 760), 1);
        assert_eq!(block(0, 10), 10);
    }
}
