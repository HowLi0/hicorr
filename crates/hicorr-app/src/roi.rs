//! The region a run measures.
//!
//! The ROI is a shape, not a rectangle. A rectangle is the shape a drag
//! produces most easily, but it is the wrong tool for the two cases a DIC user
//! actually meets: a circular specimen, and a hole, a glare patch or a clamp
//! edge that must be *excluded*. So there are four shapes -- rectangle,
//! ellipse, polygon, freehand -- and a ROI is a *list* of them, ANDed together.
//!
//! Everything here is in image pixels, corners in any order, and every
//! predicate answers "is this lattice point inside", because that is the only
//! question the run asks. Nothing rasterises a mask: the POI lattice is the
//! only set of points that exists, so testing lattice points against the shape
//! is exact where a mask bitmap would be an approximation of it.

use serde::{Deserialize, Serialize};

/// A rectangle in image pixels, corners in any order.
///
/// Kept as the *bounds* type as well as a shape: a polygon still needs a
/// bounding box to narrow the lattice before the per-point test runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoiRect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl RoiRect {
    pub fn normalized(self) -> RoiRect {
        RoiRect {
            x0: self.x0.min(self.x1),
            y0: self.y0.min(self.y1),
            x1: self.x0.max(self.x1),
            y1: self.y0.max(self.y1),
        }
    }

    /// The extent, never negative.
    pub fn size(self) -> (f32, f32) {
        let r = self.normalized();
        (r.x1 - r.x0, r.y1 - r.y0)
    }

    /// Whether this describes a region rather than a click.
    pub fn is_usable(self) -> bool {
        let (w, h) = self.size();
        w.is_finite() && h.is_finite() && w >= 1.0 && h >= 1.0
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        let r = self.normalized();
        x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1
    }

    /// The same rectangle, cut to an image of `dims`.
    ///
    /// `None` when nothing of it lands on the image. The emptiness test has to
    /// happen here and not be left to `is_usable`: a rectangle entirely past
    /// the right edge clips to `x0 > x1`, and `is_usable` normalises the corners
    /// before measuring, so it would call that a 60-pixel-wide box at the far
    /// corner.
    pub fn clipped(self, dims: (usize, usize)) -> Option<RoiRect> {
        let (w, h) = (dims.0 as f32, dims.1 as f32);
        let r = self.normalized();
        let x0 = r.x0.max(0.0);
        let y0 = r.y0.max(0.0);
        let x1 = r.x1.min(w - 1.0);
        let y1 = r.y1.min(h - 1.0);
        if x1 < x0 || y1 < y0 {
            return None;
        }
        let cut = RoiRect { x0, y0, x1, y1 };
        cut.is_usable().then_some(cut)
    }
}

/// The shape of a ROI, in image pixels.
///
/// `#[serde(tag = "kind")]` rather than a bare enum: the web view builds these
/// objects by hand, and a tag it can read makes the payload self-describing in
/// a log line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum RoiShape {
    /// Corners in any order.
    Rect { x0: f32, y0: f32, x1: f32, y1: f32 },
    /// Centre and semi-axes.
    Ellipse { cx: f32, cy: f32, rx: f32, ry: f32 },
    /// A closed polygon, implicitly closed from the last point to the first.
    /// Freehand is the same shape with many more points.
    Polygon { points: Vec<[f32; 2]> },
}

impl RoiShape {
    pub fn bounds(&self) -> RoiRect {
        match self {
            RoiShape::Rect { x0, y0, x1, y1 } => RoiRect {
                x0: *x0,
                y0: *y0,
                x1: *x1,
                y1: *y1,
            }
            .normalized(),
            RoiShape::Ellipse { cx, cy, rx, ry } => RoiRect {
                x0: cx - rx,
                y0: cy - ry,
                x1: cx + rx,
                y1: cy + ry,
            },
            RoiShape::Polygon { points } => {
                let mut b = RoiRect {
                    x0: f32::INFINITY,
                    y0: f32::INFINITY,
                    x1: f32::NEG_INFINITY,
                    y1: f32::NEG_INFINITY,
                };
                for p in points {
                    b.x0 = b.x0.min(p[0]);
                    b.y0 = b.y0.min(p[1]);
                    b.x1 = b.x1.max(p[0]);
                    b.y1 = b.y1.max(p[1]);
                }
                if points.is_empty() {
                    RoiRect {
                        x0: 0.0,
                        y0: 0.0,
                        x1: 0.0,
                        y1: 0.0,
                    }
                } else {
                    b
                }
            }
        }
    }

    /// Whether the shape encloses an area.
    ///
    /// A degenerate shape is refused rather than stored: an ellipse with a zero
    /// radius, or a two-point "polygon", selects nothing, and a ROI that
    /// silently selects nothing turns a run into a mystery.
    pub fn is_usable(&self) -> bool {
        match self {
            RoiShape::Rect { .. } => self.bounds().is_usable(),
            RoiShape::Ellipse { rx, ry, .. } => {
                rx.is_finite() && ry.is_finite() && *rx >= 0.5 && *ry >= 0.5
            }
            RoiShape::Polygon { points } => {
                points.len() >= 3
                    && points.iter().all(|p| p[0].is_finite() && p[1].is_finite())
                    && polygon_area(points).abs() >= 1.0
            }
        }
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        match self {
            RoiShape::Rect { x0, y0, x1, y1 } => RoiRect {
                x0: *x0,
                y0: *y0,
                x1: *x1,
                y1: *y1,
            }
            .contains(x, y),
            RoiShape::Ellipse { cx, cy, rx, ry } => {
                if *rx <= 0.0 || *ry <= 0.0 {
                    return false;
                }
                let dx = (x - cx) / rx;
                let dy = (y - cy) / ry;
                dx * dx + dy * dy <= 1.0
            }
            RoiShape::Polygon { points } => polygon_contains(points, x, y),
        }
    }

    /// A name for the status bar and the log.
    pub fn label(&self) -> &'static str {
        match self {
            RoiShape::Rect { .. } => "矩形",
            RoiShape::Ellipse { .. } => "椭圆",
            RoiShape::Polygon { points } if points.len() > 40 => "套索",
            RoiShape::Polygon { .. } => "多边形",
        }
    }
}

/// One drawing, and whether it is measured inside or outside.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoiPart {
    pub shape: RoiShape,
    /// Measure outside this shape instead of inside it.
    ///
    /// The reason this exists rather than "draw the complement": excluding a
    /// hole, a specular patch or a clamp edge is the common case, and the
    /// complement of a small circle is not something anyone can draw by hand.
    #[serde(default)]
    pub inverted: bool,
}

/// A region built from several drawings.
///
/// The parts are ANDed: a point is measured when every part accepts it. That one
/// rule covers the three things a user actually composes --
///
/// * one part: the drawing is the region;
/// * two plain parts: the second narrows the first (`A && B`) -- the model can
///   express it, and a test pins it, but no tool produces it: 裁剪 removes
///   rather than intersects, because that is what a clamp edge or a glare patch
///   needs;
/// * a part with `inverted`: the later one is a hole (`A && !B`). This is what
///   the 裁剪 tool draws.
///
/// It is a list rather than a boolean tree because a tree cannot be drawn. A
/// user who wants `A || B` would need a picture of a union, and offering one the
/// viewport cannot show is a worse lie than not offering it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Roi {
    /// The first entry is the base region; every later entry narrows it.
    pub parts: Vec<RoiPart>,
}

impl Roi {
    /// A one-part ROI. Used by the tests; the page always sends a whole list.
    #[cfg(test)]
    pub fn new(shape: RoiShape) -> Roi {
        Roi {
            parts: vec![RoiPart {
                shape,
                inverted: false,
            }],
        }
    }

    pub fn is_usable(&self) -> bool {
        !self.parts.is_empty() && self.parts.iter().all(|p| p.shape.is_usable())
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        self.parts
            .iter()
            .all(|p| p.shape.contains(x, y) != p.inverted)
    }

    /// The box the lattice is narrowed to before the per-point test.
    ///
    /// The intersection of the non-inverted parts: an inverted part removes
    /// points from inside the box, it does not move the box. A ROI that is one
    /// inverted shape therefore covers the whole image, which is exactly right
    /// -- the points it keeps are the ones outside it.
    pub fn bounds(&self, dims: (usize, usize)) -> RoiRect {
        let mut region = RoiRect {
            x0: 0.0,
            y0: 0.0,
            x1: dims.0.saturating_sub(1) as f32,
            y1: dims.1.saturating_sub(1) as f32,
        };
        for part in self.parts.iter().filter(|p| !p.inverted) {
            let b = part.shape.bounds();
            region.x0 = region.x0.max(b.x0);
            region.y0 = region.y0.max(b.y0);
            region.x1 = region.x1.min(b.x1);
            region.y1 = region.y1.min(b.y1);
        }
        region
    }

    /// The same ROI, cut to an image of `dims`, or `None` when nothing of it
    /// lands on the image.
    ///
    /// Only rectangles are clamped, and only because their two corners are what
    /// the user sees in the panel. The other shapes are stored as drawn:
    /// [`Roi::contains`] is only ever asked about lattice points, which are
    /// inside the image by construction, so a polygon that runs off the edge is
    /// already correct without being clipped -- and clipping it would bend the
    /// edge the user drew into a straight line along the border.
    pub fn clipped(&self, dims: (usize, usize)) -> Option<Roi> {
        if !self.is_usable() {
            return None;
        }
        let (w, h) = (dims.0 as f32, dims.1 as f32);
        let mut parts = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let b = part.shape.bounds();
            let touches = !(b.x1 < 0.0 || b.y1 < 0.0 || b.x0 > w - 1.0 || b.y0 > h - 1.0);
            if part.inverted {
                // A hole that misses the image entirely excludes nothing, so it
                // is dropped rather than kept: keeping it would leave a part
                // that never fires and a summary that counts it.
                if touches {
                    parts.push(part.clone());
                }
                continue;
            }
            // An include part that misses the image makes the whole region
            // empty -- the intersection is empty, not "everything".
            if !touches {
                return None;
            }
            let shape = match part.shape {
                RoiShape::Rect { x0, y0, x1, y1 } => {
                    let cut = RoiRect { x0, y0, x1, y1 }.clipped(dims)?;
                    RoiShape::Rect {
                        x0: cut.x0,
                        y0: cut.y0,
                        x1: cut.x1,
                        y1: cut.y1,
                    }
                }
                ref other => other.clone(),
            };
            parts.push(RoiPart {
                shape,
                inverted: part.inverted,
            });
        }
        if parts.is_empty() {
            return None;
        }
        let roi = Roi { parts };
        // Two include parts can intersect to nothing even when each one is on
        // the image; that is an empty region, not a ROI.
        let b = roi.bounds(dims);
        (b.x1 >= b.x0 && b.y1 >= b.y0).then_some(roi)
    }

    /// One line for the status bar: `矩形 244×121`, `椭圆 180×180 · 组合 1 个`.
    pub fn summary(&self) -> String {
        let Some(first) = self.parts.first() else {
            return "全图".to_string();
        };
        let mut text = match &first.shape {
            RoiShape::Polygon { points } => {
                format!("{} {} 点", first.shape.label(), points.len())
            }
            shape => {
                let (w, h) = shape.bounds().size();
                format!("{} {w:.0}×{h:.0}", shape.label())
            }
        };
        if first.inverted {
            text.push_str(" · 反选");
        }
        if self.parts.len() > 1 {
            let holes = self.parts[1..].iter().filter(|p| p.inverted).count();
            text.push_str(&format!(" · 组合 {}", self.parts.len() - 1));
            if holes > 0 {
                text.push_str(&format!("（挖除 {holes}）"));
            }
        }
        text
    }
}

/// Twice the signed area, by the shoelace formula.
fn polygon_area(points: &[[f32; 2]]) -> f32 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum / 2.0
}

/// Even-odd point-in-polygon.
///
/// Casts a ray along +x and counts the edges it crosses. The `(yi > y) !=
/// (yj > y)` form is the one that does not double-count a vertex sitting
/// exactly at the ray's height, which is not a corner case here: a polygon
/// drawn on a lattice has vertices on the lattice.
fn polygon_contains(points: &[[f32; 2]], x: f32, y: f32) -> bool {
    let n = points.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (points[i][0], points[i][1]);
        let (xj, yj) = (points[j][0], points[j][1]);
        if (yi > y) != (yj > y) {
            let t = (y - yi) / (yj - yi);
            if x < xi + t * (xj - xi) {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: (usize, usize) = (640, 480);

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Roi {
        Roi::new(RoiShape::Rect { x0, y0, x1, y1 })
    }

    #[test]
    fn corners_come_back_in_order_whichever_corner_the_drag_started_at() {
        let a = RoiRect {
            x0: 400.0,
            y0: 300.0,
            x1: 100.0,
            y1: 50.0,
        }
        .normalized();
        let b = RoiRect {
            x0: 100.0,
            y0: 50.0,
            x1: 400.0,
            y1: 300.0,
        };
        assert_eq!(a, b);
        assert_eq!(a.size(), (300.0, 250.0));
    }

    #[test]
    fn a_click_is_not_a_rectangle() {
        assert!(!RoiRect {
            x0: 10.0,
            y0: 10.0,
            x1: 10.0,
            y1: 10.0
        }
        .is_usable());
        assert!(!RoiRect {
            x0: 10.0,
            y0: 10.0,
            x1: 10.5,
            y1: 400.0
        }
        .is_usable());
    }

    #[test]
    fn a_rectangle_running_off_the_image_is_clipped_not_refused() {
        let cut = RoiRect {
            x0: -50.0,
            y0: -50.0,
            x1: 100.0,
            y1: 100.0,
        }
        .clipped(DIMS)
        .expect("the visible part is still a rectangle");
        assert_eq!(
            cut,
            RoiRect {
                x0: 0.0,
                y0: 0.0,
                x1: 100.0,
                y1: 100.0
            }
        );
    }

    /// A rectangle entirely outside clips to `x0 > x1`, which `is_usable`
    /// would happily normalise into a box at the far corner.
    #[test]
    fn a_rectangle_entirely_off_the_image_is_refused() {
        let past = RoiRect {
            x0: 700.0,
            y0: 100.0,
            x1: 800.0,
            y1: 200.0,
        };
        assert!(past.clipped(DIMS).is_none());
        let before = RoiRect {
            x0: -300.0,
            y0: 100.0,
            x1: -200.0,
            y1: 200.0,
        };
        assert!(before.clipped(DIMS).is_none());
    }

    #[test]
    fn a_non_finite_corner_is_refused() {
        let bad = RoiRect {
            x0: f32::NAN,
            y0: 0.0,
            x1: 100.0,
            y1: 100.0,
        };
        assert!(bad.clipped(DIMS).is_none());
        assert!(rect(f32::NAN, 0.0, 100.0, 100.0).clipped(DIMS).is_none());
    }

    #[test]
    fn the_rectangle_keeps_the_points_on_its_edge() {
        let r = rect(100.0, 100.0, 200.0, 200.0);
        assert!(r.contains(100.0, 150.0));
        assert!(r.contains(200.0, 150.0));
        assert!(r.contains(150.0, 100.0));
        assert!(!r.contains(99.9, 150.0));
        assert!(!r.contains(200.1, 150.0));
    }

    #[test]
    fn an_ellipse_is_round_where_a_rectangle_is_square() {
        let e = Roi::new(RoiShape::Ellipse {
            cx: 200.0,
            cy: 200.0,
            rx: 100.0,
            ry: 50.0,
        });
        assert!(e.contains(200.0, 200.0));
        assert!(
            e.contains(300.0, 200.0),
            "the end of the major axis is inside"
        );
        assert!(
            e.contains(200.0, 250.0),
            "the end of the minor axis is inside"
        );
        // The corner of the bounding box is the whole difference from a rect.
        assert!(!e.contains(295.0, 248.0));
        assert!(!e.contains(200.0, 250.5));
    }

    #[test]
    fn a_degenerate_ellipse_is_refused() {
        let flat = Roi::new(RoiShape::Ellipse {
            cx: 10.0,
            cy: 10.0,
            rx: 0.0,
            ry: 50.0,
        });
        assert!(flat.clipped(DIMS).is_none());
        assert!(!flat.contains(10.0, 10.0));
    }

    /// A polygon drawn as a diamond: the corners of its bounding box are
    /// outside it, which is the property that makes it worth having.
    #[test]
    fn a_polygon_is_its_own_outline_not_its_bounding_box() {
        let diamond = Roi::new(RoiShape::Polygon {
            points: vec![[100.0, 0.0], [200.0, 100.0], [100.0, 200.0], [0.0, 100.0]],
        });
        assert!(diamond.contains(100.0, 100.0));
        assert!(diamond.contains(100.0, 5.0));
        assert!(
            !diamond.contains(5.0, 5.0),
            "the bounding box corner is outside"
        );
        assert!(!diamond.contains(195.0, 195.0));
        assert_eq!(
            diamond.parts[0].shape.bounds(),
            RoiRect {
                x0: 0.0,
                y0: 0.0,
                x1: 200.0,
                y1: 200.0
            }
        );
    }

    /// A concave polygon must not report its notch as inside.
    #[test]
    fn a_notch_is_outside_a_concave_polygon() {
        let u = RoiShape::Polygon {
            points: vec![
                [0.0, 0.0],
                [100.0, 0.0],
                [100.0, 100.0],
                [70.0, 100.0],
                [70.0, 30.0],
                [30.0, 30.0],
                [30.0, 100.0],
                [0.0, 100.0],
            ],
        };
        assert!(u.contains(15.0, 50.0), "left leg");
        assert!(u.contains(85.0, 50.0), "right leg");
        assert!(!u.contains(50.0, 50.0), "the notch between the legs");
    }

    #[test]
    fn a_polygon_with_too_few_points_or_no_area_is_refused() {
        let two = Roi::new(RoiShape::Polygon {
            points: vec![[0.0, 0.0], [10.0, 10.0]],
        });
        assert!(two.clipped(DIMS).is_none());

        // Three points on one line enclose nothing.
        let line = Roi::new(RoiShape::Polygon {
            points: vec![[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]],
        });
        assert!(line.clipped(DIMS).is_none());
    }

    #[test]
    fn inverting_a_part_swaps_its_answer() {
        let r = rect(100.0, 100.0, 200.0, 200.0);
        let not = Roi {
            parts: vec![RoiPart {
                shape: r.parts[0].shape.clone(),
                inverted: true,
            }],
        };
        assert!(r.contains(150.0, 150.0));
        assert!(!not.contains(150.0, 150.0));
        assert!(!r.contains(10.0, 10.0));
        assert!(not.contains(10.0, 10.0));
    }

    /// An inverted ROI is not narrowed by its shape's bounding box: the points
    /// that will be kept are the ones outside it.
    #[test]
    fn an_inverted_roi_covers_the_whole_image() {
        let not = Roi {
            parts: vec![RoiPart {
                shape: RoiShape::Rect {
                    x0: 100.0,
                    y0: 100.0,
                    x1: 200.0,
                    y1: 200.0,
                },
                inverted: true,
            }],
        };
        assert_eq!(
            not.bounds(DIMS),
            RoiRect {
                x0: 0.0,
                y0: 0.0,
                x1: 639.0,
                y1: 479.0
            }
        );
    }

    /// A polygon that runs off the edge is kept as drawn. Clipping it would
    /// bend the edge into a line along the border, which is a different shape.
    #[test]
    fn a_polygon_running_off_the_image_is_kept_as_drawn() {
        let out = Roi::new(RoiShape::Polygon {
            points: vec![[-50.0, -50.0], [100.0, -50.0], [100.0, 100.0]],
        });
        let kept = out.clipped(DIMS).expect("it overlaps the image");
        assert_eq!(kept, out);
    }

    /// Two plain parts narrow: `A && B`. The model supports it; the 裁剪 tool
    /// deliberately does not use it (it punches a hole instead).
    #[test]
    fn two_plain_parts_narrow_the_region() {
        let cropped = Roi {
            parts: vec![
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 100.0,
                        y0: 100.0,
                        x1: 300.0,
                        y1: 300.0,
                    },
                    inverted: false,
                },
                RoiPart {
                    shape: RoiShape::Ellipse {
                        cx: 200.0,
                        cy: 200.0,
                        rx: 80.0,
                        ry: 80.0,
                    },
                    inverted: false,
                },
            ],
        };
        // Inside both.
        assert!(cropped.contains(200.0, 200.0));
        // Inside the box, outside the circle: the second part is what removes it.
        assert!(!cropped.contains(105.0, 105.0));
        // Outside the box, inside the circle's bounding box.
        assert!(!cropped.contains(200.0, 105.0));
        assert_eq!(
            cropped.bounds(DIMS),
            RoiRect {
                x0: 120.0,
                y0: 120.0,
                x1: 280.0,
                y1: 280.0
            }
        );
    }

    /// A hole: the second drawing is subtracted.
    #[test]
    fn an_inverted_second_part_punches_a_hole() {
        let holed = Roi {
            parts: vec![
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 100.0,
                        y0: 100.0,
                        x1: 300.0,
                        y1: 300.0,
                    },
                    inverted: false,
                },
                RoiPart {
                    shape: RoiShape::Ellipse {
                        cx: 200.0,
                        cy: 200.0,
                        rx: 40.0,
                        ry: 40.0,
                    },
                    inverted: true,
                },
            ],
        };
        assert!(!holed.contains(200.0, 200.0), "the hole is not measured");
        assert!(holed.contains(110.0, 110.0), "the rest of the box is");
        // The hole does not move the box.
        assert_eq!(
            holed.bounds(DIMS),
            RoiRect {
                x0: 100.0,
                y0: 100.0,
                x1: 300.0,
                y1: 300.0
            }
        );
    }

    /// An include part that misses the image makes the intersection empty, so
    /// the whole ROI is refused -- not silently widened back to the first part.
    #[test]
    fn a_crop_that_misses_the_image_empties_the_roi() {
        let empty = Roi {
            parts: vec![
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 100.0,
                        y0: 100.0,
                        x1: 300.0,
                        y1: 300.0,
                    },
                    inverted: false,
                },
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 900.0,
                        y0: 900.0,
                        x1: 1000.0,
                        y1: 1000.0,
                    },
                    inverted: false,
                },
            ],
        };
        assert!(empty.clipped(DIMS).is_none());
    }

    /// A hole that misses the image excludes nothing, so it is dropped rather
    /// than kept as a part that can never fire.
    #[test]
    fn a_hole_off_the_image_is_dropped() {
        let roi = Roi {
            parts: vec![
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 100.0,
                        y0: 100.0,
                        x1: 300.0,
                        y1: 300.0,
                    },
                    inverted: false,
                },
                RoiPart {
                    shape: RoiShape::Rect {
                        x0: 900.0,
                        y0: 900.0,
                        x1: 1000.0,
                        y1: 1000.0,
                    },
                    inverted: true,
                },
            ],
        };
        let kept = roi.clipped(DIMS).expect("the base box is on the image");
        assert_eq!(kept.parts.len(), 1);
        assert!(kept.contains(200.0, 200.0));
    }

    #[test]
    fn the_summary_says_which_shape_it_is() {
        assert_eq!(rect(0.0, 0.0, 100.0, 50.0).summary(), "矩形 100×50");
        assert_eq!(
            Roi {
                parts: vec![RoiPart {
                    shape: RoiShape::Rect {
                        x0: 0.0,
                        y0: 0.0,
                        x1: 100.0,
                        y1: 50.0
                    },
                    inverted: true,
                }],
            }
            .summary(),
            "矩形 100×50 · 反选"
        );
        assert_eq!(
            Roi::new(RoiShape::Polygon {
                points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            })
            .summary(),
            "多边形 3 点"
        );
    }

    #[test]
    fn a_roi_round_trips_through_json() {
        let roi = Roi::new(RoiShape::Ellipse {
            cx: 320.0,
            cy: 240.0,
            rx: 100.0,
            ry: 60.0,
        });
        let text = serde_json::to_string(&roi).expect("serialises");
        assert!(text.contains("\"kind\":\"ellipse\""), "got {text}");
        assert_eq!(serde_json::from_str::<Roi>(&text).expect("decodes"), roi);
    }

    /// The exact payloads `ui/app.js` builds must decode here.
    ///
    /// The page constructs these objects by hand in `toRoiShape` and
    /// `commitRoi`; nothing makes it agree with the serde tags except this test.
    /// Renaming a field would otherwise turn every ROI gesture into a runtime
    /// error the user sees as a toast.
    #[test]
    fn the_shapes_the_page_sends_decode() {
        let cases = [
            // 矩形 -> a drag -> `commitRoi`
            r#"{"parts":[{"shape":{"kind":"rect","x0":10.0,"y0":20.0,"x1":110.0,"y1":90.0},"inverted":false}]}"#,
            // 椭圆, after `toRoiShape`
            r#"{"parts":[{"shape":{"kind":"ellipse","cx":60.0,"cy":55.0,"rx":50.0,"ry":35.0},"inverted":false}]}"#,
            // 多边形 / 套索
            r#"{"parts":[{"shape":{"kind":"polygon","points":[[10.0,10.0],[110.0,20.0],[60.0,90.0]]},"inverted":false}]}"#,
            // 裁剪: two parts, and 反选 on the second
            r#"{"parts":[{"shape":{"kind":"rect","x0":10.0,"y0":10.0,"x1":200.0,"y1":200.0},"inverted":false},{"shape":{"kind":"ellipse","cx":100.0,"cy":100.0,"rx":40.0,"ry":40.0},"inverted":true}]}"#,
        ];
        for case in cases {
            let roi: Roi = serde_json::from_str(case).unwrap_or_else(|e| panic!("{case}: {e}"));
            assert!(roi.is_usable(), "{case} decodes to something unusable");
            assert!(roi.clipped(DIMS).is_some(), "{case} is off the image");
        }
    }
}
