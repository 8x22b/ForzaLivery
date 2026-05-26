use rand::rngs::SmallRng;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeKind {
    Circle,
    Ellipse,
    RotatedEllipse,
    Rectangle,
    RotatedRectangle,
    Triangle,
    Line,
    GradientSquare,
    GradientTriangle,
}

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub y: usize,
    pub x1: usize,
    pub x2: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Bbox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

#[derive(Clone, Debug)]
pub enum ShapeRecord {
    Circle {
        x: f64,
        y: f64,
        r: f64,
    },
    Ellipse {
        x: f64,
        y: f64,
        rx: f64,
        ry: f64,
    },
    RotatedEllipse {
        x: f64,
        y: f64,
        rx: f64,
        ry: f64,
        angle: f64,
    },
    Rectangle {
        x: f64,
        y: f64,
        hw: f64,
        hh: f64,
    },
    RotatedRectangle {
        x: f64,
        y: f64,
        hw: f64,
        hh: f64,
        angle: f64,
    },
    Triangle {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        x3: f64,
        y3: f64,
    },
    Line {
        x: f64,
        y: f64,
        half_len: f64,
        half_thickness: f64,
        angle: f64,
    },
    GradientSquare {
        x: f64,
        y: f64,
        hw: f64,
        hh: f64,
        angle: f64,
    },
    GradientTriangle {
        x: f64,
        y: f64,
        hw: f64,
        hh: f64,
        angle: f64,
    },
}

#[derive(Clone, Debug)]
pub struct EvaluatedCandidate {
    pub shape: ShapeRecord,
    pub color: [u8; 4],
    pub improvement: f64,
    pub spans: Vec<Span>,
    pub bbox: Bbox,
    pub effective_pixels: usize,
}

#[derive(Clone, Debug)]
pub struct ScoredCandidate {
    pub shape: ShapeRecord,
    pub color: [u8; 4],
    pub improvement: f64,
}

impl ShapeKind {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "circle" => Some(Self::Circle),
            "ellipse" => Some(Self::Ellipse),
            "rotated_ellipse" => Some(Self::RotatedEllipse),
            "rectangle" => Some(Self::Rectangle),
            "rotated_rectangle" => Some(Self::RotatedRectangle),
            "triangle" => Some(Self::Triangle),
            "line" => Some(Self::Line),
            "gradient_square" => Some(Self::GradientSquare),
            "gradient_triangle" => Some(Self::GradientTriangle),
            _ => None,
        }
    }

    pub fn as_name(&self) -> &'static str {
        match self {
            Self::Circle => "circle",
            Self::Ellipse => "ellipse",
            Self::RotatedEllipse => "rotated_ellipse",
            Self::Rectangle => "rectangle",
            Self::RotatedRectangle => "rotated_rectangle",
            Self::Triangle => "triangle",
            Self::Line => "line",
            Self::GradientSquare => "gradient_square",
            Self::GradientTriangle => "gradient_triangle",
        }
    }
}

impl From<EvaluatedCandidate> for ScoredCandidate {
    fn from(candidate: EvaluatedCandidate) -> Self {
        Self {
            shape: candidate.shape,
            color: candidate.color,
            improvement: candidate.improvement,
        }
    }
}

impl Bbox {
    pub fn empty() -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}

impl ShapeRecord {
    pub fn kind(&self) -> ShapeKind {
        match self {
            Self::Circle { .. } => ShapeKind::Circle,
            Self::Ellipse { .. } => ShapeKind::Ellipse,
            Self::RotatedEllipse { .. } => ShapeKind::RotatedEllipse,
            Self::Rectangle { .. } => ShapeKind::Rectangle,
            Self::RotatedRectangle { .. } => ShapeKind::RotatedRectangle,
            Self::Triangle { .. } => ShapeKind::Triangle,
            Self::Line { .. } => ShapeKind::Line,
            Self::GradientSquare { .. } => ShapeKind::GradientSquare,
            Self::GradientTriangle { .. } => ShapeKind::GradientTriangle,
        }
    }

    pub fn bbox(&self, width: usize, height: usize) -> Bbox {
        let (x0, y0, x1, y1) = self.raw_bounds();
        clip_bbox(x0, y0, x1, y1, width, height)
    }

    pub fn fits_canvas(&self, width: usize, height: usize) -> bool {
        let (x0, y0, x1, y1) = self.raw_bounds();
        x0 >= 0.0 && y0 >= 0.0 && x1 <= width as f64 && y1 <= height as f64
    }

    fn raw_bounds(&self) -> (f64, f64, f64, f64) {
        match self {
            Self::Circle { x, y, r } => (x - r, y - r, x + r + 1.0, y + r + 1.0),
            Self::Ellipse { x, y, rx, ry } => (x - rx, y - ry, x + rx + 1.0, y + ry + 1.0),
            Self::RotatedEllipse { x, y, rx, ry, .. } => {
                let radius = rx.max(*ry);
                (x - radius, y - radius, x + radius + 1.0, y + radius + 1.0)
            }
            Self::Rectangle { x, y, hw, hh } => (x - hw, y - hh, x + hw + 1.0, y + hh + 1.0),
            Self::RotatedRectangle { x, y, hw, hh, .. } => {
                let radius = (hw * hw + hh * hh).sqrt();
                (x - radius, y - radius, x + radius + 1.0, y + radius + 1.0)
            }
            Self::Triangle {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => (
                x1.min(*x2).min(*x3),
                y1.min(*y2).min(*y3),
                x1.max(*x2).max(*x3) + 1.0,
                y1.max(*y2).max(*y3) + 1.0,
            ),
            Self::Line {
                x,
                y,
                half_len,
                half_thickness,
                ..
            } => {
                let radius = (half_len * half_len + half_thickness * half_thickness).sqrt();
                (x - radius, y - radius, x + radius + 1.0, y + radius + 1.0)
            }
            Self::GradientSquare {
                x,
                y,
                hw,
                hh,
                angle,
            }
            | Self::GradientTriangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                let _ = angle;
                let radius = (*hw * *hw + *hh * *hh).sqrt();
                (x - radius, y - radius, x + radius + 1.0, y + radius + 1.0)
            }
        }
    }

    pub fn random(
        kind: ShapeKind,
        rng: &mut SmallRng,
        width: usize,
        height: usize,
        focus: (f64, f64),
    ) -> Self {
        Self::random_scaled(kind, rng, width, height, focus, 1.0)
    }

    pub fn random_scaled(
        kind: ShapeKind,
        rng: &mut SmallRng,
        width: usize,
        height: usize,
        focus: (f64, f64),
        size_scale: f64,
    ) -> Self {
        let (fx, fy) = focus;
        let scale = size_scale.clamp(0.12, 1.0);
        let max_w = (width as f64 / 8.0 * scale).max(2.0);
        let max_h = (height as f64 / 8.0 * scale).max(2.0);
        let spread = (width.min(height) as f64 / 8.0 * scale).max(4.0);
        match kind {
            ShapeKind::Circle => Self::Circle {
                x: fx,
                y: fy,
                r: rng.gen_range(1.0..=max_w.min(max_h)),
            },
            ShapeKind::Ellipse => Self::Ellipse {
                x: fx,
                y: fy,
                rx: rng.gen_range(1.0..=max_w),
                ry: rng.gen_range(1.0..=max_h),
            },
            ShapeKind::RotatedEllipse => Self::RotatedEllipse {
                x: fx,
                y: fy,
                rx: rng.gen_range(1.0..=max_w),
                ry: rng.gen_range(1.0..=max_h),
                angle: rng.gen_range(0.0..180.0),
            },
            ShapeKind::Rectangle => Self::Rectangle {
                x: fx,
                y: fy,
                hw: rng.gen_range(1.0..=max_w),
                hh: rng.gen_range(1.0..=max_h),
            },
            ShapeKind::RotatedRectangle => Self::RotatedRectangle {
                x: fx,
                y: fy,
                hw: rng.gen_range(1.0..=max_w),
                hh: rng.gen_range(1.0..=max_h),
                angle: rng.gen_range(0.0..180.0),
            },
            ShapeKind::Triangle => Self::Triangle {
                x1: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                y1: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
                x2: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                y2: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
                x3: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                y3: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
            },
            ShapeKind::Line => {
                let max_len = (width.min(height) as f64 / 5.0 * scale).max(4.0);
                let max_thickness = (3.0 * scale).max(0.75);
                Self::Line {
                    x: fx,
                    y: fy,
                    half_len: rng.gen_range(2.0..=max_len),
                    half_thickness: rng.gen_range(0.35..=max_thickness),
                    angle: rng.gen_range(0.0..180.0),
                }
            }
            ShapeKind::GradientSquare => Self::GradientSquare {
                x: fx,
                y: fy,
                hw: rng.gen_range(1.0..=max_w),
                hh: rng.gen_range(1.0..=max_h),
                angle: rng.gen_range(0.0..180.0),
            },
            ShapeKind::GradientTriangle => Self::GradientTriangle {
                x: fx,
                y: fy,
                hw: rng.gen_range(1.0..=max_w),
                hh: rng.gen_range(1.0..=max_h),
                angle: rng.gen_range(0.0..180.0),
            },
        }
    }

    pub fn mutate(&self, rng: &mut SmallRng, width: usize, height: usize) -> Self {
        self.mutate_scaled(rng, width, height, 1.0)
    }

    pub fn mutate_scaled(
        &self,
        rng: &mut SmallRng,
        width: usize,
        height: usize,
        mutation_scale: f64,
    ) -> Self {
        let scale = mutation_scale.clamp(0.1, 1.0);
        let move_sigma = 16.0 * scale;
        let fine_move_sigma = 8.0 * scale;
        let size_sigma = 16.0 * scale;
        let fine_size_sigma = 8.0 * scale;
        let angle_sigma = 25.0 * scale;
        let fine_angle_sigma = 15.0 * scale;
        match self {
            Self::Circle { x, y, r } => {
                if rng.gen_bool(0.5) {
                    Self::Circle {
                        x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                        y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                        r: *r,
                    }
                } else {
                    Self::Circle {
                        x: *x,
                        y: *y,
                        r: clamp_f64(r + gaussian(rng, size_sigma), 1.0, width.max(height) as f64),
                    }
                }
            }
            Self::Ellipse { x, y, rx, ry } => match rng.gen_range(0..3) {
                0 => Self::Ellipse {
                    x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    rx: *rx,
                    ry: *ry,
                },
                1 => Self::Ellipse {
                    x: *x,
                    y: *y,
                    rx: clamp_f64(rx + gaussian(rng, size_sigma), 1.0, width as f64),
                    ry: clamp_f64(ry + gaussian(rng, size_sigma), 1.0, height as f64),
                },
                _ => Self::Ellipse {
                    x: clamp_f64(x + gaussian(rng, fine_move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, fine_move_sigma), 0.0, height as f64 - 1.0),
                    rx: clamp_f64(rx + gaussian(rng, fine_size_sigma), 1.0, width as f64),
                    ry: clamp_f64(ry + gaussian(rng, fine_size_sigma), 1.0, height as f64),
                },
            },
            Self::RotatedEllipse {
                x,
                y,
                rx,
                ry,
                angle,
            } => match rng.gen_range(0..4) {
                0 => Self::RotatedEllipse {
                    x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    rx: *rx,
                    ry: *ry,
                    angle: *angle,
                },
                1 => Self::RotatedEllipse {
                    x: *x,
                    y: *y,
                    rx: clamp_f64(rx + gaussian(rng, size_sigma), 1.0, width as f64),
                    ry: clamp_f64(ry + gaussian(rng, size_sigma), 1.0, height as f64),
                    angle: *angle,
                },
                2 => Self::RotatedEllipse {
                    x: *x,
                    y: *y,
                    rx: *rx,
                    ry: *ry,
                    angle: (angle + gaussian(rng, angle_sigma)).rem_euclid(180.0),
                },
                _ => Self::RotatedEllipse {
                    x: clamp_f64(x + gaussian(rng, fine_move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, fine_move_sigma), 0.0, height as f64 - 1.0),
                    rx: *rx,
                    ry: *ry,
                    angle: (angle + gaussian(rng, fine_angle_sigma)).rem_euclid(180.0),
                },
            },
            Self::Rectangle { x, y, hw, hh } => {
                if rng.gen_bool(0.5) {
                    Self::Rectangle {
                        x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                        y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                        hw: *hw,
                        hh: *hh,
                    }
                } else {
                    Self::Rectangle {
                        x: *x,
                        y: *y,
                        hw: clamp_f64(hw + gaussian(rng, size_sigma), 1.0, width as f64),
                        hh: clamp_f64(hh + gaussian(rng, size_sigma), 1.0, height as f64),
                    }
                }
            }
            Self::RotatedRectangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => match rng.gen_range(0..3) {
                0 => Self::RotatedRectangle {
                    x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    hw: *hw,
                    hh: *hh,
                    angle: *angle,
                },
                1 => Self::RotatedRectangle {
                    x: *x,
                    y: *y,
                    hw: clamp_f64(hw + gaussian(rng, size_sigma), 1.0, width as f64),
                    hh: clamp_f64(hh + gaussian(rng, size_sigma), 1.0, height as f64),
                    angle: *angle,
                },
                _ => Self::RotatedRectangle {
                    x: *x,
                    y: *y,
                    hw: *hw,
                    hh: *hh,
                    angle: (angle + gaussian(rng, angle_sigma)).rem_euclid(180.0),
                },
            },
            Self::Triangle {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => match rng.gen_range(0..3) {
                0 => Self::Triangle {
                    x1: clamp_f64(x1 + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y1: clamp_f64(y1 + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    x2: *x2,
                    y2: *y2,
                    x3: *x3,
                    y3: *y3,
                },
                1 => Self::Triangle {
                    x1: *x1,
                    y1: *y1,
                    x2: clamp_f64(x2 + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y2: clamp_f64(y2 + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    x3: *x3,
                    y3: *y3,
                },
                _ => Self::Triangle {
                    x1: *x1,
                    y1: *y1,
                    x2: *x2,
                    y2: *y2,
                    x3: clamp_f64(x3 + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y3: clamp_f64(y3 + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                },
            },
            Self::Line {
                x,
                y,
                half_len,
                half_thickness,
                angle,
            } => match rng.gen_range(0..4) {
                0 => Self::Line {
                    x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                    y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                    half_len: *half_len,
                    half_thickness: *half_thickness,
                    angle: *angle,
                },
                1 => Self::Line {
                    x: *x,
                    y: *y,
                    half_len: clamp_f64(
                        half_len + gaussian(rng, size_sigma),
                        1.0,
                        width.max(height) as f64,
                    ),
                    half_thickness: *half_thickness,
                    angle: *angle,
                },
                2 => Self::Line {
                    x: *x,
                    y: *y,
                    half_len: *half_len,
                    half_thickness: clamp_f64(
                        half_thickness + gaussian(rng, fine_size_sigma * 0.25),
                        0.25,
                        8.0,
                    ),
                    angle: *angle,
                },
                _ => Self::Line {
                    x: *x,
                    y: *y,
                    half_len: *half_len,
                    half_thickness: *half_thickness,
                    angle: (angle + gaussian(rng, angle_sigma)).rem_euclid(180.0),
                },
            },
            Self::GradientSquare {
                x,
                y,
                hw,
                hh,
                angle,
            }
            | Self::GradientTriangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => match rng.gen_range(0..3) {
                0 => {
                    if matches!(self, Self::GradientSquare { .. }) {
                        Self::GradientSquare {
                            x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                            y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                            hw: *hw,
                            hh: *hh,
                            angle: *angle,
                        }
                    } else {
                        Self::GradientTriangle {
                            x: clamp_f64(x + gaussian(rng, move_sigma), 0.0, width as f64 - 1.0),
                            y: clamp_f64(y + gaussian(rng, move_sigma), 0.0, height as f64 - 1.0),
                            hw: *hw,
                            hh: *hh,
                            angle: *angle,
                        }
                    }
                }
                1 => {
                    if matches!(self, Self::GradientSquare { .. }) {
                        Self::GradientSquare {
                            x: *x,
                            y: *y,
                            hw: clamp_f64(hw + gaussian(rng, size_sigma), 1.0, width as f64),
                            hh: clamp_f64(hh + gaussian(rng, size_sigma), 1.0, height as f64),
                            angle: *angle,
                        }
                    } else {
                        Self::GradientTriangle {
                            x: *x,
                            y: *y,
                            hw: clamp_f64(hw + gaussian(rng, size_sigma), 1.0, width as f64),
                            hh: clamp_f64(hh + gaussian(rng, size_sigma), 1.0, height as f64),
                            angle: *angle,
                        }
                    }
                }
                _ => {
                    if matches!(self, Self::GradientSquare { .. }) {
                        Self::GradientSquare {
                            x: *x,
                            y: *y,
                            hw: *hw,
                            hh: *hh,
                            angle: (angle + gaussian(rng, angle_sigma)).rem_euclid(180.0),
                        }
                    } else {
                        Self::GradientTriangle {
                            x: *x,
                            y: *y,
                            hw: *hw,
                            hh: *hh,
                            angle: (angle + gaussian(rng, angle_sigma)).rem_euclid(180.0),
                        }
                    }
                }
            },
        }
    }
}

fn gaussian(rng: &mut SmallRng, sigma: f64) -> f64 {
    let sample: f64 = StandardNormal.sample(rng);
    sample * sigma
}

fn clamp_f64(value: f64, lo: f64, hi: f64) -> f64 {
    value.max(lo).min(hi)
}

fn clip_bbox(x0: f64, y0: f64, x1: f64, y1: f64, width: usize, height: usize) -> Bbox {
    let cx0 = x0.floor().max(0.0) as usize;
    let cy0 = y0.floor().max(0.0) as usize;
    let cx1 = x1.ceil().min(width as f64) as usize;
    let cy1 = y1.ceil().min(height as f64) as usize;
    if cx1 <= cx0 || cy1 <= cy0 {
        return Bbox::empty();
    }
    Bbox {
        x0: cx0,
        y0: cy0,
        x1: cx1,
        y1: cy1,
    }
}

#[cfg(test)]
mod tests {
    use super::{ShapeRecord, ShapeKind};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    #[test]
    fn fits_canvas_rejects_circle_that_spills_past_edge() {
        let shape = ShapeRecord::Circle {
            x: 3.0,
            y: 10.0,
            r: 6.0,
        };

        assert!(!shape.fits_canvas(32, 32));
    }

    #[test]
    fn fits_canvas_accepts_triangle_inside_bounds() {
        let shape = ShapeRecord::Triangle {
            x1: 5.0,
            y1: 5.0,
            x2: 5.0,
            y2: 20.0,
            x3: 20.0,
            y3: 10.0,
        };

        assert!(shape.fits_canvas(32, 32));
    }

    #[test]
    fn random_shapes_can_still_be_generated_after_bounds_filtering() {
        let mut rng = SmallRng::seed_from_u64(7);
        let shape = ShapeRecord::random_scaled(
            ShapeKind::RotatedRectangle,
            &mut rng,
            128,
            128,
            (64.0, 64.0),
            1.0,
        );

        assert!(shape.bbox(128, 128).x1 > 0);
    }
}
