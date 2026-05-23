use rand::rngs::SmallRng;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::types::{ShapeKind, ShapeRecord};

impl ShapeRecord {
    pub fn random_detail_scaled(
        kind: ShapeKind,
        rng: &mut SmallRng,
        width: usize,
        height: usize,
        focus: (f64, f64),
        size_scale: f64,
    ) -> Self {
        let (fx, fy) = focus;
        let scale = size_scale.clamp(0.04, 0.35);
        let min_dim = width.min(height) as f64;
        let max_w = (width as f64 / 10.0 * scale).clamp(1.2, 18.0);
        let max_h = (height as f64 / 10.0 * scale).clamp(1.2, 18.0);
        match kind {
            ShapeKind::Line => {
                let max_len = (min_dim / 4.5 * scale).clamp(3.0, 42.0);
                ShapeRecord::Line {
                    x: fx,
                    y: fy,
                    half_len: rng.gen_range(2.0..=max_len),
                    half_thickness: rng.gen_range(0.2..=1.15),
                    angle: rng.gen_range(0.0..180.0),
                }
            }
            ShapeKind::RotatedRectangle => ShapeRecord::RotatedRectangle {
                x: fx,
                y: fy,
                hw: rng.gen_range(1.0..=max_w.max(1.0)),
                hh: rng.gen_range(0.25..=max_h.min(2.6).max(0.35)),
                angle: rng.gen_range(0.0..180.0),
            },
            ShapeKind::Triangle => {
                let spread = (min_dim / 16.0 * scale).clamp(2.0, 14.0);
                ShapeRecord::Triangle {
                    x1: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                    y1: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
                    x2: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                    y2: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
                    x3: clamp_f64(fx + gaussian(rng, spread), 0.0, width as f64 - 1.0),
                    y3: clamp_f64(fy + gaussian(rng, spread), 0.0, height as f64 - 1.0),
                }
            }
            ShapeKind::RotatedEllipse => ShapeRecord::RotatedEllipse {
                x: fx,
                y: fy,
                rx: rng.gen_range(0.75..=max_w.max(0.75)),
                ry: rng.gen_range(0.35..=max_h.min(3.5).max(0.35)),
                angle: rng.gen_range(0.0..180.0),
            },
            ShapeKind::Ellipse => ShapeRecord::Ellipse {
                x: fx,
                y: fy,
                rx: rng.gen_range(0.75..=max_w.max(0.75)),
                ry: rng.gen_range(0.35..=max_h.min(3.5).max(0.35)),
            },
            ShapeKind::Rectangle => ShapeRecord::Rectangle {
                x: fx,
                y: fy,
                hw: rng.gen_range(0.75..=max_w.max(0.75)),
                hh: rng.gen_range(0.35..=max_h.min(3.0).max(0.35)),
            },
            ShapeKind::Circle => ShapeRecord::Circle {
                x: fx,
                y: fy,
                r: rng.gen_range(0.75..=max_w.min(max_h).max(0.75)),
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

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn detail_line_candidates_stay_thin() {
        let mut rng = SmallRng::seed_from_u64(11);

        let shape = ShapeRecord::random_detail_scaled(
            ShapeKind::Line,
            &mut rng,
            1600,
            900,
            (80.0, 40.0),
            0.12,
        );

        let ShapeRecord::Line {
            half_len,
            half_thickness,
            ..
        } = shape
        else {
            panic!("expected line");
        };
        assert!((2.0..=42.0).contains(&half_len));
        assert!((0.2..=1.15).contains(&half_thickness));
    }

    #[test]
    fn detail_rotated_rectangle_candidates_stay_small() {
        let mut rng = SmallRng::seed_from_u64(12);

        let shape = ShapeRecord::random_detail_scaled(
            ShapeKind::RotatedRectangle,
            &mut rng,
            1600,
            900,
            (80.0, 40.0),
            0.12,
        );

        let ShapeRecord::RotatedRectangle { hw, hh, .. } = shape else {
            panic!("expected rotated rectangle");
        };
        assert!(hw <= 18.0);
        assert!(hh <= 2.6);
    }
}
