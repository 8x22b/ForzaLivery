use crate::engine_math::div_ceil;

const DETAIL_NORMALIZER: f64 = 96.0;

pub(crate) fn compute_detail_weights(
    width: usize,
    height: usize,
    target: &[u8],
    alpha_mask: Option<&[u8]>,
) -> Vec<f32> {
    let pixel_count = width.saturating_mul(height);
    let mut weights = vec![0.0; pixel_count];
    if width == 0 || height == 0 {
        return weights;
    }

    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if !pixel_is_effective(alpha_mask, index) {
                continue;
            }
            let center = luma_at(width, target, alpha_mask, x, y, None);
            let left = luma_at(
                width,
                target,
                alpha_mask,
                x.saturating_sub(1),
                y,
                Some(center),
            );
            let right = luma_at(
                width,
                target,
                alpha_mask,
                (x + 1).min(width - 1),
                y,
                Some(center),
            );
            let up = luma_at(
                width,
                target,
                alpha_mask,
                x,
                y.saturating_sub(1),
                Some(center),
            );
            let down = luma_at(
                width,
                target,
                alpha_mask,
                x,
                (y + 1).min(height - 1),
                Some(center),
            );
            let gx = right - left;
            let gy = down - up;
            weights[index] =
                ((gx * gx + gy * gy).sqrt() / DETAIL_NORMALIZER).clamp(0.0, 1.0) as f32;
        }
    }
    weights
}

pub(crate) fn compute_tile_detail_weights(
    width: usize,
    height: usize,
    tile_size: usize,
    tiles_x: usize,
    detail_weights: &[f32],
) -> Vec<f64> {
    if tile_size == 0 || tiles_x == 0 {
        return Vec::new();
    }
    let tiles_y = div_ceil(height, tile_size);
    let mut tile_weights = vec![0.0; tiles_x * tiles_y];
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let x0 = tx * tile_size;
            let y0 = ty * tile_size;
            let x1 = ((tx + 1) * tile_size).min(width);
            let y1 = ((ty + 1) * tile_size).min(height);
            let mut max_weight = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    max_weight = max_weight.max(detail_weights[y * width + x] as f64);
                }
            }
            tile_weights[ty * tiles_x + tx] = max_weight;
        }
    }
    tile_weights
}

pub(crate) fn detail_multiplier(detail_weights: &[f32], pixel_index: usize, boost: f64) -> f64 {
    if boost <= 0.0 {
        return 1.0;
    }
    1.0 + boost * detail_weights.get(pixel_index).copied().unwrap_or(0.0) as f64
}

fn luma_at(
    width: usize,
    target: &[u8],
    alpha_mask: Option<&[u8]>,
    x: usize,
    y: usize,
    fallback: Option<f64>,
) -> f64 {
    let index = y * width + x;
    if !pixel_is_effective(alpha_mask, index) {
        return fallback.unwrap_or(0.0);
    }
    let offset = index * 3;
    0.2126 * target[offset] as f64
        + 0.7152 * target[offset + 1] as f64
        + 0.0722 * target[offset + 2] as f64
}

fn pixel_is_effective(alpha_mask: Option<&[u8]>, index: usize) -> bool {
    alpha_mask.map(|mask| mask[index] > 0).unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_target_has_no_detail_weight() {
        let target = vec![80u8; 4 * 4 * 3];

        let weights = compute_detail_weights(4, 4, &target, None);

        assert!(weights.iter().all(|weight| *weight == 0.0));
    }

    #[test]
    fn hard_edge_creates_detail_weight_near_boundary() {
        let mut target = vec![20u8; 5 * 3 * 3];
        for y in 0..3 {
            for x in 3..5 {
                let offset = (y * 5 + x) * 3;
                target[offset] = 240;
                target[offset + 1] = 240;
                target[offset + 2] = 240;
            }
        }

        let weights = compute_detail_weights(5, 3, &target, None);

        assert!(weights[2] > 0.9);
        assert!(weights[3] > 0.9);
        assert_eq!(weights[0], 0.0);
    }

    #[test]
    fn transparent_neighbors_do_not_create_false_alpha_edge() {
        let target = vec![220u8; 3 * 3 * 3];
        let mut alpha = vec![0u8; 3 * 3];
        alpha[4] = 255;

        let weights = compute_detail_weights(3, 3, &target, Some(&alpha));

        assert_eq!(weights[4], 0.0);
        assert_eq!(weights.iter().filter(|weight| **weight > 0.0).count(), 0);
    }

    #[test]
    fn tile_detail_uses_max_weight_in_tile() {
        let weights = vec![0.0, 0.2, 0.0, 0.9, 0.1, 0.0];

        let tile_weights = compute_tile_detail_weights(3, 2, 2, 2, &weights);

        assert!((tile_weights[0] - 0.9).abs() < 0.00001);
        assert_eq!(tile_weights[1], 0.0);
    }

    #[test]
    fn detail_multiplier_is_one_without_boost() {
        let weights = vec![0.5];

        assert_eq!(detail_multiplier(&weights, 0, 0.0), 1.0);
        assert_eq!(detail_multiplier(&weights, 0, 2.0), 2.0);
    }
}
