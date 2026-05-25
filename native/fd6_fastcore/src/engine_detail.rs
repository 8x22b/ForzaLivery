use crate::engine_math::div_ceil;

const DETAIL_NORMALIZER: f64 = 96.0;
const DETAIL_RESIDUAL_START: f64 = 256.0;
const DETAIL_RESIDUAL_FULL: f64 = 4096.0;
const EDGE_PURITY_PENALTY_SCALE: f64 = 384.0;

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
            let center_rgb = rgb_at(width, target, alpha_mask, x, y, None);
            let left_rgb = rgb_at(
                width,
                target,
                alpha_mask,
                x.saturating_sub(1),
                y,
                Some(center_rgb),
            );
            let right_rgb = rgb_at(
                width,
                target,
                alpha_mask,
                (x + 1).min(width - 1),
                y,
                Some(center_rgb),
            );
            let up_rgb = rgb_at(
                width,
                target,
                alpha_mask,
                x,
                y.saturating_sub(1),
                Some(center_rgb),
            );
            let down_rgb = rgb_at(
                width,
                target,
                alpha_mask,
                x,
                (y + 1).min(height - 1),
                Some(center_rgb),
            );
            weights[index] = detail_weight(left_rgb, right_rgb, up_rgb, down_rgb) as f32;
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

pub(crate) fn detail_line_angle_degrees(
    width: usize,
    height: usize,
    target: &[u8],
    alpha_mask: Option<&[u8]>,
    x: f64,
    y: f64,
) -> Option<f64> {
    if width == 0 || height == 0 {
        return None;
    }
    let x = x.round().clamp(0.0, width.saturating_sub(1) as f64) as usize;
    let y = y.round().clamp(0.0, height.saturating_sub(1) as f64) as usize;
    let index = y * width + x;
    if !pixel_is_effective(alpha_mask, index) {
        return None;
    }
    let center_rgb = rgb_at(width, target, alpha_mask, x, y, None);
    if ink_protection_weight(center_rgb) < 0.35 {
        return None;
    }
    let left_rgb = rgb_at(
        width,
        target,
        alpha_mask,
        x.saturating_sub(1),
        y,
        Some(center_rgb),
    );
    let right_rgb = rgb_at(
        width,
        target,
        alpha_mask,
        (x + 1).min(width - 1),
        y,
        Some(center_rgb),
    );
    let up_rgb = rgb_at(
        width,
        target,
        alpha_mask,
        x,
        y.saturating_sub(1),
        Some(center_rgb),
    );
    let down_rgb = rgb_at(
        width,
        target,
        alpha_mask,
        x,
        (y + 1).min(height - 1),
        Some(center_rgb),
    );
    let horizontal_line_score =
        rgb_distance_sq(center_rgb, up_rgb) + rgb_distance_sq(center_rgb, down_rgb);
    let vertical_line_score =
        rgb_distance_sq(center_rgb, left_rgb) + rgb_distance_sq(center_rgb, right_rgb);
    if horizontal_line_score > vertical_line_score * 1.15 && horizontal_line_score.sqrt() >= 12.0 {
        return Some(0.0);
    }
    if vertical_line_score > horizontal_line_score * 1.15 && vertical_line_score.sqrt() >= 12.0 {
        return Some(90.0);
    }
    let mut best = None;
    for (dx, dy) in [
        (-1isize, -1isize),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ] {
        let nx = x.saturating_add_signed(dx).min(width - 1);
        let ny = y.saturating_add_signed(dy).min(height - 1);
        let neighbor_rgb = rgb_at(width, target, alpha_mask, nx, ny, Some(center_rgb));
        let diff_sq = rgb_distance_sq(center_rgb, neighbor_rgb);
        if best
            .map(|(_, best_diff_sq)| diff_sq > best_diff_sq)
            .unwrap_or(true)
        {
            best = Some(((dx, dy), diff_sq));
        }
    }
    let Some(((dx, dy), diff_sq)) = best else {
        return None;
    };
    if diff_sq.sqrt() < 12.0 {
        return None;
    }
    Some(((dy as f64).atan2(dx as f64).to_degrees() + 90.0).rem_euclid(180.0))
}

pub(crate) fn detail_multiplier(
    detail_weights: &[f32],
    pixel_index: usize,
    boost: f64,
    old_error_sq: f64,
) -> f64 {
    let detail = detail_weights.get(pixel_index).copied().unwrap_or(0.0) as f64;
    detail_multiplier_for_weight(detail, boost, old_error_sq)
}

pub(crate) fn detail_multiplier_for_weight(
    detail_weight: f64,
    boost: f64,
    old_error_sq: f64,
) -> f64 {
    if boost <= 0.0 {
        return 1.0;
    }
    1.0 + boost * detail_weight.max(0.0) * detail_residual_factor(old_error_sq)
}

pub(crate) fn detail_residual_factor(old_error_sq: f64) -> f64 {
    ((old_error_sq - DETAIL_RESIDUAL_START) / (DETAIL_RESIDUAL_FULL - DETAIL_RESIDUAL_START))
        .clamp(0.0, 1.0)
}

pub(crate) fn ink_protection_weight(rgb: [f64; 3]) -> f64 {
    let luma_weight = (1.0 - luma(rgb) / 255.0).clamp(0.0, 1.0);
    let max_chan = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_chan = rgb[0].min(rgb[1]).min(rgb[2]);
    let saturation = if max_chan <= 0.0 {
        0.0
    } else {
        ((max_chan - min_chan) / max_chan).clamp(0.0, 1.0)
    };
    (luma_weight * (0.7 + 0.3 * (1.0 - saturation))).clamp(0.0, 1.0)
}

pub(crate) fn edge_map_purity_penalty(
    detail_weight: f64,
    new_error_sq: f64,
    local_alpha_weight: f64,
    penalty: f64,
) -> f64 {
    if penalty <= 0.0 || detail_weight <= 0.0 || local_alpha_weight <= 0.0 {
        return 0.0;
    }
    let edge_weight = detail_weight.clamp(0.0, 1.0);
    let alpha_weight = local_alpha_weight.clamp(0.0, 1.0);
    let unresolved = detail_residual_factor(new_error_sq);
    if unresolved <= 0.0 {
        return 0.0;
    }
    penalty * EDGE_PURITY_PENALTY_SCALE * edge_weight * edge_weight * unresolved * alpha_weight
}

fn detail_weight(left: [f64; 3], right: [f64; 3], up: [f64; 3], down: [f64; 3]) -> f64 {
    let luma_gx = luma(right) - luma(left);
    let luma_gy = luma(down) - luma(up);
    let luma_weight =
        ((luma_gx * luma_gx + luma_gy * luma_gy).sqrt() / DETAIL_NORMALIZER).clamp(0.0, 1.0);

    let rgb_gx_sq =
        (right[0] - left[0]).powi(2) + (right[1] - left[1]).powi(2) + (right[2] - left[2]).powi(2);
    let rgb_gy_sq =
        (down[0] - up[0]).powi(2) + (down[1] - up[1]).powi(2) + (down[2] - up[2]).powi(2);
    let rgb_weight =
        ((rgb_gx_sq + rgb_gy_sq).sqrt() / (DETAIL_NORMALIZER * 3.0_f64.sqrt())).clamp(0.0, 1.0);

    luma_weight.max(rgb_weight)
}

fn rgb_distance_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn rgb_at(
    width: usize,
    target: &[u8],
    alpha_mask: Option<&[u8]>,
    x: usize,
    y: usize,
    fallback: Option<[f64; 3]>,
) -> [f64; 3] {
    let index = y * width + x;
    if !pixel_is_effective(alpha_mask, index) {
        return fallback.unwrap_or([0.0, 0.0, 0.0]);
    }
    let offset = index * 3;
    [
        target[offset] as f64,
        target[offset + 1] as f64,
        target[offset + 2] as f64,
    ]
}

fn luma(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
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
    fn chroma_edge_creates_detail_weight_even_when_luma_is_close() {
        let left = [0u8, 100, 0];
        let right = [255u8, 24, 0];
        let mut target = vec![0u8; 5 * 3 * 3];
        for y in 0..3 {
            for x in 0..5 {
                let color = if x < 3 { left } else { right };
                let offset = (y * 5 + x) * 3;
                target[offset] = color[0];
                target[offset + 1] = color[1];
                target[offset + 2] = color[2];
            }
        }

        let weights = compute_detail_weights(5, 3, &target, None);

        assert!(weights[2] > 0.9);
        assert!(weights[3] > 0.9);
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
    fn detail_line_angle_follows_horizontal_dark_stroke() {
        let mut target = vec![240u8; 5 * 5 * 3];
        for x in 0..5 {
            let offset = (2 * 5 + x) * 3;
            target[offset] = 10;
            target[offset + 1] = 10;
            target[offset + 2] = 10;
        }

        let angle = detail_line_angle_degrees(5, 5, &target, None, 2.0, 2.0)
            .expect("horizontal stroke should produce a line angle");

        assert!(angle <= 5.0 || angle >= 175.0);
    }

    #[test]
    fn detail_line_angle_follows_vertical_dark_stroke() {
        let mut target = vec![240u8; 5 * 5 * 3];
        for y in 0..5 {
            let offset = (y * 5 + 2) * 3;
            target[offset] = 10;
            target[offset + 1] = 10;
            target[offset + 2] = 10;
        }

        let angle = detail_line_angle_degrees(5, 5, &target, None, 2.0, 2.0)
            .expect("vertical stroke should produce a line angle");

        assert!((angle - 90.0).abs() <= 5.0);
    }

    #[test]
    fn detail_line_angle_skips_bright_highlight_edges() {
        let mut target = vec![15u8; 5 * 5 * 3];
        for y in 0..5 {
            let offset = (y * 5 + 2) * 3;
            target[offset] = 235;
            target[offset + 1] = 235;
            target[offset + 2] = 235;
        }

        assert!(detail_line_angle_degrees(5, 5, &target, None, 2.0, 2.0).is_none());
    }

    #[test]
    fn detail_multiplier_is_one_without_boost() {
        let weights = vec![0.5];

        assert_eq!(
            detail_multiplier(&weights, 0, 0.0, DETAIL_RESIDUAL_FULL),
            1.0
        );
        assert_eq!(
            detail_multiplier(&weights, 0, 2.0, DETAIL_RESIDUAL_FULL),
            2.0
        );
        assert_eq!(detail_multiplier(&weights, 0, 2.0, 0.0), 1.0);
    }

    #[test]
    fn detail_multiplier_for_weight_matches_indexed_multiplier() {
        let weights = vec![0.25, 0.75];

        assert_eq!(
            detail_multiplier(&weights, 1, 1.5, DETAIL_RESIDUAL_FULL),
            detail_multiplier_for_weight(0.75, 1.5, DETAIL_RESIDUAL_FULL)
        );
    }

    #[test]
    fn residual_factor_gates_low_error_detail_boost() {
        assert_eq!(detail_residual_factor(0.0), 0.0);
        assert_eq!(detail_residual_factor(DETAIL_RESIDUAL_START), 0.0);
        assert!(detail_residual_factor(DETAIL_RESIDUAL_FULL * 0.5) > 0.0);
        assert_eq!(detail_residual_factor(DETAIL_RESIDUAL_FULL), 1.0);
    }

    #[test]
    fn ink_protection_prefers_dark_neutral_pixels_over_bright_highlights() {
        let dark_ink = ink_protection_weight([20.0, 20.0, 20.0]);
        let bright_highlight = ink_protection_weight([230.0, 230.0, 230.0]);

        assert!(dark_ink > 0.8);
        assert!(bright_highlight < 0.2);
    }

    #[test]
    fn edge_map_purity_penalty_is_zero_for_flat_or_resolved_pixels() {
        assert_eq!(edge_map_purity_penalty(0.0, 5000.0, 1.0, 1.0), 0.0);
        assert_eq!(edge_map_purity_penalty(1.0, 0.0, 1.0, 1.0), 0.0);
        assert_eq!(edge_map_purity_penalty(1.0, 5000.0, 0.0, 1.0), 0.0);
        assert_eq!(edge_map_purity_penalty(1.0, 5000.0, 1.0, 0.0), 0.0);
    }

    #[test]
    fn edge_map_purity_penalty_prefers_unresolved_edge_crossings() {
        let flat = edge_map_purity_penalty(0.1, 5000.0, 1.0, 1.0);
        let edge = edge_map_purity_penalty(1.0, 5000.0, 1.0, 1.0);
        let resolved = edge_map_purity_penalty(1.0, 128.0, 1.0, 1.0);

        assert!(edge > flat);
        assert!(edge > resolved);
        assert!(resolved >= 0.0);
    }
}
