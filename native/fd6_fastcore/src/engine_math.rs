use std::cmp::Ordering;

use crate::types::{ScoredCandidate, ShapeKind, Span};

pub fn select_shape_kinds(shape_types: &[String]) -> Vec<ShapeKind> {
    let kinds: Vec<ShapeKind> = shape_types
        .iter()
        .filter_map(|name| ShapeKind::from_name(name))
        .collect();
    if kinds.is_empty() {
        vec![ShapeKind::RotatedEllipse]
    } else {
        kinds
    }
}

pub fn best_scored_candidate(candidates: &[ScoredCandidate]) -> Option<ScoredCandidate> {
    candidates.iter().cloned().max_by(compare_scored_candidates)
}

pub fn compare_scored_candidates(a: &ScoredCandidate, b: &ScoredCandidate) -> Ordering {
    a.improvement
        .partial_cmp(&b.improvement)
        .unwrap_or(Ordering::Equal)
}

pub fn span_pixel_count(spans: &[Span]) -> usize {
    spans
        .iter()
        .map(|span| span.x2.saturating_sub(span.x1) + 1)
        .sum()
}

pub fn div_ceil(value: usize, divisor: usize) -> usize {
    (value + divisor - 1) / divisor
}

pub fn alpha_norm(width: usize, height: usize, alpha_mask: Option<&[u8]>) -> f64 {
    match alpha_mask {
        Some(alpha) => alpha.iter().filter(|value| **value > 0).count().max(1) as f64 * 3.0,
        None => width.max(1) as f64 * height.max(1) as f64 * 3.0,
    }
}

pub fn full_error_sq(
    width: usize,
    height: usize,
    target: &[u8],
    canvas: &[u8],
    alpha_mask: Option<&[u8]>,
) -> f64 {
    let mut total = 0.0;
    for y in 0..height {
        for x in 0..width {
            if alpha_mask
                .map(|alpha| alpha[y * width + x] == 0)
                .unwrap_or(false)
            {
                continue;
            }
            let idx = pixel_index(width, x, y);
            total += pixel_sq_error(target, canvas, idx);
        }
    }
    total
}

pub fn pixel_index(width: usize, x: usize, y: usize) -> usize {
    (y * width + x) * 3
}

pub fn pixel_sq_error(target: &[u8], canvas: &[u8], idx: usize) -> f64 {
    channel_sq(target[idx], canvas[idx])
        + channel_sq(target[idx + 1], canvas[idx + 1])
        + channel_sq(target[idx + 2], canvas[idx + 2])
}

pub fn channel_sq(target: u8, current: u8) -> f64 {
    let diff = target as f64 - current as f64;
    diff * diff
}

pub fn blend_channel(current: u8, source: u8, alpha: u8) -> u8 {
    let alpha_u32 = alpha as u32;
    let current_u32 = current as u32;
    let source_u32 = source as u32;
    let blended = alpha_u32 * source_u32 + (255 - alpha_u32) * current_u32;
    (blended / 255) as u8
}

pub fn clamp_byte(value: f64) -> u8 {
    value.clamp(0.0, 255.0) as u8
}

pub fn pack_rgb(r: u8, g: u8, b: u8) -> u32 {
    r as u32 | ((g as u32) << 8) | ((b as u32) << 16)
}

pub fn pack_rgb_pixels(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(3)
        .map(|pixel| pack_rgb(pixel[0], pixel[1], pixel[2]))
        .collect()
}
