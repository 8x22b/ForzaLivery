use crate::engine::{FastCoreEngine, STICKER_OVERLAP_MIN};
use crate::engine_detail::{
    detail_multiplier, detail_multiplier_for_weight, edge_map_purity_penalty,
    ink_protection_weight,
};
use crate::engine_math::{
    blend_channel, channel_sq, clamp_byte, pack_rgb, pixel_index, pixel_sq_error, span_pixel_count,
};
use crate::geometry::{rasterize_shape, shape_local_alpha};
use crate::search_options::{overpaint_multiplier, SearchOptions};
use crate::types::{EvaluatedCandidate, ShapeRecord, Span};

impl FastCoreEngine {
    pub(crate) fn evaluate_record(&self, shape: ShapeRecord) -> Option<EvaluatedCandidate> {
        let options = SearchOptions::default_scoring();
        self.evaluate_record_inner(
            shape,
            None,
            &options.alpha_values,
            options.effective_overpaint_penalty(),
            options.effective_edge_purity_penalty(),
            options.effective_detail_boost(),
        )
    }

    pub(crate) fn evaluate_record_for_search(
        &self,
        shape: ShapeRecord,
        options: &SearchOptions,
    ) -> Option<EvaluatedCandidate> {
        self.evaluate_record_inner(
            shape,
            None,
            &options.alpha_values,
            options.effective_overpaint_penalty(),
            options.effective_edge_purity_penalty(),
            options.effective_detail_boost(),
        )
    }

    pub(crate) fn evaluate_record_with_color(
        &self,
        shape: ShapeRecord,
        color: [u8; 4],
    ) -> Option<EvaluatedCandidate> {
        let options = SearchOptions::default_scoring();
        self.evaluate_record_inner(
            shape,
            Some(color),
            &options.alpha_values,
            options.effective_overpaint_penalty(),
            options.effective_edge_purity_penalty(),
            options.effective_detail_boost(),
        )
    }

    fn evaluate_record_inner(
        &self,
        shape: ShapeRecord,
        forced_color: Option<[u8; 4]>,
        alpha_values: &[u8],
        overpaint_penalty: f64,
        edge_purity_penalty: f64,
        detail_boost: f64,
    ) -> Option<EvaluatedCandidate> {
        if !shape.fits_canvas(self.width, self.height) {
            return None;
        }
        let (spans, bbox) = rasterize_shape(&shape, self.width, self.height);
        if spans.is_empty() {
            return None;
        }
        let body_pixels = span_pixel_count(&spans);
        if body_pixels == 0 {
            return None;
        }
        let effective_pixels = self.effective_pixel_count(&spans);
        if effective_pixels == 0 {
            return None;
        }
        if self.alpha_mask.is_some()
            && (effective_pixels as f64 / body_pixels as f64) < STICKER_OVERLAP_MIN
        {
            return None;
        }
        let (color, improvement) = match forced_color {
            Some(color) => (
                color,
                self.improvement_for_color(&shape, &spans, color, edge_purity_penalty),
            ),
            None => self.best_color_for_spans(
                &shape,
                &spans,
                alpha_values,
                overpaint_penalty,
                edge_purity_penalty,
                detail_boost,
            ),
        };
        Some(EvaluatedCandidate {
            shape,
            color,
            improvement,
            spans,
            bbox,
            effective_pixels,
        })
    }

    fn best_color_for_spans(
        &self,
        shape: &ShapeRecord,
        spans: &[Span],
        alpha_values: &[u8],
        overpaint_penalty: f64,
        edge_purity_penalty: f64,
        detail_boost: f64,
    ) -> ([u8; 4], f64) {
        if shape_uses_local_alpha(shape) {
            let color = self.compute_optimal_gradient_color(shape, spans, detail_boost);
            let improvement = self.weighted_improvement_for_color(
                shape,
                spans,
                color,
                overpaint_penalty,
                edge_purity_penalty,
                detail_boost,
            );
            return (color, improvement);
        }
        let mut best_color = [0, 0, 0, 128];
        let mut best_improvement = f64::NEG_INFINITY;
        for alpha in alpha_values.iter().copied().filter(|value| *value > 0) {
            let color = self.compute_optimal_color(spans, alpha, detail_boost);
            let improvement = self.weighted_improvement_for_color(
                shape,
                spans,
                color,
                overpaint_penalty,
                edge_purity_penalty,
                detail_boost,
            );
            if improvement > best_improvement {
                best_color = color;
                best_improvement = improvement;
            }
        }
        if best_improvement.is_finite() {
            (best_color, best_improvement)
        } else {
            let color = self.compute_optimal_color(spans, 128, detail_boost);
            let improvement = self.weighted_improvement_for_color(
                shape,
                spans,
                color,
                overpaint_penalty,
                edge_purity_penalty,
                detail_boost,
            );
            (color, improvement)
        }
    }

    fn compute_optimal_color(&self, spans: &[Span], alpha: u8, detail_boost: f64) -> [u8; 4] {
        let alpha_f = f64::from(alpha) / 255.0;
        let inv_alpha = (1.0 - alpha_f).max(0.0);
        let mut rsum = 0.0;
        let mut gsum = 0.0;
        let mut bsum = 0.0;
        let mut count = 0.0;
        for span in spans {
            for x in span.x1..=span.x2 {
                if !self.pixel_is_effective(x, span.y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, span.y);
                let old_sq = pixel_sq_error(&self.target, &self.canvas, idx);
                let weight = detail_multiplier(
                    &self.detail_weights,
                    span.y * self.width + x,
                    detail_boost,
                    old_sq,
                );
                rsum += weight * (self.target[idx] as f64 - inv_alpha * self.canvas[idx] as f64)
                    / alpha_f;
                gsum += weight
                    * (self.target[idx + 1] as f64 - inv_alpha * self.canvas[idx + 1] as f64)
                    / alpha_f;
                bsum += weight
                    * (self.target[idx + 2] as f64 - inv_alpha * self.canvas[idx + 2] as f64)
                    / alpha_f;
                count += weight;
            }
        }
        if count < 1.0 {
            return [0, 0, 0, alpha];
        }
        [
            clamp_byte(rsum / count),
            clamp_byte(gsum / count),
            clamp_byte(bsum / count),
            alpha,
        ]
    }

    fn compute_optimal_gradient_color(
        &self,
        shape: &ShapeRecord,
        spans: &[Span],
        detail_boost: f64,
    ) -> [u8; 4] {
        let mut rsum = 0.0;
        let mut gsum = 0.0;
        let mut bsum = 0.0;
        let mut count = 0.0;
        for span in spans {
            for x in span.x1..=span.x2 {
                if !self.pixel_is_effective(x, span.y) {
                    continue;
                }
                let local_alpha = f64::from(shape_local_alpha(shape, x, span.y)) / 255.0;
                if local_alpha <= 0.0 {
                    continue;
                }
                let idx = pixel_index(self.width, x, span.y);
                let old_sq = pixel_sq_error(&self.target, &self.canvas, idx);
                let weight = detail_multiplier(
                    &self.detail_weights,
                    span.y * self.width + x,
                    detail_boost,
                    old_sq,
                );
                let weighted_alpha = weight * local_alpha;
                rsum += weighted_alpha * self.target[idx] as f64;
                gsum += weighted_alpha * self.target[idx + 1] as f64;
                bsum += weighted_alpha * self.target[idx + 2] as f64;
                count += weighted_alpha;
            }
        }
        if count <= 1e-6 {
            return [0, 0, 0, 255];
        }
        [
            clamp_byte(rsum / count),
            clamp_byte(gsum / count),
            clamp_byte(bsum / count),
            255,
        ]
    }

    fn improvement_for_color(
        &self,
        shape: &ShapeRecord,
        spans: &[Span],
        color: [u8; 4],
        edge_purity_penalty: f64,
    ) -> f64 {
        self.weighted_improvement_for_color(shape, spans, color, 1.0, edge_purity_penalty, 0.0)
    }

    fn weighted_improvement_for_color(
        &self,
        shape: &ShapeRecord,
        spans: &[Span],
        color: [u8; 4],
        overpaint_penalty: f64,
        edge_purity_penalty: f64,
        detail_boost: f64,
    ) -> f64 {
        let mut improvement = 0.0;
        for span in spans {
            for x in span.x1..=span.x2 {
                if !self.pixel_is_effective(x, span.y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, span.y);
                let old_sq = pixel_sq_error(&self.target, &self.canvas, idx);
                let local_alpha = shape_local_alpha(shape, x, span.y);
                let alpha = effective_alpha(color[3], local_alpha);
                if alpha == 0 {
                    continue;
                }
                let new_sq = if local_alpha == 255 {
                    let nr = blend_channel(self.canvas[idx], color[0], alpha);
                    let ng = blend_channel(self.canvas[idx + 1], color[1], alpha);
                    let nb = blend_channel(self.canvas[idx + 2], color[2], alpha);
                    channel_sq(self.target[idx], nr)
                        + channel_sq(self.target[idx + 1], ng)
                        + channel_sq(self.target[idx + 2], nb)
                } else {
                    gradient_pixel_error(
                        self.target[idx] as f64,
                        self.target[idx + 1] as f64,
                        self.target[idx + 2] as f64,
                        self.canvas[idx] as f64,
                        self.canvas[idx + 1] as f64,
                        self.canvas[idx + 2] as f64,
                        color,
                        local_alpha,
                    )
                };
                let target_rgb = [
                    self.target[idx] as f64,
                    self.target[idx + 1] as f64,
                    self.target[idx + 2] as f64,
                ];
                let detail_weight = self.detail_weights[span.y * self.width + x] as f64;
                let protected_edge_weight = detail_weight * ink_protection_weight(target_rgb);
                let local_alpha_weight = f64::from(alpha) / 255.0;
                let delta = old_sq - new_sq;
                let weighted_delta = if delta < 0.0 {
                    delta * overpaint_multiplier(old_sq, overpaint_penalty, protected_edge_weight)
                } else {
                    delta
                };
                let detail_multiplier =
                    detail_multiplier_for_weight(detail_weight, detail_boost, old_sq);
                let purity_penalty = edge_map_purity_penalty(
                    detail_weight,
                    new_sq,
                    local_alpha_weight,
                    edge_purity_penalty,
                );
                improvement += weighted_delta * detail_multiplier - purity_penalty;
            }
        }
        improvement
    }

    pub(crate) fn commit_candidate(&mut self, candidate: &EvaluatedCandidate) {
        for span in &candidate.spans {
            for x in span.x1..=span.x2 {
                if !self.pixel_is_effective(x, span.y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, span.y);
                let local_alpha = shape_local_alpha(&candidate.shape, x, span.y);
                let alpha = effective_alpha(candidate.color[3], local_alpha);
                if alpha == 0 {
                    continue;
                }
                let nr = blend_channel_for_shape(
                    self.canvas[idx],
                    candidate.color[0],
                    candidate.color[3],
                    local_alpha,
                );
                let ng = blend_channel_for_shape(
                    self.canvas[idx + 1],
                    candidate.color[1],
                    candidate.color[3],
                    local_alpha,
                );
                let nb = blend_channel_for_shape(
                    self.canvas[idx + 2],
                    candidate.color[2],
                    candidate.color[3],
                    local_alpha,
                );
                self.canvas[idx] = nr;
                self.canvas[idx + 1] = ng;
                self.canvas[idx + 2] = nb;
                self.canvas_packed[(span.y * self.width) + x] = pack_rgb(nr, ng, nb);
            }
        }
        self.error_sq = (self.error_sq - candidate.improvement).max(0.0);
        self.shape_count += 1;
        self.canvas_revision = self.canvas_revision.wrapping_add(1);
        self.recompute_tiles_for_candidate(candidate);
    }

    fn effective_pixel_count(&self, spans: &[Span]) -> usize {
        let mut count = 0usize;
        for span in spans {
            for x in span.x1..=span.x2 {
                if self.pixel_is_effective(x, span.y) {
                    count += 1;
                }
            }
        }
        count
    }

    pub(crate) fn pixel_is_effective(&self, x: usize, y: usize) -> bool {
        self.alpha_mask
            .as_ref()
            .map(|alpha| alpha[y * self.width + x] > 0)
            .unwrap_or(true)
    }

    pub(crate) fn rms_after(&self, improvement: f64) -> f64 {
        ((self.error_sq - improvement).max(0.0) / self.norm.max(1.0)).sqrt()
    }
}

fn shape_uses_local_alpha(shape: &ShapeRecord) -> bool {
    matches!(
        shape,
        ShapeRecord::GradientSquare { .. } | ShapeRecord::GradientTriangle { .. }
    )
}

fn effective_alpha(base_alpha: u8, local_alpha: u8) -> u8 {
    (((u16::from(base_alpha) * u16::from(local_alpha)) + 127) / 255) as u8
}

fn blend_channel_for_shape(current: u8, source: u8, base_alpha: u8, local_alpha: u8) -> u8 {
    if local_alpha == 255 {
        return blend_channel(current, source, base_alpha);
    }
    let weight = (f64::from(base_alpha) / 255.0) * (f64::from(local_alpha) / 255.0);
    (weight * source as f64 + (1.0 - weight) * current as f64).clamp(0.0, 255.0) as u8
}

fn gradient_pixel_error(
    tr: f64,
    tg: f64,
    tb: f64,
    cr: f64,
    cg: f64,
    cb: f64,
    color: [u8; 4],
    local_alpha: u8,
) -> f64 {
    let weight = (f64::from(color[3]) / 255.0) * (f64::from(local_alpha) / 255.0);
    let nr = weight * f64::from(color[0]) + (1.0 - weight) * cr;
    let ng = weight * f64::from(color[1]) + (1.0 - weight) * cg;
    let nb = weight * f64::from(color[2]) + (1.0 - weight) * cb;
    let dr = tr - nr;
    let dg = tg - ng;
    let db = tb - nb;
    dr * dr + dg * dg + db * db
}
