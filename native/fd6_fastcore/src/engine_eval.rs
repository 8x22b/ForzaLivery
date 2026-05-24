use crate::engine::{FastCoreEngine, STICKER_OVERLAP_MIN};
use crate::engine_detail::{detail_multiplier, detail_multiplier_for_weight, ink_protection_weight};
use crate::engine_math::{
    blend_channel, channel_sq, clamp_byte, pack_rgb, pixel_index, pixel_sq_error, span_pixel_count,
};
use crate::geometry::rasterize_shape;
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
            options.effective_detail_boost(),
        )
    }

    fn evaluate_record_inner(
        &self,
        shape: ShapeRecord,
        forced_color: Option<[u8; 4]>,
        alpha_values: &[u8],
        overpaint_penalty: f64,
        detail_boost: f64,
    ) -> Option<EvaluatedCandidate> {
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
            Some(color) => (color, self.improvement_for_color(&spans, color)),
            None => {
                self.best_color_for_spans(&spans, alpha_values, overpaint_penalty, detail_boost)
            }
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
        spans: &[Span],
        alpha_values: &[u8],
        overpaint_penalty: f64,
        detail_boost: f64,
    ) -> ([u8; 4], f64) {
        let mut best_color = [0, 0, 0, 128];
        let mut best_improvement = f64::NEG_INFINITY;
        for alpha in alpha_values.iter().copied().filter(|value| *value > 0) {
            let color = self.compute_optimal_color(spans, alpha, detail_boost);
            let improvement =
                self.weighted_improvement_for_color(spans, color, overpaint_penalty, detail_boost);
            if improvement > best_improvement {
                best_color = color;
                best_improvement = improvement;
            }
        }
        if best_improvement.is_finite() {
            (best_color, best_improvement)
        } else {
            let color = self.compute_optimal_color(spans, 128, detail_boost);
            let improvement =
                self.weighted_improvement_for_color(spans, color, overpaint_penalty, detail_boost);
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

    fn improvement_for_color(&self, spans: &[Span], color: [u8; 4]) -> f64 {
        self.weighted_improvement_for_color(spans, color, 1.0, 0.0)
    }

    fn weighted_improvement_for_color(
        &self,
        spans: &[Span],
        color: [u8; 4],
        overpaint_penalty: f64,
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
                let nr = blend_channel(self.canvas[idx], color[0], color[3]);
                let ng = blend_channel(self.canvas[idx + 1], color[1], color[3]);
                let nb = blend_channel(self.canvas[idx + 2], color[2], color[3]);
                let new_sq = channel_sq(self.target[idx], nr)
                    + channel_sq(self.target[idx + 1], ng)
                    + channel_sq(self.target[idx + 2], nb);
                let target_rgb = [
                    self.target[idx] as f64,
                    self.target[idx + 1] as f64,
                    self.target[idx + 2] as f64,
                ];
                let detail_weight = self.detail_weights[span.y * self.width + x] as f64;
                let protected_edge_weight = detail_weight * ink_protection_weight(target_rgb);
                let delta = old_sq - new_sq;
                let weighted_delta = if delta < 0.0 {
                    delta * overpaint_multiplier(old_sq, overpaint_penalty, protected_edge_weight)
                } else {
                    delta
                };
                improvement += weighted_delta
                    * detail_multiplier_for_weight(detail_weight, detail_boost, old_sq);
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
                let nr = blend_channel(self.canvas[idx], candidate.color[0], candidate.color[3]);
                let ng =
                    blend_channel(self.canvas[idx + 1], candidate.color[1], candidate.color[3]);
                let nb =
                    blend_channel(self.canvas[idx + 2], candidate.color[2], candidate.color[3]);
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
