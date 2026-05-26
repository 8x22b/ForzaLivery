use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::engine::FastCoreEngine;
use crate::engine_detail::detail_line_angle_degrees;
use crate::engine_math::{
    best_scored_candidate, compare_scored_candidates, pixel_index, pixel_sq_error,
    select_shape_kinds,
};
use crate::search_options::SearchOptions;
use crate::types::{EvaluatedCandidate, ScoredCandidate, ShapeKind, ShapeRecord};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FocusMode {
    Global,
    Tile,
    UnresolvedDetail,
}

impl FastCoreEngine {
    pub(crate) fn step_impl(
        &mut self,
        py: Python<'_>,
        shape_types: Vec<String>,
        random_samples: usize,
        mutated_samples: usize,
        seed: u64,
        options: &SearchOptions,
    ) -> PyResult<Option<PyObject>> {
        let kinds = select_shape_kinds(&shape_types);
        let detail_kinds: Vec<ShapeKind> = kinds
            .iter()
            .copied()
            .filter(|kind| matches!(kind, ShapeKind::Line | ShapeKind::RotatedRectangle))
            .collect();
        let initial_budget = random_samples.max(1);
        let mut rng = SmallRng::seed_from_u64(seed);
        let effective_detail_boost = options.effective_detail_boost();
        let global_focus_chance = options.global_focus_chance();
        let unresolved_detail_focus_chance = options.unresolved_detail_focus_chance();

        let mut population = Vec::with_capacity(initial_budget);
        for _ in 0..initial_budget {
            let (focus, focus_mode) = self.sample_focus_point(
                &mut rng,
                global_focus_chance,
                unresolved_detail_focus_chance,
                effective_detail_boost,
            );
            let kind_pool = if focus_mode == FocusMode::UnresolvedDetail && !detail_kinds.is_empty()
            {
                &detail_kinds
            } else {
                &kinds
            };
            let kind = *kind_pool
                .choose(&mut rng)
                .ok_or_else(|| PyRuntimeError::new_err("shape kind pool unexpectedly empty"))?;
            let size_scale = options.random_size_scale()
                * if focus_mode == FocusMode::UnresolvedDetail {
                    options.unresolved_detail_size_scale()
                } else {
                    1.0
                };
            let shape = ShapeRecord::random_scaled(
                kind,
                &mut rng,
                self.width,
                self.height,
                focus,
                size_scale.max(0.08),
            );
            population.push(self.guide_line_candidate(
                shape,
                kind,
                focus,
                &mut rng,
                effective_detail_boost,
            ));
        }

        let mut evaluated = self.evaluate_population_scores(population, options);
        let mut best = best_scored_candidate(&evaluated);
        let mut remaining = mutated_samples.max(1);
        while remaining > 0 && !evaluated.is_empty() {
            evaluated.sort_by(|left, right| compare_scored_candidates(right, left));
            let survivor_count = ((evaluated.len() + 9) / 10).max(1);
            let survivors: Vec<ShapeRecord> = evaluated
                .iter()
                .take(survivor_count)
                .map(|candidate| candidate.shape.clone())
                .collect();
            let generation = remaining.min(initial_budget);
            remaining -= generation;
            let mut next_population = Vec::with_capacity(generation);
            for _ in 0..generation {
                let parent = survivors
                    .choose(&mut rng)
                    .ok_or_else(|| PyRuntimeError::new_err("survivor pool unexpectedly empty"))?;
                next_population.push(parent.mutate_scaled(
                    &mut rng,
                    self.width,
                    self.height,
                    options.mutation_scale(),
                ));
            }
            evaluated = self.evaluate_population_scores(next_population, options);
            if let Some(candidate) = best_scored_candidate(&evaluated) {
                if best
                    .as_ref()
                    .map(|current| candidate.improvement > current.improvement)
                    .unwrap_or(true)
                {
                    best = Some(candidate);
                }
            }
        }

        let Some(best_scored) = best else {
            return Ok(None);
        };
        if best_scored.improvement <= 0.0 {
            return Ok(None);
        }
        let best_scored = self.refine_candidate(best_scored, &mut rng, options);
        let Some(candidate) = self.materialize_candidate(&best_scored) else {
            return Ok(None);
        };
        if candidate.improvement <= 0.0 {
            return Ok(None);
        }
        self.commit_candidate(&candidate);
        Ok(Some(candidate.shape.to_pydict(
            py,
            candidate.color,
            Some(candidate.improvement),
            Some(self.current_rms()),
            Some(self.shape_count),
            Some(candidate.effective_pixels),
        )?))
    }
}

impl FastCoreEngine {
    fn evaluate_population_scores(
        &mut self,
        shapes: Vec<ShapeRecord>,
        options: &SearchOptions,
    ) -> Vec<ScoredCandidate> {
        let shapes: Vec<ShapeRecord> = shapes
            .into_iter()
            .filter(|shape| shape.fits_canvas(self.width, self.height))
            .collect();
        if shapes.is_empty() {
            return Vec::new();
        }
        let gpu_attempt = match &mut self.search_backend {
            crate::gpu::SearchBackend::GpuPrototype(scorer) => Some(scorer.evaluate(
                &shapes,
                &self.canvas_packed,
                self.canvas_revision,
                &options.alpha_values,
                options.effective_overpaint_penalty(),
                options.effective_edge_purity_penalty(),
                options.effective_detail_boost(),
            )),
            crate::gpu::SearchBackend::Cpu => None,
        };
        if let Some(result) = gpu_attempt {
            match result {
                Ok(scored) => return scored,
                Err(_err) => {
                    self.search_backend = crate::gpu::SearchBackend::Cpu;
                }
            }
        }
        self.evaluate_population_cpu(shapes, options)
    }

    fn evaluate_population_cpu(
        &self,
        shapes: Vec<ShapeRecord>,
        options: &SearchOptions,
    ) -> Vec<ScoredCandidate> {
        self.thread_pool.install(|| {
            shapes
                .into_par_iter()
                .filter_map(|shape| {
                    self.evaluate_record_for_search(shape, options)
                        .map(ScoredCandidate::from)
                })
                .collect()
        })
    }

    fn materialize_candidate(&self, candidate: &ScoredCandidate) -> Option<EvaluatedCandidate> {
        self.evaluate_record_with_color(candidate.shape.clone(), candidate.color)
    }

    fn refine_candidate(
        &mut self,
        initial: ScoredCandidate,
        rng: &mut SmallRng,
        options: &SearchOptions,
    ) -> ScoredCandidate {
        if options.local_refine_samples == 0 {
            return initial;
        }
        let mut best = initial;
        let rounds = options.local_refine_samples.min(3).max(1);
        let per_round = (options.local_refine_samples + rounds - 1) / rounds;
        for _ in 0..rounds {
            let mut population = Vec::with_capacity(per_round);
            population.push(best.shape.clone());
            for _ in 1..per_round {
                population.push(best.shape.mutate_scaled(
                    rng,
                    self.width,
                    self.height,
                    options.local_mutation_scale(),
                ));
            }
            if let Some(candidate) =
                best_scored_candidate(&self.evaluate_population_scores(population, options))
            {
                if candidate.improvement > best.improvement {
                    best = candidate;
                }
            }
        }
        best
    }

    fn sample_focus_point(
        &self,
        rng: &mut SmallRng,
        global_chance: f64,
        unresolved_detail_chance: f64,
        detail_boost: f64,
    ) -> ((f64, f64), FocusMode) {
        if rng.gen_bool(unresolved_detail_chance.clamp(0.0, 1.0)) {
            return (
                self.sample_unresolved_detail_focus_point(rng, detail_boost),
                FocusMode::UnresolvedDetail,
            );
        }
        if rng.gen_bool(global_chance.clamp(0.0, 1.0)) {
            return (self.sample_global_point(rng), FocusMode::Global);
        }
        let boost = detail_boost.max(0.0);
        let total: f64 = self
            .tile_errors
            .iter()
            .enumerate()
            .map(|(index, error)| self.detail_weighted_tile_error(index, *error, boost))
            .sum();
        if total <= 0.0 {
            return (self.sample_global_point(rng), FocusMode::Global);
        }
        let mut pick = rng.gen_range(0.0..total);
        for (index, error) in self.tile_errors.iter().enumerate() {
            let weight = self.detail_weighted_tile_error(index, *error, boost);
            if weight == 0.0 {
                continue;
            }
            if pick <= weight {
                return (
                    self.sample_detail_point_in_tile(index, rng, boost),
                    FocusMode::Tile,
                );
            }
            pick -= weight;
        }
        (self.sample_global_point(rng), FocusMode::Global)
    }

    fn sample_unresolved_detail_focus_point(
        &self,
        rng: &mut SmallRng,
        detail_boost: f64,
    ) -> (f64, f64) {
        if detail_boost <= 0.0 {
            return self.sample_global_point(rng);
        }
        let total: f64 = self
            .tile_detail_errors
            .iter()
            .map(|error| error.max(0.0).powf(1.2))
            .sum();
        if total <= 0.0 {
            return self.sample_global_point(rng);
        }
        let mut pick = rng.gen_range(0.0..total);
        for (index, error) in self.tile_detail_errors.iter().enumerate() {
            let weight = error.max(0.0).powf(1.2);
            if weight == 0.0 {
                continue;
            }
            if pick <= weight {
                return self.sample_detail_point_in_tile(index, rng, detail_boost);
            }
            pick -= weight;
        }
        self.sample_global_point(rng)
    }

    fn sample_detail_point_in_tile(
        &self,
        index: usize,
        rng: &mut SmallRng,
        detail_boost: f64,
    ) -> (f64, f64) {
        if detail_boost <= 0.0 {
            return self.sample_point_in_tile(index, rng);
        }
        let (x0, y0, x1, y1) = self.tile_bounds(index);
        if x0 >= x1 || y0 >= y1 {
            return self.sample_global_point(rng);
        }
        let mut best = None;
        for _ in 0..16 {
            let x = rng.gen_range(x0..x1);
            let y = rng.gen_range(y0..y1);
            if !self.pixel_is_effective(x, y) {
                continue;
            }
            let pixel = y * self.width + x;
            let idx = pixel_index(self.width, x, y);
            let residual = crate::engine_detail::detail_residual_factor(pixel_sq_error(
                &self.target,
                &self.canvas,
                idx,
            ));
            let weight = self.detail_weights[pixel] as f64 * residual;
            if best
                .map(|(_, _, best_weight)| weight > best_weight)
                .unwrap_or(true)
            {
                best = Some((x, y, weight));
            }
        }
        if let Some((x, y, weight)) = best {
            if weight > 0.05 {
                return (
                    x as f64 + rng.gen_range(0.0..1.0),
                    y as f64 + rng.gen_range(0.0..1.0),
                );
            }
        }
        self.sample_point_in_tile(index, rng)
    }

    fn detail_weighted_tile_error(&self, index: usize, error: f64, detail_boost: f64) -> f64 {
        let detail_weight = self
            .tile_detail_weights
            .get(index)
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        let detail_error = self
            .tile_detail_errors
            .get(index)
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        error.max(0.0) * (1.0 + 0.25 * detail_boost * detail_weight)
            + detail_error * detail_boost * 3.0
    }

    fn guide_line_candidate(
        &self,
        shape: ShapeRecord,
        kind: ShapeKind,
        focus: (f64, f64),
        rng: &mut SmallRng,
        detail_boost: f64,
    ) -> ShapeRecord {
        if kind != ShapeKind::Line || detail_boost <= 0.0 {
            return shape;
        }
        let Some(angle) = detail_line_angle_degrees(
            self.width,
            self.height,
            &self.target,
            self.alpha_mask.as_deref(),
            focus.0,
            focus.1,
        ) else {
            return shape;
        };
        match shape {
            ShapeRecord::Line {
                x,
                y,
                half_len,
                half_thickness,
                ..
            } => ShapeRecord::Line {
                x,
                y,
                half_len,
                half_thickness,
                angle: (angle + rng.gen_range(-12.0..=12.0)).rem_euclid(180.0),
            },
            other => other,
        }
    }
}
