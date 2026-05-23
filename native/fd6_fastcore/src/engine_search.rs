use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::engine::FastCoreEngine;
use crate::engine_math::{best_scored_candidate, compare_scored_candidates, select_shape_kinds};
use crate::search_options::SearchOptions;
use crate::types::{EvaluatedCandidate, ScoredCandidate, ShapeKind, ShapeRecord};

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
        let detail_kinds = detail_kind_pool(&kinds);
        let initial_budget = random_samples.max(1);
        let mut rng = SmallRng::seed_from_u64(seed);

        let mut population = Vec::with_capacity(initial_budget);
        for _ in 0..initial_budget {
            let use_micro_detail = rng.gen_bool(options.micro_detail_chance());
            let kind = choose_kind(&kinds, &detail_kinds, &mut rng, use_micro_detail)?;
            let focus = self.sample_focus_point(
                &mut rng,
                options.global_focus_chance(),
                options.detail_focus_boost(),
                use_micro_detail,
            );
            let shape = if use_micro_detail {
                ShapeRecord::random_detail_scaled(
                    kind,
                    &mut rng,
                    self.width,
                    self.height,
                    focus,
                    options.micro_detail_size_scale(),
                )
            } else {
                ShapeRecord::random_scaled(
                    kind,
                    &mut rng,
                    self.width,
                    self.height,
                    focus,
                    options.random_size_scale(),
                )
            };
            population.push(shape);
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
        let gpu_attempt = match &mut self.search_backend {
            crate::gpu::SearchBackend::GpuPrototype(scorer) => Some(scorer.evaluate(
                &shapes,
                &self.canvas_packed,
                self.canvas_revision,
                &options.alpha_values,
                options.effective_overpaint_penalty(),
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
        detail_boost: f64,
        use_micro_detail: bool,
    ) -> (f64, f64) {
        let global_chance = if use_micro_detail {
            global_chance * 0.35
        } else {
            global_chance
        };
        if rng.gen_bool(global_chance.clamp(0.0, 1.0)) {
            return self.sample_global_point(rng);
        }
        let boost = detail_boost.max(0.0);
        let total: f64 = self
            .tile_errors
            .iter()
            .enumerate()
            .map(|(index, error)| self.detail_weighted_tile_error(index, *error, boost))
            .sum();
        if total <= 0.0 {
            return self.sample_global_point(rng);
        }
        let mut pick = rng.gen_range(0.0..total);
        for (index, error) in self.tile_errors.iter().enumerate() {
            let weight = self.detail_weighted_tile_error(index, *error, boost);
            if weight == 0.0 {
                continue;
            }
            if pick <= weight {
                return self.sample_point_in_tile_for_mode(index, rng, use_micro_detail);
            }
            pick -= weight;
        }
        self.sample_global_point(rng)
    }

    fn sample_point_in_tile_for_mode(
        &self,
        index: usize,
        rng: &mut SmallRng,
        use_micro_detail: bool,
    ) -> (f64, f64) {
        if !use_micro_detail {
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
            let weight = self.detail_weights[y * self.width + x];
            if best
                .map(|(_, _, best_weight)| weight > best_weight)
                .unwrap_or(true)
            {
                best = Some((x, y, weight));
            }
        }
        if let Some((x, y, weight)) = best {
            if weight > 0.0 {
                return (
                    (x as f64 + rng.gen_range(0.0..1.0)).min(self.width as f64 - 0.001),
                    (y as f64 + rng.gen_range(0.0..1.0)).min(self.height as f64 - 0.001),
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
        error.max(0.0) * (1.0 + detail_boost * detail_weight)
    }
}

fn detail_kind_pool(kinds: &[ShapeKind]) -> Vec<ShapeKind> {
    let mut pool = Vec::new();
    push_kind_weighted(&mut pool, kinds, ShapeKind::Line, 7);
    push_kind_weighted(&mut pool, kinds, ShapeKind::RotatedRectangle, 5);
    push_kind_weighted(&mut pool, kinds, ShapeKind::RotatedEllipse, 3);
    push_kind_weighted(&mut pool, kinds, ShapeKind::Triangle, 2);
    push_kind_weighted(&mut pool, kinds, ShapeKind::Ellipse, 1);
    push_kind_weighted(&mut pool, kinds, ShapeKind::Circle, 1);
    push_kind_weighted(&mut pool, kinds, ShapeKind::Rectangle, 1);
    pool
}

fn push_kind_weighted(
    pool: &mut Vec<ShapeKind>,
    kinds: &[ShapeKind],
    kind: ShapeKind,
    count: usize,
) {
    if kinds.contains(&kind) {
        pool.extend(std::iter::repeat(kind).take(count));
    }
}

fn choose_kind(
    kinds: &[ShapeKind],
    detail_kinds: &[ShapeKind],
    rng: &mut SmallRng,
    use_micro_detail: bool,
) -> PyResult<ShapeKind> {
    let pool = if use_micro_detail && !detail_kinds.is_empty() {
        detail_kinds
    } else {
        kinds
    };
    pool.choose(rng)
        .copied()
        .ok_or_else(|| PyRuntimeError::new_err("shape kind pool unexpectedly empty"))
}
