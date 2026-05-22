use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::engine::FastCoreEngine;
use crate::engine_math::{
    best_scored_candidate, compare_scored_candidates, select_shape_kinds,
};
use crate::types::{EvaluatedCandidate, ScoredCandidate, ShapeRecord};

impl FastCoreEngine {
    pub(crate) fn step_impl(
        &mut self,
        py: Python<'_>,
        shape_types: Vec<String>,
        random_samples: usize,
        mutated_samples: usize,
        seed: u64,
    ) -> PyResult<Option<PyObject>> {
        let kinds = select_shape_kinds(&shape_types);
        let initial_budget = random_samples.max(1);
        let mut rng = SmallRng::seed_from_u64(seed);

        let mut population = Vec::with_capacity(initial_budget);
        for _ in 0..initial_budget {
            let kind = *kinds.choose(&mut rng).unwrap();
            let focus = self.sample_focus_point(&mut rng);
            population.push(ShapeRecord::random(
                kind,
                &mut rng,
                self.width,
                self.height,
                focus,
            ));
        }

        let mut evaluated = self.evaluate_population_scores(population);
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
                next_population.push(parent.mutate(&mut rng, self.width, self.height));
            }
            evaluated = self.evaluate_population_scores(next_population);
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
    fn evaluate_population_scores(&mut self, shapes: Vec<ShapeRecord>) -> Vec<ScoredCandidate> {
        let gpu_attempt = match &mut self.search_backend {
            crate::gpu::SearchBackend::GpuPrototype(scorer) => {
                Some(scorer.evaluate(&shapes, &self.canvas_packed, self.canvas_revision))
            }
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
        self.evaluate_population_cpu(shapes)
    }

    fn evaluate_population_cpu(&self, shapes: Vec<ShapeRecord>) -> Vec<ScoredCandidate> {
        self.thread_pool.install(|| {
            shapes
                .into_par_iter()
                .filter_map(|shape| self.evaluate_record(shape).map(ScoredCandidate::from))
                .collect()
        })
    }

    fn materialize_candidate(&self, candidate: &ScoredCandidate) -> Option<EvaluatedCandidate> {
        self.evaluate_record_with_color(candidate.shape.clone(), candidate.color)
    }

    fn sample_focus_point(&self, rng: &mut SmallRng) -> (f64, f64) {
        if rng.gen_bool(0.2) {
            return self.sample_global_point(rng);
        }
        let total: f64 = self
            .tile_errors
            .iter()
            .copied()
            .filter(|value| *value > 0.0)
            .sum();
        if total <= 0.0 {
            return self.sample_global_point(rng);
        }
        let mut pick = rng.gen_range(0.0..total);
        for (index, weight) in self.tile_errors.iter().enumerate() {
            let weight = weight.max(0.0);
            if weight == 0.0 {
                continue;
            }
            if pick <= weight {
                return self.sample_point_in_tile(index, rng);
            }
            pick -= weight;
        }
        self.sample_global_point(rng)
    }
}
