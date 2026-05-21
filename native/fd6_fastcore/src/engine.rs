use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::engine_math::{
    alpha_norm, best_candidate, blend_channel, channel_sq, clamp_byte, compare_candidates,
    div_ceil, full_error_sq, pixel_index, pixel_sq_error, select_shape_kinds, span_pixel_count,
};
use crate::geometry::rasterize_shape;
use crate::types::{EvaluatedCandidate, ShapeRecord, Span};

const STICKER_OVERLAP_MIN: f64 = 0.995;

#[pyclass]
pub struct FastCoreEngine {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) target: Vec<u8>,
    pub(crate) canvas: Vec<u8>,
    pub(crate) alpha_mask: Option<Vec<u8>>,
    pub(crate) error_sq: f64,
    pub(crate) norm: f64,
    pub(crate) tile_size: usize,
    pub(crate) tiles_x: usize,
    pub(crate) tile_errors: Vec<f64>,
    pub(crate) shape_count: usize,
    thread_pool: rayon::ThreadPool,
}

#[pymethods]
impl FastCoreEngine {
    #[new]
    #[pyo3(signature = (target_bytes, width, height, initial_canvas_bytes, max_threads, alpha_bytes=None))]
    fn new(
        target_bytes: Vec<u8>,
        width: usize,
        height: usize,
        initial_canvas_bytes: Vec<u8>,
        max_threads: usize,
        alpha_bytes: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
        if target_bytes.len() != pixel_count * 3 {
            return Err(PyValueError::new_err(
                "target_bytes has an unexpected length",
            ));
        }
        if initial_canvas_bytes.len() != pixel_count * 3 {
            return Err(PyValueError::new_err(
                "initial_canvas_bytes has an unexpected length",
            ));
        }
        if let Some(alpha) = &alpha_bytes {
            if alpha.len() != pixel_count {
                return Err(PyValueError::new_err(
                    "alpha_bytes has an unexpected length",
                ));
            }
        }

        let threads = if max_threads > 0 {
            max_threads
        } else {
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1)
        };
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map_err(|err| PyRuntimeError::new_err(format!("failed to build rayon pool: {err}")))?;

        let norm = alpha_norm(width, height, alpha_bytes.as_deref());
        let error_sq = full_error_sq(
            width,
            height,
            &target_bytes,
            &initial_canvas_bytes,
            alpha_bytes.as_deref(),
        );
        let tile_size = if width.max(height) < 256 { 16 } else { 32 };
        let tiles_x = div_ceil(width, tile_size);
        let tiles_y = div_ceil(height, tile_size);

        let mut engine = Self {
            width,
            height,
            target: target_bytes,
            canvas: initial_canvas_bytes,
            alpha_mask: alpha_bytes,
            error_sq,
            norm,
            tile_size,
            tiles_x,
            tile_errors: vec![0.0; tiles_x * tiles_y],
            shape_count: 0,
            thread_pool,
        };
        engine.recompute_all_tiles();
        Ok(engine)
    }

    fn current_rms(&self) -> f64 {
        (self.error_sq.max(0.0) / self.norm.max(1.0)).sqrt()
    }

    fn canvas_bytes<'py>(&self, py: Python<'py>) -> Py<PyBytes> {
        PyBytes::new_bound(py, &self.canvas).into()
    }

    fn shape_count(&self) -> usize {
        self.shape_count
    }

    fn evaluate_shape(&self, py: Python<'_>, shape: &Bound<'_, PyDict>) -> PyResult<PyObject> {
        let record = ShapeRecord::from_pydict(shape)?;
        let candidate = self
            .evaluate_record(record)
            .ok_or_else(|| PyValueError::new_err("shape could not be rasterized or scored"))?;
        candidate.shape.to_pydict(
            py,
            candidate.color,
            Some(candidate.improvement),
            Some(self.rms_after(candidate.improvement)),
            Some(self.shape_count + 1),
            Some(candidate.effective_pixels),
        )
    }

    fn commit_shape(
        &mut self,
        py: Python<'_>,
        shape: &Bound<'_, PyDict>,
        optimize_color: bool,
    ) -> PyResult<PyObject> {
        let record = ShapeRecord::from_pydict(shape)?;
        let candidate = if optimize_color {
            self.evaluate_record(record)
        } else {
            let color = ShapeRecord::color_from_pydict(shape)?;
            self.evaluate_record_with_color(record, color)
        }
        .ok_or_else(|| PyValueError::new_err("shape could not be committed"))?;
        self.commit_candidate(&candidate);
        candidate.shape.to_pydict(
            py,
            candidate.color,
            Some(candidate.improvement),
            Some(self.current_rms()),
            Some(self.shape_count),
            Some(candidate.effective_pixels),
        )
    }

    fn step(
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

        let mut evaluated = self.evaluate_population(population);
        let mut best = best_candidate(&evaluated);
        let mut remaining = mutated_samples.max(1);
        while remaining > 0 && !evaluated.is_empty() {
            evaluated.sort_by(|left, right| compare_candidates(right, left));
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
            evaluated = self.evaluate_population(next_population);
            if let Some(candidate) = best_candidate(&evaluated) {
                if best
                    .as_ref()
                    .map(|current| candidate.improvement > current.improvement)
                    .unwrap_or(true)
                {
                    best = Some(candidate);
                }
            }
        }

        let Some(candidate) = best else {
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
    fn evaluate_population(&self, shapes: Vec<ShapeRecord>) -> Vec<EvaluatedCandidate> {
        self.thread_pool.install(|| {
            shapes
                .into_par_iter()
                .filter_map(|shape| self.evaluate_record(shape))
                .collect()
        })
    }

    fn evaluate_record(&self, shape: ShapeRecord) -> Option<EvaluatedCandidate> {
        self.evaluate_record_inner(shape, None)
    }

    fn evaluate_record_with_color(
        &self,
        shape: ShapeRecord,
        color: [u8; 4],
    ) -> Option<EvaluatedCandidate> {
        self.evaluate_record_inner(shape, Some(color))
    }

    fn evaluate_record_inner(
        &self,
        shape: ShapeRecord,
        forced_color: Option<[u8; 4]>,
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
        let color = forced_color.unwrap_or_else(|| self.compute_optimal_color(&spans, 128));
        let improvement = self.improvement_for_color(&spans, color);
        Some(EvaluatedCandidate {
            shape,
            color,
            improvement,
            spans,
            bbox,
            effective_pixels,
        })
    }

    fn compute_optimal_color(&self, spans: &[Span], alpha: u8) -> [u8; 4] {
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
                rsum += (self.target[idx] as f64 - inv_alpha * self.canvas[idx] as f64) / alpha_f;
                gsum += (self.target[idx + 1] as f64 - inv_alpha * self.canvas[idx + 1] as f64)
                    / alpha_f;
                bsum += (self.target[idx + 2] as f64 - inv_alpha * self.canvas[idx + 2] as f64)
                    / alpha_f;
                count += 1.0;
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
                improvement += old_sq - new_sq;
            }
        }
        improvement
    }

    fn commit_candidate(&mut self, candidate: &EvaluatedCandidate) {
        for span in &candidate.spans {
            for x in span.x1..=span.x2 {
                if !self.pixel_is_effective(x, span.y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, span.y);
                self.canvas[idx] =
                    blend_channel(self.canvas[idx], candidate.color[0], candidate.color[3]);
                self.canvas[idx + 1] =
                    blend_channel(self.canvas[idx + 1], candidate.color[1], candidate.color[3]);
                self.canvas[idx + 2] =
                    blend_channel(self.canvas[idx + 2], candidate.color[2], candidate.color[3]);
            }
        }
        self.error_sq = (self.error_sq - candidate.improvement).max(0.0);
        self.shape_count += 1;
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

    fn rms_after(&self, improvement: f64) -> f64 {
        ((self.error_sq - improvement).max(0.0) / self.norm.max(1.0)).sqrt()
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
