use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::engine_detail::{compute_detail_weights, compute_tile_detail_weights};
use crate::engine_math::{alpha_norm, div_ceil, full_error_sq, pack_rgb_pixels};
use crate::gpu::SearchBackend;

pub(crate) const STICKER_OVERLAP_MIN: f64 = 0.995;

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
    pub(crate) tile_detail_errors: Vec<f64>,
    pub(crate) detail_weights: Vec<f32>,
    pub(crate) tile_detail_weights: Vec<f64>,
    pub(crate) shape_count: usize,
    pub(crate) search_backend: SearchBackend,
    pub(crate) canvas_packed: Vec<u32>,
    pub(crate) canvas_revision: u64,
    pub(crate) thread_pool: rayon::ThreadPool,
}

#[pymethods]
impl FastCoreEngine {
    #[new]
    #[pyo3(signature = (target_bytes, width, height, initial_canvas_bytes, max_threads, alpha_bytes=None, backend=None))]
    fn new(
        target_bytes: Vec<u8>,
        width: usize,
        height: usize,
        initial_canvas_bytes: Vec<u8>,
        max_threads: usize,
        alpha_bytes: Option<Vec<u8>>,
        backend: Option<String>,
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

        let requested_backend = backend.unwrap_or_else(|| "cpu".to_string());
        if !matches!(requested_backend.as_str(), "auto" | "cpu" | "gpu") {
            return Err(PyValueError::new_err(format!(
                "unsupported backend '{requested_backend}' (expected auto/cpu/gpu)"
            )));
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
        let search_backend = SearchBackend::new(
            requested_backend.as_str(),
            width,
            height,
            &target_bytes,
            &initial_canvas_bytes,
            alpha_bytes.as_deref(),
        );
        let canvas_packed = pack_rgb_pixels(&initial_canvas_bytes);
        let detail_weights =
            compute_detail_weights(width, height, &target_bytes, alpha_bytes.as_deref());
        let tile_detail_weights =
            compute_tile_detail_weights(width, height, tile_size, tiles_x, &detail_weights);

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
            tile_detail_errors: vec![0.0; tiles_x * tiles_y],
            detail_weights,
            tile_detail_weights,
            shape_count: 0,
            search_backend,
            canvas_packed,
            canvas_revision: 0,
            thread_pool,
        };
        engine.recompute_all_tiles();
        Ok(engine)
    }

    pub(crate) fn current_rms(&self) -> f64 {
        (self.error_sq.max(0.0) / self.norm.max(1.0)).sqrt()
    }

    fn canvas_bytes<'py>(&self, py: Python<'py>) -> Py<PyBytes> {
        PyBytes::new_bound(py, &self.canvas).into()
    }

    fn shape_count(&self) -> usize {
        self.shape_count
    }

    fn backend_name(&self) -> &str {
        self.search_backend.name()
    }

    fn evaluate_shape(&self, py: Python<'_>, shape: &Bound<'_, PyDict>) -> PyResult<PyObject> {
        let record = crate::types::ShapeRecord::from_pydict(shape)?;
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
        let record = crate::types::ShapeRecord::from_pydict(shape)?;
        let candidate = if optimize_color {
            self.evaluate_record(record)
        } else {
            let color = crate::types::ShapeRecord::color_from_pydict(shape)?;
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

    #[pyo3(signature = (
        shape_types,
        random_samples,
        mutated_samples,
        seed,
        local_refine_samples=0,
        detail_progress=0.0,
        detail_phases=false,
        overpaint_penalty=1.0,
        detail_boost=0.0,
        alpha_values=None,
        edge_purity_penalty=0.0
    ))]
    fn step(
        &mut self,
        py: Python<'_>,
        shape_types: Vec<String>,
        random_samples: usize,
        mutated_samples: usize,
        seed: u64,
        local_refine_samples: usize,
        detail_progress: f64,
        detail_phases: bool,
        overpaint_penalty: f64,
        detail_boost: f64,
        alpha_values: Option<Vec<u8>>,
        edge_purity_penalty: f64,
    ) -> PyResult<Option<PyObject>> {
        let options = crate::search_options::SearchOptions::new(
            alpha_values,
            local_refine_samples,
            detail_progress,
            detail_phases,
            overpaint_penalty,
            edge_purity_penalty,
            detail_boost,
        );
        self.step_impl(
            py,
            shape_types,
            random_samples,
            mutated_samples,
            seed,
            &options,
        )
    }
}
