mod engine;
mod engine_eval;
mod engine_math;
mod engine_search;
mod engine_tiles;
mod geometry;
mod gpu;
mod pyshape;
mod types;

use engine::FastCoreEngine;
use pyo3::prelude::*;

#[pymodule]
fn _fd6_fastcore(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FastCoreEngine>()?;
    Ok(())
}
