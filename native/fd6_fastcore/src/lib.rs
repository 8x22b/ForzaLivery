mod engine;
mod engine_detail;
mod engine_eval;
mod engine_math;
mod engine_search;
mod engine_tiles;
mod geometry;
mod gpu;
mod pyshape;
mod search_options;
mod shape_detail;
mod types;

use engine::FastCoreEngine;
use pyo3::prelude::*;

#[pyfunction]
fn find_livery_count_hits(
    data: &[u8],
    region_base: u64,
    count_offset: u64,
    layer_counts: Vec<u16>,
) -> Vec<(usize, u16)> {
    if data.len() < 2 || layer_counts.is_empty() {
        return Vec::new();
    }

    let mut wanted = vec![false; u16::MAX as usize + 1];
    for count in layer_counts {
        wanted[count as usize] = true;
    }

    // A valid CLiveryGroup starts on an 8-byte boundary. The count field is at
    // group + count_offset, so only one byte offset out of every eight can be
    // a real hit. Filtering here avoids Python regex scans and most false hits.
    let start = count_offset
        .wrapping_sub(region_base)
        .wrapping_rem(8) as usize;
    let mut hits = Vec::new();
    let mut pos = start;
    while pos + 1 < data.len() {
        let count = u16::from_le_bytes([data[pos], data[pos + 1]]);
        if wanted[count as usize] {
            hits.push((pos, count));
        }
        pos += 8;
    }
    hits
}

#[pymodule]
fn _fd6_fastcore(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FastCoreEngine>()?;
    module.add_function(wrap_pyfunction!(find_livery_count_hits, module)?)?;
    Ok(())
}
