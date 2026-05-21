use rand::rngs::SmallRng;
use rand::Rng;

use crate::engine::FastCoreEngine;
use crate::engine_math::{pixel_index, pixel_sq_error};
use crate::types::EvaluatedCandidate;

impl FastCoreEngine {
    pub fn sample_global_point(&self, rng: &mut SmallRng) -> (f64, f64) {
        (
            rng.gen_range(0.0..self.width as f64),
            rng.gen_range(0.0..self.height as f64),
        )
    }

    pub fn sample_point_in_tile(&self, index: usize, rng: &mut SmallRng) -> (f64, f64) {
        let tx = index % self.tiles_x;
        let ty = index / self.tiles_x;
        let x0 = tx * self.tile_size;
        let y0 = ty * self.tile_size;
        let x1 = ((tx + 1) * self.tile_size).min(self.width);
        let y1 = ((ty + 1) * self.tile_size).min(self.height);
        (
            rng.gen_range(x0 as f64..x1 as f64),
            rng.gen_range(y0 as f64..y1 as f64),
        )
    }

    pub fn recompute_all_tiles(&mut self) {
        for index in 0..self.tile_errors.len() {
            self.tile_errors[index] = self.compute_tile_error(index);
        }
    }

    pub fn recompute_tiles_for_candidate(&mut self, candidate: &EvaluatedCandidate) {
        if candidate.bbox.x1 <= candidate.bbox.x0 || candidate.bbox.y1 <= candidate.bbox.y0 {
            return;
        }
        let tx0 = candidate.bbox.x0 / self.tile_size;
        let ty0 = candidate.bbox.y0 / self.tile_size;
        let tx1 = (candidate.bbox.x1 - 1) / self.tile_size;
        let ty1 = (candidate.bbox.y1 - 1) / self.tile_size;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let index = ty * self.tiles_x + tx;
                self.tile_errors[index] = self.compute_tile_error(index);
            }
        }
    }

    pub fn compute_tile_error(&self, index: usize) -> f64 {
        let tx = index % self.tiles_x;
        let ty = index / self.tiles_x;
        let x0 = tx * self.tile_size;
        let y0 = ty * self.tile_size;
        let x1 = ((tx + 1) * self.tile_size).min(self.width);
        let y1 = ((ty + 1) * self.tile_size).min(self.height);
        let mut total = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                if !self.pixel_is_effective(x, y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, y);
                total += pixel_sq_error(&self.target, &self.canvas, idx);
            }
        }
        total
    }
}
