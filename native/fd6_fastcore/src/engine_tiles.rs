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
        let (x0, y0, x1, y1) = self.tile_bounds(index);
        (
            rng.gen_range(x0 as f64..x1 as f64),
            rng.gen_range(y0 as f64..y1 as f64),
        )
    }

    pub fn tile_bounds(&self, index: usize) -> (usize, usize, usize, usize) {
        let tx = index % self.tiles_x;
        let ty = index / self.tiles_x;
        let x0 = tx * self.tile_size;
        let y0 = ty * self.tile_size;
        let x1 = ((tx + 1) * self.tile_size).min(self.width);
        let y1 = ((ty + 1) * self.tile_size).min(self.height);
        (x0, y0, x1, y1)
    }

    pub fn recompute_all_tiles(&mut self) {
        for index in 0..self.tile_errors.len() {
            let (error, detail_error) = self.compute_tile_scores(index);
            self.tile_errors[index] = error;
            self.tile_detail_errors[index] = detail_error;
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
                let (error, detail_error) = self.compute_tile_scores(index);
                self.tile_errors[index] = error;
                self.tile_detail_errors[index] = detail_error;
            }
        }
    }

    pub fn compute_tile_error(&self, index: usize) -> f64 {
        self.compute_tile_scores(index).0
    }

    fn compute_tile_scores(&self, index: usize) -> (f64, f64) {
        let (x0, y0, x1, y1) = self.tile_bounds(index);
        let mut total = 0.0;
        let mut detail_total = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                if !self.pixel_is_effective(x, y) {
                    continue;
                }
                let idx = pixel_index(self.width, x, y);
                let error = pixel_sq_error(&self.target, &self.canvas, idx);
                total += error;
                detail_total += error * self.detail_weights[y * self.width + x] as f64;
            }
        }
        (total, detail_total)
    }
}
