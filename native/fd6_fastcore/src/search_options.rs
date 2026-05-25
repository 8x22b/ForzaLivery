pub const MAX_ALPHA_VALUES: usize = 8;
pub const OVERPAINT_PROTECT_ERROR_SQ: f64 = 4096.0;
const DEFAULT_ALPHA: u8 = 128;

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub alpha_values: Vec<u8>,
    pub local_refine_samples: usize,
    pub detail_progress: f64,
    pub detail_phases: bool,
    pub overpaint_penalty: f64,
    pub edge_purity_penalty: f64,
    pub detail_boost: f64,
}

impl SearchOptions {
    pub fn new(
        alpha_values: Option<Vec<u8>>,
        local_refine_samples: usize,
        detail_progress: f64,
        detail_phases: bool,
        overpaint_penalty: f64,
        edge_purity_penalty: f64,
        detail_boost: f64,
    ) -> Self {
        Self {
            alpha_values: sanitize_alpha_values(alpha_values.unwrap_or_default()),
            local_refine_samples,
            detail_progress: detail_progress.clamp(0.0, 1.0),
            detail_phases,
            overpaint_penalty: overpaint_penalty.max(1.0),
            edge_purity_penalty: edge_purity_penalty.max(0.0),
            detail_boost: detail_boost.max(0.0),
        }
    }

    pub fn default_scoring() -> Self {
        Self {
            alpha_values: vec![DEFAULT_ALPHA],
            local_refine_samples: 0,
            detail_progress: 0.0,
            detail_phases: false,
            overpaint_penalty: 1.0,
            edge_purity_penalty: 0.0,
            detail_boost: 0.0,
        }
    }

    pub fn effective_edge_purity_penalty(&self) -> f64 {
        if self.edge_purity_penalty <= 0.0 {
            return 0.0;
        }
        if !self.detail_phases {
            return self.edge_purity_penalty;
        }
        let ramp = 0.45 + 0.55 * self.detail_progress;
        self.edge_purity_penalty * ramp
    }

    pub fn effective_overpaint_penalty(&self) -> f64 {
        if self.overpaint_penalty <= 1.0 {
            return 1.0;
        }
        if !self.detail_phases {
            return self.overpaint_penalty;
        }
        let ramp = 0.35 + 0.65 * self.detail_progress;
        1.0 + (self.overpaint_penalty - 1.0) * ramp
    }

    pub fn random_size_scale(&self) -> f64 {
        if !self.detail_phases {
            return 1.0;
        }
        if self.detail_progress >= 0.85 {
            0.32
        } else if self.detail_progress >= 0.45 {
            0.62
        } else {
            1.0
        }
    }

    pub fn mutation_scale(&self) -> f64 {
        if !self.detail_phases {
            return 1.0;
        }
        if self.detail_progress >= 0.85 {
            0.35
        } else if self.detail_progress >= 0.45 {
            0.65
        } else {
            1.0
        }
    }

    pub fn local_mutation_scale(&self) -> f64 {
        if !self.detail_phases {
            return 0.45;
        }
        if self.detail_progress >= 0.85 {
            0.22
        } else if self.detail_progress >= 0.45 {
            0.35
        } else {
            0.5
        }
    }

    pub fn global_focus_chance(&self) -> f64 {
        if self.detail_phases && self.detail_progress >= 0.65 {
            0.08
        } else {
            0.2
        }
    }

    pub fn unresolved_detail_focus_chance(&self) -> f64 {
        if !self.detail_phases || self.detail_boost <= 0.0 {
            return 0.0;
        }
        if self.detail_progress >= 0.92 {
            0.12
        } else {
            0.0
        }
    }

    pub fn unresolved_detail_size_scale(&self) -> f64 {
        if !self.detail_phases || self.detail_boost <= 0.0 {
            return 1.0;
        }
        if self.detail_progress >= 0.92 {
            0.38
        } else {
            1.0
        }
    }

    pub fn effective_detail_boost(&self) -> f64 {
        if self.detail_boost <= 0.0 {
            return 0.0;
        }
        if !self.detail_phases {
            return self.detail_boost;
        }
        self.detail_boost * (0.65 + 0.35 * self.detail_progress)
    }
}

pub fn overpaint_multiplier(old_error_sq: f64, penalty: f64, detail_weight: f64) -> f64 {
    if penalty <= 1.0 || old_error_sq >= OVERPAINT_PROTECT_ERROR_SQ {
        return 1.0;
    }
    let protection = (1.0 - old_error_sq / OVERPAINT_PROTECT_ERROR_SQ).clamp(0.0, 1.0);
    let edge_protection = detail_weight.clamp(0.0, 1.0);
    1.0 + (penalty - 1.0) * protection * (1.0 + edge_protection)
}

fn sanitize_alpha_values(values: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().min(MAX_ALPHA_VALUES));
    for value in values {
        if value == 0 || out.contains(&value) {
            continue;
        }
        out.push(value);
        if out.len() == MAX_ALPHA_VALUES {
            break;
        }
    }
    if out.is_empty() {
        out.push(DEFAULT_ALPHA);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_options_keep_default_alpha_when_empty() {
        let options = SearchOptions::new(Some(Vec::new()), 0, 0.0, false, 1.0, 0.0, 0.0);

        assert_eq!(options.alpha_values, vec![DEFAULT_ALPHA]);
    }

    #[test]
    fn search_options_deduplicate_and_limit_alphas() {
        let options = SearchOptions::new(
            Some(vec![96, 128, 128, 180, 220, 255, 64, 32, 16, 8]),
            0,
            0.0,
            false,
            1.0,
            0.0,
            0.0,
        );

        assert_eq!(
            options.alpha_values,
            vec![96, 128, 180, 220, 255, 64, 32, 16]
        );
    }

    #[test]
    fn detail_phase_reduces_late_shape_scale() {
        let early = SearchOptions::new(None, 0, 0.1, true, 1.0, 0.0, 0.0);
        let late = SearchOptions::new(None, 0, 0.9, true, 1.0, 0.0, 0.0);

        assert!(late.random_size_scale() < early.random_size_scale());
        assert!(late.mutation_scale() < early.mutation_scale());
    }

    #[test]
    fn overpaint_penalty_ramps_up_during_detail_phase() {
        let early = SearchOptions::new(None, 0, 0.0, true, 3.0, 0.0, 0.0);
        let late = SearchOptions::new(None, 0, 1.0, true, 3.0, 0.0, 0.0);

        assert!(early.effective_overpaint_penalty() > 1.0);
        assert!(early.effective_overpaint_penalty() < late.effective_overpaint_penalty());
        assert_eq!(late.effective_overpaint_penalty(), 3.0);
    }

    #[test]
    fn overpaint_multiplier_only_protects_good_pixels() {
        let options = SearchOptions::new(None, 0, 1.0, true, 3.0, 0.0, 0.0);
        let penalty = options.effective_overpaint_penalty();

        assert_eq!(overpaint_multiplier(0.0, penalty, 0.0), 3.0);
        assert!(overpaint_multiplier(OVERPAINT_PROTECT_ERROR_SQ * 0.5, penalty, 0.0) > 1.0);
        assert_eq!(
            overpaint_multiplier(OVERPAINT_PROTECT_ERROR_SQ, penalty, 0.0),
            1.0
        );
        assert_eq!(
            overpaint_multiplier(OVERPAINT_PROTECT_ERROR_SQ * 4.0, penalty, 0.0),
            1.0
        );
    }

    #[test]
    fn overpaint_multiplier_protects_clean_edges_more_than_flat_pixels() {
        let penalty =
            SearchOptions::new(None, 0, 1.0, true, 2.0, 0.0, 1.5).effective_overpaint_penalty();

        assert_eq!(overpaint_multiplier(0.0, penalty, 0.0), 2.0);
        assert_eq!(overpaint_multiplier(0.0, penalty, 1.0), 3.0);
        assert!(
            overpaint_multiplier(OVERPAINT_PROTECT_ERROR_SQ * 0.5, penalty, 1.0)
                > overpaint_multiplier(OVERPAINT_PROTECT_ERROR_SQ * 0.5, penalty, 0.0)
        );
    }

    #[test]
    fn detail_boost_ramps_during_detail_phase() {
        let plain = SearchOptions::new(None, 0, 0.0, false, 1.0, 0.0, 1.4);
        let early = SearchOptions::new(None, 0, 0.0, true, 1.0, 0.0, 1.4);
        let late = SearchOptions::new(None, 0, 1.0, true, 1.0, 0.0, 1.4);

        assert_eq!(plain.effective_detail_boost(), 1.4);
        assert!(early.effective_detail_boost() > 0.0);
        assert!(early.effective_detail_boost() < late.effective_detail_boost());
        assert_eq!(late.effective_detail_boost(), 1.4);
    }

    #[test]
    fn unresolved_detail_focus_is_late_phase_only() {
        let plain = SearchOptions::new(None, 0, 0.0, false, 1.0, 0.0, 1.4);
        let no_detail = SearchOptions::new(None, 0, 1.0, true, 1.0, 0.0, 0.0);
        let early = SearchOptions::new(None, 0, 0.0, true, 1.0, 0.0, 1.4);
        let late = SearchOptions::new(None, 0, 1.0, true, 1.0, 0.0, 1.4);

        assert_eq!(plain.unresolved_detail_focus_chance(), 0.0);
        assert_eq!(no_detail.unresolved_detail_focus_chance(), 0.0);
        assert_eq!(early.unresolved_detail_focus_chance(), 0.0);
        assert!(late.unresolved_detail_focus_chance() > 0.0);
    }

    #[test]
    fn unresolved_detail_focus_uses_smaller_shapes() {
        let plain = SearchOptions::new(None, 0, 1.0, false, 1.0, 0.0, 1.4);
        let early = SearchOptions::new(None, 0, 0.0, true, 1.0, 0.0, 1.4);
        let mid = SearchOptions::new(None, 0, 0.85, true, 1.0, 0.0, 1.4);
        let late = SearchOptions::new(None, 0, 0.95, true, 1.0, 0.0, 1.4);

        assert_eq!(plain.unresolved_detail_size_scale(), 1.0);
        assert_eq!(early.unresolved_detail_size_scale(), 1.0);
        assert_eq!(mid.unresolved_detail_size_scale(), 1.0);
        assert!(late.unresolved_detail_size_scale() < 1.0);
    }

    #[test]
    fn edge_purity_penalty_ramps_during_detail_phase() {
        let plain = SearchOptions::new(None, 0, 0.0, false, 1.0, 1.2, 0.0);
        let early = SearchOptions::new(None, 0, 0.0, true, 1.0, 1.2, 0.0);
        let late = SearchOptions::new(None, 0, 1.0, true, 1.0, 1.2, 0.0);

        assert_eq!(plain.effective_edge_purity_penalty(), 1.2);
        assert!(early.effective_edge_purity_penalty() > 0.0);
        assert!(early.effective_edge_purity_penalty() < late.effective_edge_purity_penalty());
        assert_eq!(late.effective_edge_purity_penalty(), 1.2);
    }
}
