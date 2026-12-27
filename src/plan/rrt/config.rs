//! Planner configuration and validation for [`super::BSplineRrtPlanner`].

use crate::geometry::Bounds2D;
use crate::plan::curvature::CurvatureBoundMode;
use crate::vehicle::BicycleModel;

use super::result::PlanError;

/// Configuration for [`super::BSplineRrtPlanner`].
#[derive(Debug, Clone)]
pub struct PlannerConfig {
    /// Vehicle kinematic bicycle model (defines `k_max` and `collision_radius`).
    pub vehicle: BicycleModel,
    /// 2D workspace sampling bounds.
    pub bounds: Bounds2D,
    /// Minimum tree extension step length `d_min` (meters).
    pub d_min: f64,
    /// Maximum tree extension step length `d_max` (meters).
    pub d_max: f64,
    /// Maximum iterations to search for an initial feasible path.
    pub max_iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Curvature bound mode (`StrictGlobal` by default; `PaperEq6` for exact Eq. 6).
    pub curvature_mode: CurvatureBoundMode,
    /// Weight `w_theta` on the heading term in the nearest-neighbor metric (Eq. 7 uses `1.0`).
    pub heading_weight: f64,
    /// If `true`, computes shortest wrapped angular difference `|wrap(theta_rand - theta_i)|`;
    /// if `false`, uses raw `|theta_rand - theta_i|` as written in Eq. (7).
    pub wrap_heading_metric: bool,
    /// If `true`, verifies collision freedom along the actual evaluated cubic B-spline corner
    /// arcs in addition to straight control-polygon edges.
    pub check_spline_arc_collision: bool,
    /// Number of samples per cubic span when verifying local spline corner arcs.
    pub spline_arc_samples_per_span: usize,
    /// If `true`, seeds start and goal tangent anchors so the resulting `C^2` B-spline matches
    /// exact initial and goal headings with zero terminal curvature.
    pub enforce_boundary_headings: bool,
    /// Number of nearest nodes in the opposite tree checked during each `Join` attempt.
    pub join_k_nearest: usize,
    /// Maximum number of greedy RRT-Connect steps taken toward the opposite tree during `Join`
    /// (`0` disables greedy multi-step connection and performs a single direct bridge check).
    pub greedy_connect_steps: usize,
    /// Probability in `[0.0, 1.0]` of attempting narrow-passage bridge-test sampling
    /// (`0.0` = pure uniform sampling as in the original paper).
    pub bridge_test_probability: f64,
    /// Gaussian standard deviation (meters) for the bridge-test offset vector.
    pub bridge_test_sigma: f64,
    /// If `true`, evaluates nearby feasible parents in the same tree to reduce path cost
    /// (RRT*-style local parent selection).
    pub enable_local_parent_optimization: bool,
    /// If `true`, performs full nonholonomic Bi-RRT* subtree rewiring around each newly added
    /// node when curvature and collision feasibility are preserved across all child edges.
    pub enable_rewiring: bool,
    /// Maximum number of nearby nodes considered during each RRT* rewiring pass.
    pub rewire_max_neighbors: usize,
    /// Additional iterations to run after finding the first feasible path using Informed RRT*
    /// ellipsoidal sampling to optimize path cost (`0` = stop immediately on first solution).
    pub anytime_iterations: usize,
    /// Weight on integrated squared curvature `integral k(s)^2 ds` in anytime path cost:
    /// `cost = arc_length + curvature_cost_weight * curvature_energy`.
    pub curvature_cost_weight: f64,
    /// Number of `Prune` shortcutting passes applied to each candidate solution.
    pub prune_passes: usize,
}

impl PlannerConfig {
    /// Creates an enhanced default configuration for the given `vehicle` and `bounds`.
    #[must_use]
    pub fn new(vehicle: BicycleModel, bounds: Bounds2D) -> Self {
        Self {
            vehicle,
            bounds,
            d_min: 1.5,
            d_max: 5.0,
            max_iterations: 6_000,
            seed: 42,
            curvature_mode: CurvatureBoundMode::StrictGlobal,
            heading_weight: 1.0,
            wrap_heading_metric: true,
            check_spline_arc_collision: true,
            spline_arc_samples_per_span: 6,
            enforce_boundary_headings: true,
            join_k_nearest: 8,
            greedy_connect_steps: 3,
            bridge_test_probability: 0.10,
            bridge_test_sigma: 3.5,
            enable_local_parent_optimization: true,
            enable_rewiring: true,
            rewire_max_neighbors: 12,
            anytime_iterations: 0,
            curvature_cost_weight: 0.0,
            prune_passes: 4,
        }
    }

    /// Creates a configuration closely reproducing the original Algorithm 1 in Elbanhawi et al.
    /// (2015): pure uniform sampling, exact Eq. (6) curvature check, raw heading difference,
    /// single-step `Join`, and immediate termination upon first feasible connection.
    #[must_use]
    pub fn paper_faithful(vehicle: BicycleModel, bounds: Bounds2D) -> Self {
        Self {
            vehicle,
            bounds,
            d_min: 1.5,
            d_max: 5.0,
            max_iterations: 6_000,
            seed: 42,
            curvature_mode: CurvatureBoundMode::PaperEq6,
            heading_weight: 1.0,
            wrap_heading_metric: false,
            check_spline_arc_collision: false,
            spline_arc_samples_per_span: 6,
            enforce_boundary_headings: true,
            join_k_nearest: 5,
            greedy_connect_steps: 0,
            bridge_test_probability: 0.0,
            bridge_test_sigma: 3.5,
            enable_local_parent_optimization: false,
            enable_rewiring: false,
            rewire_max_neighbors: 0,
            anytime_iterations: 0,
            curvature_cost_weight: 0.0,
            prune_passes: 2,
        }
    }

    /// Validates configuration parameters, returning [`PlanError::InvalidConfig`] on failure.
    pub fn validate(&self) -> Result<(), PlanError> {
        if !self.d_min.is_finite()
            || !self.d_max.is_finite()
            || self.d_min <= 0.0
            || self.d_max < self.d_min
        {
            return Err(PlanError::InvalidConfig("require 0 < d_min <= d_max"));
        }
        if self.max_iterations == 0 {
            return Err(PlanError::InvalidConfig("max_iterations must be > 0"));
        }
        if !self.heading_weight.is_finite() || self.heading_weight < 0.0 {
            return Err(PlanError::InvalidConfig("heading_weight must be >= 0"));
        }
        if !(0.0..=1.0).contains(&self.bridge_test_probability) {
            return Err(PlanError::InvalidConfig(
                "bridge_test_probability must be in [0, 1]",
            ));
        }
        if !self.bridge_test_sigma.is_finite() || self.bridge_test_sigma < 0.0 {
            return Err(PlanError::InvalidConfig(
                "bridge_test_sigma must be finite and >= 0",
            ));
        }
        if !self.curvature_cost_weight.is_finite() || self.curvature_cost_weight < 0.0 {
            return Err(PlanError::InvalidConfig(
                "curvature_cost_weight must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> PlannerConfig {
        PlannerConfig::new(BicycleModel::default(), Bounds2D::new(0.0, 0.0, 50.0, 50.0))
    }

    #[test]
    fn defaults_and_valid_boundary_values_pass() {
        assert!(valid_config().validate().is_ok());
        assert!(PlannerConfig::paper_faithful(
            BicycleModel::default(),
            Bounds2D::new(0.0, 0.0, 50.0, 50.0)
        )
        .validate()
        .is_ok());

        let mut boundary = valid_config();
        boundary.d_min = 2.0;
        boundary.d_max = 2.0;
        boundary.max_iterations = 1;
        boundary.heading_weight = 0.0;
        boundary.bridge_test_probability = 0.0;
        boundary.bridge_test_sigma = 0.0;
        boundary.curvature_cost_weight = 0.0;
        assert!(boundary.validate().is_ok());

        boundary.bridge_test_probability = 1.0;
        assert!(boundary.validate().is_ok());
    }

    #[test]
    fn rejects_invalid_step_lengths() {
        for &(d_min, d_max) in &[
            (0.0, 5.0),
            (-1.0, 5.0),
            (5.0, 4.0),
            (f64::NAN, 5.0),
            (1.0, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 5.0),
        ] {
            let mut cfg = valid_config();
            cfg.d_min = d_min;
            cfg.d_max = d_max;
            assert!(
                matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))),
                "Expected InvalidConfig for d_min={d_min}, d_max={d_max}"
            );
        }
    }

    #[test]
    fn rejects_zero_max_iterations() {
        let mut cfg = valid_config();
        cfg.max_iterations = 0;
        assert!(matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))));
    }

    #[test]
    fn rejects_invalid_heading_weight() {
        for &w in &[-0.01, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = valid_config();
            cfg.heading_weight = w;
            assert!(
                matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))),
                "Expected InvalidConfig for heading_weight={w}"
            );
        }
    }

    #[test]
    fn rejects_invalid_bridge_test_and_curvature_cost_params() {
        for &p in &[-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = valid_config();
            cfg.bridge_test_probability = p;
            assert!(
                matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))),
                "Expected InvalidConfig for bridge_test_probability={p}"
            );
        }

        for &sigma in &[-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = valid_config();
            cfg.bridge_test_sigma = sigma;
            assert!(
                matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))),
                "Expected InvalidConfig for bridge_test_sigma={sigma}"
            );
        }

        for &cw in &[-0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cfg = valid_config();
            cfg.curvature_cost_weight = cw;
            assert!(
                matches!(cfg.validate(), Err(PlanError::InvalidConfig(_))),
                "Expected InvalidConfig for curvature_cost_weight={cw}"
            );
        }
    }
}
