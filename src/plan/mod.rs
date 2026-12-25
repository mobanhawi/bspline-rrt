//! Motion planning, B-spline parameterization, curvature bounds, and longitudinal
//! trajectory velocity profiling.
//!
//! This module consumes environment representations exclusively through the
//! [`crate::map::CollisionMap`] trait, keeping all planning algorithms cleanly decoupled from
//! how maps are built or updated from sensors.

pub mod bspline;
pub mod curvature;
pub mod rrt;
pub mod trajectory;

pub use bspline::{
    clamped_uniform_knots, for_each_clamped_turn_arc_point, insert_midpoints,
    sample_clamped_turn_arc, sample_local_turn_arc, try_for_each_clamped_turn_arc_point,
    CubicBSpline, SplineSample, TurnArcClamping,
};
pub use curvature::{
    curvature_eq6, curvature_uniform_span1, peak_curvature, segment_peak_curvature,
    solve_min_interior_angle, CurvatureBoundMode,
};
pub use rrt::{BSplineRrtPlanner, PlanError, PlanResult, PlanStats, PlannerConfig};
pub use trajectory::{
    generate_velocity_profile, Trajectory, TrajectoryPoint, VelocityProfileConfig,
};

use crate::geometry::Vec2;
use crate::map::CollisionMap;

/// Extension trait adding cubic B-spline collision verification to any [`CollisionMap`].
///
/// Keeping spline-specific collision queries in `crate::plan` preserves a strict one-way
/// dependency from planning onto maps (`crate::plan -> crate::map`). All methods evaluate
/// De Boor points on the stack with **zero heap allocations** and short-circuit on the first
/// colliding segment.
pub trait SplineCollisionExt: CollisionMap {
    /// Returns `true` if the local uniform cubic B-spline corner arc for `(prev, corner, next)`
    /// is collision-free (prevents inner-corner cutting into nearby obstacles).
    #[must_use]
    fn is_turn_arc_free(
        &self,
        prev: Vec2,
        corner: Vec2,
        next: Vec2,
        radius: f64,
        samples_per_span: usize,
    ) -> bool {
        self.is_clamped_turn_arc_free(
            prev,
            corner,
            next,
            TurnArcClamping::Uniform,
            radius,
            samples_per_span,
        )
    }

    /// Returns `true` if the exact cubic B-spline turning arc for `(prev, corner, next)` under
    /// the specified [`TurnArcClamping`] configuration is collision-free.
    ///
    /// Evaluates points on the stack with zero heap allocations and short-circuits immediately
    /// when a colliding sub-segment is encountered.
    #[must_use]
    fn is_clamped_turn_arc_free(
        &self,
        prev: Vec2,
        corner: Vec2,
        next: Vec2,
        clamping: TurnArcClamping,
        radius: f64,
        samples_per_span: usize,
    ) -> bool {
        let mut prev_pt: Option<Vec2> = None;
        try_for_each_clamped_turn_arc_point(
            prev,
            corner,
            next,
            clamping,
            samples_per_span,
            |curr| {
                let ok = match prev_pt {
                    None => self.is_point_free(curr, radius),
                    Some(p0) => self.is_segment_free(p0, curr, radius),
                };
                prev_pt = Some(curr);
                ok
            },
        )
    }

    /// Returns `true` if a sampled [`CubicBSpline`] trajectory is collision-free
    /// (zero heap allocations).
    #[must_use]
    fn is_spline_free(&self, spline: &CubicBSpline, radius: f64, samples: usize) -> bool {
        let n = samples.max(2);
        let mut prev = spline.position(0.0);
        if !self.is_point_free(prev, radius) {
            return false;
        }
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let curr = spline.position(u);
            if !self.is_segment_free(prev, curr, radius) {
                return false;
            }
            prev = curr;
        }
        true
    }
}

impl<T: CollisionMap + ?Sized> SplineCollisionExt for T {}

#[cfg(test)]
mod tests {
    use crate::geometry::Bounds2D;
    use crate::map::{Circle2D, ObstacleSet};

    use super::*;

    #[test]
    fn zero_alloc_turn_arc_matches_polyline_check_across_all_clamping_modes() {
        let bounds = Bounds2D::new(0.0, 0.0, 20.0, 20.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_circle(Circle2D::new(Vec2::new(9.3, 10.7), 0.1));

        let prev = Vec2::new(6.0, 10.0);
        let corner = Vec2::new(10.0, 10.0);
        let next = Vec2::new(10.0, 14.0);
        let radius = 0.25;

        for clamping in [
            TurnArcClamping::Uniform,
            TurnArcClamping::StartClamped,
            TurnArcClamping::EndClamped,
            TurnArcClamping::BothClamped,
        ] {
            let sampled = sample_clamped_turn_arc(prev, corner, next, clamping, 8);
            let poly_free = obs.is_polyline_free(&sampled, radius);
            let stream_free = obs.is_clamped_turn_arc_free(prev, corner, next, clamping, radius, 8);
            assert_eq!(poly_free, stream_free, "Mismatch for clamping={clamping:?}");

            // Verify trait-object dispatch through `&dyn CollisionMap` also works seamlessly.
            let dyn_map: &dyn CollisionMap = &obs;
            assert_eq!(
                dyn_map.is_clamped_turn_arc_free(prev, corner, next, clamping, radius, 8),
                poly_free
            );
        }
    }
}
